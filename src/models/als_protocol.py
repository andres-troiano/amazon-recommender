"""Protocol v1 ALS training and factor export (M2a, Development snapshot only).

Stage 1 of the M2a benchmark: train Spark MLlib ALS on **history artifacts only**, export the
learned factors with their snapshot-aligned indices and verify the export. Evaluation
(Validation) happens afterwards in plain NumPy via `src.evaluation.als_benchmark`.

Design rules
  * Training input is read exclusively from `<snapshot>/history/` (never `evaluation/`).
  * Explicit ALS: all historical ratings (1-5), raw, `implicitPrefs=False`.
  * Implicit ALS: `history_positives.parquet` only (rating >= 4), strength 1.0, `implicitPrefs=True`.
  * Factor ids are the Spark-reported ids; contiguity or row order is never assumed.
  * Every supplied hyper-parameter is passed to Spark and read back from the fitted model.
  * No random splits, no full-dataset statistics, no ranking metric on Spark predictions.

Spark parameter semantics (Spark 4.0.1 ML ALS `computeFactors`; corroborated by
`normal_equation_check`, which re-solves user factors from the exported item factors):
  * ALS-WR ridge is `regParam * numExplicits` (Spark source). For **implicit** ALS,
    `numExplicits` counts only **strictly positive** encoded inputs (`rating > 0`), not
    negatives or missing pairs. For **explicit** ALS, `numExplicits` counts **all** retained
    observed ratings (including zero and negative residual values).
  * Explicit: observed only; c_ui = 1, p_ui = r_ui; unobserved pairs ignored.
  * Implicit: observed encoded inputs use p_ui = 1{r_ui > 0}, c_ui = 1 + alpha*|r_ui|;
    unobserved pairs have p = 0, c = 1 via the Gram-matrix trick (Y^T Y). A negative input
    therefore contributes a zero preference target with elevated confidence, and does **not**
    increase the positive-count ALS-WR coefficient. `alpha` is inactive for explicit ALS.
  * Users/items with no training rows receive no factor (implicit: no rows in the training
    frame, including users with only negatives if those rows are supplied).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import platform
import resource
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.evaluation.scoring import FactorArtifacts, ModelValidationError, validate_factors
from src.evaluation.snapshots import HistoryArtifacts, POSITIVE_RATING_THRESHOLD, _collect_git_provenance

DEV_SNAPSHOT_ID = "dev_train_to_val"
FINAL_SNAPSHOT_ID = "final_trainval_to_test"  # M2b refit of frozen configurations; explicit opt-in only
ML1M_DEV_SNAPSHOT_ID = "ml1m_dev_train_to_val"
ML1M_FINAL_SNAPSHOT_ID = "ml1m_final_trainval_to_test"
DEV_SNAPSHOT_IDS = (DEV_SNAPSHOT_ID, ML1M_DEV_SNAPSHOT_ID)
GLOBAL_SEED = 42
MAX_ITER = 10
FAMILY_EXPLICIT = "als_explicit"
FAMILY_IMPLICIT = "als_implicit"
FAMILIES = (FAMILY_EXPLICIT, FAMILY_IMPLICIT)

# ---- declared search space (fixed before any execution; not expandable inside M2a) ----------
EXPLICIT_RANKS = (32, 64)
EXPLICIT_REGS = (0.05, 0.20, 0.80)
IMPLICIT_RANKS = (32, 64)
IMPLICIT_REGS = (0.05, 0.20)
IMPLICIT_ALPHAS = (10.0, 40.0)

# Fixed (non-tuned) training settings, all passed explicitly to Spark ALS and read back.
FIXED_ALS_SETTINGS: Dict[str, Any] = {
    "maxIter": MAX_ITER,
    "seed": GLOBAL_SEED,
    "nonnegative": False,  # unconstrained factors
    "numUserBlocks": 10,  # Spark default, pinned for reproducibility
    "numItemBlocks": 10,  # Spark default, pinned for reproducibility
    "blockSize": 4096,  # Spark default, pinned
    "checkpointInterval": 10,  # inactive (no checkpoint dir set; maxIter = 10)
    "coldStartStrategy": "nan",  # only affects model.transform(); never "drop"
    "intermediateStorageLevel": "MEMORY_AND_DISK",
    "finalStorageLevel": "MEMORY_AND_DISK",
}

# Spark execution environment (Docker). Recorded verbatim in every training manifest.
SPARK_SETTINGS: Dict[str, str] = {
    "spark.master": "local[8]",
    "spark.driver.memory": "4g",
    "spark.sql.session.timeZone": "UTC",
    "spark.ui.enabled": "false",
    "spark.sql.execution.arrow.pyspark.enabled": "true",
    "spark.sql.execution.arrow.pyspark.fallback.enabled": "false",
    "spark.sql.shuffle.partitions": "10",
    "spark.default.parallelism": "10",
}


@dataclass(frozen=True)
class AlsConfig:
    """One hyper-parameter configuration of the declared grid."""

    family: str  # FAMILY_EXPLICIT | FAMILY_IMPLICIT
    rank: int
    reg_param: float
    alpha: Optional[float]  # implicit only; None (inactive) for explicit
    max_iter: int = MAX_ITER
    seed: int = GLOBAL_SEED

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"Unknown ALS family {self.family!r}")
        if self.rank < 1 or self.reg_param <= 0 or self.max_iter < 1:
            raise ValueError("rank, regParam and maxIter must be positive")
        if self.family == FAMILY_EXPLICIT and self.alpha is not None:
            raise ValueError("alpha is inactive for explicit ALS and must be None")
        if self.family == FAMILY_IMPLICIT and (self.alpha is None or self.alpha <= 0):
            raise ValueError("implicit ALS requires alpha > 0")

    @property
    def implicit_prefs(self) -> bool:
        return self.family == FAMILY_IMPLICIT

    @property
    def config_id(self) -> str:
        base = f"{self.family}_r{self.rank}_reg{self.reg_param:g}"
        base = base if self.alpha is None else f"{base}_a{self.alpha:g}"
        # M2a ids (maxIter == 10) are unchanged; any other iteration count is part of the identity
        return base if self.max_iter == MAX_ITER else f"{base}_it{self.max_iter}"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["config_id"] = self.config_id
        d["implicitPrefs"] = self.implicit_prefs
        d["alpha_active"] = self.implicit_prefs
        return d


def declared_grid() -> List[AlsConfig]:
    """The complete declared search space in its predeclared (tie-breaking) order."""
    explicit = [
        AlsConfig(FAMILY_EXPLICIT, rank, reg, None)
        for rank, reg in itertools.product(EXPLICIT_RANKS, EXPLICIT_REGS)
    ]
    implicit = [
        AlsConfig(FAMILY_IMPLICIT, rank, reg, alpha)
        for rank, reg, alpha in itertools.product(IMPLICIT_RANKS, IMPLICIT_REGS, IMPLICIT_ALPHAS)
    ]
    return explicit + implicit


# Pilot = largest rank and the middle/lower regularization of each family, so measured cost
# upper-bounds the grid. Pilot results count as grid members.
PILOT_CONFIG_IDS = ("als_explicit_r64_reg0.2", "als_implicit_r64_reg0.2_a10")


def grid_declaration() -> Dict[str, Any]:
    grid = declared_grid()
    body = {
        "snapshot_id": DEV_SNAPSHOT_ID,
        "selection": {
            "ranking": "Validation Rule B macro NDCG@10; ties -> lower rank -> predeclared order",
            "rating": "Validation clipped RMSE (Explicit ALS only); ties -> lower rank -> predeclared order",
        },
        "global_seed": GLOBAL_SEED,
        "fixed_settings": FIXED_ALS_SETTINGS,
        "spark_settings": SPARK_SETTINGS,
        "explicit": {
            "rank": list(EXPLICIT_RANKS),
            "regParam": list(EXPLICIT_REGS),
            "alpha": "inactive",
            "count": len([c for c in grid if c.family == FAMILY_EXPLICIT]),
        },
        "implicit": {
            "rank": list(IMPLICIT_RANKS),
            "regParam": list(IMPLICIT_REGS),
            "alpha": list(IMPLICIT_ALPHAS),
            "count": len([c for c in grid if c.family == FAMILY_IMPLICIT]),
        },
        "ordered_config_ids": [c.config_id for c in grid],
        "pilot_config_ids": list(PILOT_CONFIG_IDS),
        "total_configurations": len(grid),
    }
    body["declaration_sha256"] = hashlib.sha256(
        json.dumps({k: v for k, v in body.items()}, sort_keys=True).encode()
    ).hexdigest()
    return body


def config_by_id(config_id: str) -> AlsConfig:
    for c in declared_grid():
        if c.config_id == config_id:
            return c
    raise KeyError(f"{config_id!r} is not in the declared M2a grid")


def assert_dev_snapshot(snapshot_id: str) -> None:
    if snapshot_id not in DEV_SNAPSHOT_IDS:
        raise ValueError(
            f"Only Development snapshots {DEV_SNAPSHOT_IDS!r} are allowed, got {snapshot_id!r}"
        )


def assert_training_snapshot(snapshot_id: str, allow_final: bool = False) -> None:
    """Training/export guard. Development by default; Final snapshots only with `allow_final=True`.

    Training reads history artifacts only in both cases; the opt-in changes which history is used, never what is read.
    """
    if allow_final and snapshot_id in (FINAL_SNAPSHOT_ID, ML1M_FINAL_SNAPSHOT_ID):
        return
    assert_dev_snapshot(snapshot_id)


def assert_als_namespace_isolated(
    snapshot_id: str, factors_root: Path, protocol_dir: Optional[Path] = None
) -> None:
    """Prevent MovieLens ALS runs from reading/writing Electronics paths and vice versa."""
    f_parts = Path(factors_root).resolve().parts
    p_parts = Path(protocol_dir).resolve().parts if protocol_dir is not None else ()
    if snapshot_id in (ML1M_DEV_SNAPSHOT_ID, ML1M_FINAL_SNAPSHOT_ID):
        if "protocol_v1" in f_parts or "protocol_v1" in p_parts:
            raise ValueError(
                f"Refusing to mix MovieLens snapshot {snapshot_id!r} with protocol_v1 path"
            )
    elif snapshot_id in (DEV_SNAPSHOT_ID, FINAL_SNAPSHOT_ID):
        if "movielens_1m" in f_parts or "movielens_1m" in p_parts:
            raise ValueError(
                f"Refusing to mix Electronics snapshot {snapshot_id!r} with movielens_1m path"
            )


# --------------------------------------------------------------------------------------
# Training input (history artifacts only)
# --------------------------------------------------------------------------------------
def _training_columns(history: HistoryArtifacts, family: str) -> Tuple[Path, str]:
    if family == FAMILY_EXPLICIT:
        return Path(history.history_interactions_path), "rating"
    if family == FAMILY_IMPLICIT:
        return Path(history.history_positives_path), "weight"
    raise ValueError(f"Unknown ALS family {family!r}")


def read_training_arrays(history: HistoryArtifacts, family: str) -> Dict[str, np.ndarray]:
    """Training triples (user_idx, item_idx, value) exactly as they will be given to Spark."""
    path, value_col = _training_columns(history, family)
    t = pq.read_table(path, columns=["user_idx", "item_idx", value_col])
    return {
        "user_idx": t.column("user_idx").to_numpy().astype(np.int64),
        "item_idx": t.column("item_idx").to_numpy().astype(np.int64),
        "value": t.column(value_col).to_numpy().astype(np.float64),
    }


def validate_training_input(history: HistoryArtifacts, family: str) -> Dict[str, Any]:
    """Check the training input semantics against the history artifacts; return a summary.

    Explicit: all historical ratings, values in {1..5}, row count equal to the manifest.
    Implicit: exactly the (user, item) pairs with historical rating >= 4, all values 1.0.
    """
    arrays = read_training_arrays(history, family)
    u, i, v = arrays["user_idx"], arrays["item_idx"], arrays["value"]
    if u.size == 0 or not np.isfinite(v).all():
        raise ModelValidationError("Training input is empty or contains non-finite values")
    if int(u.min()) < 0 or int(u.max()) >= history.num_users or int(i.min()) < 0 or int(i.max()) >= history.num_items:
        raise ModelValidationError("Training indices fall outside the snapshot mapping")
    keys = u * np.int64(history.num_items) + i
    if np.unique(keys).size != keys.size:
        raise ModelValidationError("Duplicate (user, item) pairs in the training input")

    full = pq.read_table(history.history_interactions_path, columns=["user_idx", "item_idx", "rating"])
    fu, fi = full.column("user_idx").to_numpy().astype(np.int64), full.column("item_idx").to_numpy().astype(np.int64)
    fr = full.column("rating").to_numpy().astype(np.float64)
    full_keys = fu * np.int64(history.num_items) + fi
    summary: Dict[str, Any] = {
        "family": family,
        "source_file": str(_training_columns(history, family)[0]),
        "value_column": _training_columns(history, family)[1],
        "num_rows": int(u.size),
        "num_users": int(np.unique(u).size),
        "num_items": int(np.unique(i).size),
        "value_min": float(v.min()),
        "value_max": float(v.max()),
        "value_mean": float(v.mean()),
        "history_rows_total": int(fr.size),
        "history_rows_positive": int((fr >= POSITIVE_RATING_THRESHOLD).sum()),
    }
    if family == FAMILY_EXPLICIT:
        if u.size != fr.size or not np.array_equal(np.sort(keys), np.sort(full_keys)):
            raise ModelValidationError("Explicit ALS input is not exactly the full historical interaction set")
        order = np.argsort(keys, kind="stable")
        if not np.array_equal(v[order], fr[np.argsort(full_keys, kind="stable")]):
            raise ModelValidationError("Explicit ALS input ratings were altered (must be raw ratings)")
        if set(np.unique(v).tolist()) - {1.0, 2.0, 3.0, 4.0, 5.0}:
            raise ModelValidationError("Explicit ALS input has ratings outside 1-5")
        summary["num_low_rating_rows_included"] = int((v < POSITIVE_RATING_THRESHOLD).sum())
        summary["rating_counts"] = {str(int(r)): int((v == r).sum()) for r in (1, 2, 3, 4, 5)}
    else:
        pos_keys = np.sort(full_keys[fr >= POSITIVE_RATING_THRESHOLD])
        if not np.array_equal(np.sort(keys), pos_keys):
            raise ModelValidationError("Implicit ALS input is not exactly the rating >= 4 interaction set")
        if not np.all(v == 1.0):
            raise ModelValidationError("Implicit ALS interaction strength must be 1.0 for every positive")
        summary["num_low_rating_rows_included"] = 0
    expected = history.manifest.get("num_interactions" if family == FAMILY_EXPLICIT else "num_positive_interactions")
    if expected is not None and int(expected) != summary["num_rows"]:
        raise ModelValidationError(f"Training row count {summary['num_rows']} != history manifest {expected}")
    return summary


def load_training_frame(spark: Any, history: HistoryArtifacts, family: str) -> Any:
    """Spark DataFrame (user_idx:int, item_idx:int, rating:float) read straight from history parquet."""
    from pyspark.sql import functions as F

    path, value_col = _training_columns(history, family)
    return (
        spark.read.parquet(str(path))
        .select(
            F.col("user_idx").cast("int").alias("user_idx"),
            F.col("item_idx").cast("int").alias("item_idx"),
            F.col(value_col).cast("float").alias("rating"),
        )
    )


# --------------------------------------------------------------------------------------
# Estimator construction and parameter read-back
# --------------------------------------------------------------------------------------
def build_als(config: AlsConfig) -> Any:
    """Spark ALS estimator with every configuration value passed explicitly."""
    from pyspark.ml.recommendation import ALS

    kwargs: Dict[str, Any] = dict(
        userCol="user_idx",
        itemCol="item_idx",
        ratingCol="rating",
        implicitPrefs=config.implicit_prefs,
        rank=int(config.rank),
        regParam=float(config.reg_param),
        maxIter=int(config.max_iter),
        seed=int(config.seed),
        nonnegative=bool(FIXED_ALS_SETTINGS["nonnegative"]),
        numUserBlocks=int(FIXED_ALS_SETTINGS["numUserBlocks"]),
        numItemBlocks=int(FIXED_ALS_SETTINGS["numItemBlocks"]),
        blockSize=int(FIXED_ALS_SETTINGS["blockSize"]),
        checkpointInterval=int(FIXED_ALS_SETTINGS["checkpointInterval"]),
        coldStartStrategy=str(FIXED_ALS_SETTINGS["coldStartStrategy"]),
        intermediateStorageLevel=str(FIXED_ALS_SETTINGS["intermediateStorageLevel"]),
        finalStorageLevel=str(FIXED_ALS_SETTINGS["finalStorageLevel"]),
    )
    if config.implicit_prefs:
        kwargs["alpha"] = float(config.alpha)
    return ALS(**kwargs)


_PARAM_KEYS = (
    "rank", "regParam", "maxIter", "seed", "implicitPrefs", "alpha", "nonnegative", "numUserBlocks",
    "numItemBlocks", "blockSize", "checkpointInterval", "coldStartStrategy", "userCol", "itemCol", "ratingCol",
    "intermediateStorageLevel", "finalStorageLevel",
)


def read_back_params(obj: Any) -> Dict[str, Any]:
    """Effective ALS parameters stored on a Spark ALS estimator or, for a fitted `ALSModel`,
    on the JVM estimator that produced it (`model.parent`), because `ALSModel` itself only carries
    a subset of the parameters."""
    holder = obj
    if hasattr(obj, "_java_obj") and not hasattr(obj, "getRegParam"):
        parent = obj._java_obj.parent()
        out: Dict[str, Any] = {}
        for k in _PARAM_KEYS:
            getter = f"get{k[0].upper()}{k[1:]}"
            if hasattr(parent, getter):
                v = getattr(parent, getter)()
                out[k] = v if isinstance(v, (bool, int, float, str)) else str(v)
        out["rank"] = int(obj.rank)
        return out
    return {
        k: getattr(holder, f"get{k[0].upper()}{k[1:]}")()
        for k in _PARAM_KEYS
        if hasattr(holder, f"get{k[0].upper()}{k[1:]}")
    }


def assert_params_respected(config: AlsConfig, effective: Dict[str, Any]) -> None:
    """Raise if Spark did not receive exactly the supplied configuration."""
    expected = {
        "rank": config.rank,
        "regParam": config.reg_param,
        "maxIter": config.max_iter,
        "seed": config.seed,
        "implicitPrefs": config.implicit_prefs,
        "nonnegative": FIXED_ALS_SETTINGS["nonnegative"],
        "numUserBlocks": FIXED_ALS_SETTINGS["numUserBlocks"],
        "numItemBlocks": FIXED_ALS_SETTINGS["numItemBlocks"],
    }
    if config.implicit_prefs:
        expected["alpha"] = config.alpha
    bad = {k: (v, effective.get(k)) for k, v in expected.items() if effective.get(k) != v}
    if bad:
        raise ModelValidationError(f"Spark ALS parameters differ from the supplied configuration: {bad}")


# --------------------------------------------------------------------------------------
# Factor export (actual Spark ids, no contiguity / ordering assumptions)
# --------------------------------------------------------------------------------------
def factors_from_frames(
    user_ids: np.ndarray,
    user_features: np.ndarray,
    item_ids: np.ndarray,
    item_features: np.ndarray,
    history: HistoryArtifacts,
    snapshot_id: str,
    allow_final: bool = False,
) -> FactorArtifacts:
    """Build `FactorArtifacts` from Spark-reported ids and aligned feature rows.

    `user_ids[r]` / `item_ids[r]` are Spark's own factor ids, which are our snapshot
    `user_idx` / `item_idx` because we trained on those indices. Any order is accepted.
    """
    assert_training_snapshot(snapshot_id, allow_final)
    art = FactorArtifacts(
        snapshot_id=snapshot_id,
        mapping_version=history.mapping_version,
        user_indices=np.asarray(user_ids, dtype=np.int64).astype(np.int32),
        user_factors=np.asarray(user_features, dtype=np.float32),
        item_indices=np.asarray(item_ids, dtype=np.int64).astype(np.int32),
        item_factors=np.asarray(item_features, dtype=np.float32),
    )
    # Raises ModelValidationError on duplicates, out-of-range ids, shape/dim mismatches, non-finite values.
    validate_factors(art, history, snapshot_id)
    return art


def _frame_to_arrays(df: Any) -> Tuple[np.ndarray, np.ndarray]:
    pdf = df.select("id", "features").toPandas()
    ids = pdf["id"].to_numpy().astype(np.int64)
    feats = np.stack(pdf["features"].to_numpy()).astype(np.float32) if len(pdf) else np.empty((0, 0), np.float32)
    return ids, feats


def export_factors(model: Any, history: HistoryArtifacts, snapshot_id: str, allow_final: bool = False) -> FactorArtifacts:
    uid, uf = _frame_to_arrays(model.userFactors)
    iid, itf = _frame_to_arrays(model.itemFactors)
    return factors_from_frames(uid, uf, iid, itf, history, snapshot_id, allow_final)


def expected_factor_coverage(history: HistoryArtifacts, train: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Users/items that must (and may only) receive a factor, derived from the training input."""
    users = np.unique(train["user_idx"])
    items = np.unique(train["item_idx"])
    return {
        "users_in_training": int(users.size),
        "items_in_training": int(items.size),
        "users_in_history": int(history.num_users),
        "items_in_catalog": int(history.num_items),
        "user_factor_coverage": float(users.size / history.num_users),
        "item_factor_coverage": float(items.size / history.num_items),
        "_users": users,
        "_items": items,
    }


def check_factor_coverage(factors: FactorArtifacts, expected: Dict[str, Any]) -> Dict[str, Any]:
    """Factors must exist for exactly the users/items present in the training input."""
    got_u = np.sort(np.asarray(factors.user_indices, dtype=np.int64))
    got_i = np.sort(np.asarray(factors.item_indices, dtype=np.int64))
    if not np.array_equal(got_u, expected["_users"]) or not np.array_equal(got_i, expected["_items"]):
        raise ModelValidationError(
            "Exported factor ids do not equal the users/items of the training input "
            f"(users {got_u.size} vs {expected['_users'].size}, items {got_i.size} vs {expected['_items'].size})"
        )
    return {k: v for k, v in expected.items() if not k.startswith("_")}


# --------------------------------------------------------------------------------------
# Verification against Spark and independent float64 solves
# --------------------------------------------------------------------------------------
def factor_row_lookup(indices: np.ndarray, size: int) -> np.ndarray:
    row = np.full(size, -1, dtype=np.int64)
    row[np.asarray(indices, dtype=np.int64)] = np.arange(np.asarray(indices).size)
    return row


def sample_factor_pairs(factors: FactorArtifacts, n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Random (user_idx, item_idx) pairs drawn from users/items that have factors (no eval data)."""
    rng = np.random.default_rng(seed)
    u = rng.choice(np.asarray(factors.user_indices), size=n, replace=True)
    i = rng.choice(np.asarray(factors.item_indices), size=n, replace=True)
    return u.astype(np.int32), i.astype(np.int32)


def float64_dot_pairs(factors: FactorArtifacts, user_idx: np.ndarray, item_idx: np.ndarray, history: HistoryArtifacts) -> np.ndarray:
    ur = factor_row_lookup(factors.user_indices, history.num_users)[np.asarray(user_idx, dtype=np.int64)]
    ir = factor_row_lookup(factors.item_indices, history.num_items)[np.asarray(item_idx, dtype=np.int64)]
    if (ur < 0).any() or (ir < 0).any():
        raise ModelValidationError("Sampled pair references a user/item without a factor")
    uf = np.asarray(factors.user_factors, dtype=np.float64)[ur]
    vf = np.asarray(factors.item_factors, dtype=np.float64)[ir]
    return np.einsum("ij,ij->i", uf, vf)


def spark_prediction_agreement(
    spark: Any, model: Any, factors: FactorArtifacts, history: HistoryArtifacts, n_pairs: int = 5000, seed: int = GLOBAL_SEED,
    atol: float = 1e-3,
) -> Dict[str, Any]:
    """Compare exported factor dot products with `model.transform` predictions on sampled pairs.

    Spark's prediction is a float32 dot product; the exported-factor float64 dot product must
    agree up to float32 rounding. No NaN (missing) prediction is tolerated.
    """
    u, i = sample_factor_pairs(factors, n_pairs, seed)
    pdf = pd.DataFrame({"user_idx": u, "item_idx": i})
    sdf = spark.createDataFrame(pdf)
    pred = model.transform(sdf).toPandas()  # coldStartStrategy="nan": keeps every row
    if len(pred) != n_pairs:
        raise ModelValidationError(f"Spark returned {len(pred)} predictions for {n_pairs} pairs")
    # transform() does not guarantee row order -> align on (user_idx, item_idx) through the pair index
    key_p = pred["user_idx"].to_numpy(np.int64) * np.int64(history.num_items) + pred["item_idx"].to_numpy(np.int64)
    p_by_key: Dict[int, float] = {}
    for k, p in zip(key_p.tolist(), pred["prediction"].to_numpy(np.float64).tolist()):
        p_by_key.setdefault(k, p)
    key_q = u.astype(np.int64) * np.int64(history.num_items) + i.astype(np.int64)
    spark_vals = np.array([p_by_key[k] for k in key_q.tolist()], dtype=np.float64)
    n_nan = int(np.isnan(spark_vals).sum())
    if n_nan:
        raise ModelValidationError(f"Spark produced {n_nan} NaN predictions for pairs whose user/item both have factors")
    mine = float64_dot_pairs(factors, u, i, history)
    err = np.abs(spark_vals - mine)
    out = {
        "num_pairs": int(n_pairs),
        "max_abs_diff": float(err.max()),
        "mean_abs_diff": float(err.mean()),
        "max_rel_diff": float((err / np.maximum(np.abs(mine), 1e-6)).max()),
        "score_abs_max": float(np.abs(mine).max()),
        "tolerance_abs": atol,
        "num_nan_spark_predictions": n_nan,
    }
    if out["max_abs_diff"] > atol:
        raise ModelValidationError(f"Exported dot products disagree with Spark predictions: {out}")
    return out


def normal_equation_check(
    factors: FactorArtifacts,
    config: AlsConfig,
    train: Dict[str, np.ndarray],
    history: HistoryArtifacts,
    n_users: int = 200,
    seed: int = GLOBAL_SEED,
) -> Dict[str, Any]:
    """Re-solve user factors in float64 from the exported item factors and compare to Spark.

    Each Spark ALS iteration updates the item factors first and the user factors second, so the
    exported user factors must satisfy their ALS-WR normal equations given the exported item
    factors Y (Spark 4.0.1 `computeFactors`):

      explicit:
        (sum_{i in O_u} y_i y_i^T + lam * n_u I) x_u = sum_{i in O_u} r_ui y_i
        with n_u = |O_u| (all retained observations, including zero/negative residuals)

      implicit:
        (Y^T Y + sum_{i in O_u} alpha|r_ui| y_i y_i^T + lam * n_u^+ I) x_u
          = sum_{i : r_ui > 0} (1 + alpha|r_ui|) y_i
        with n_u^+ = |{i in O_u : r_ui > 0}| (positive encoded inputs only)

    The residual under the alternative (unweighted lambda, or for implicit: total-obs count)
    hypothesis is reported as a discriminating control.
    """
    rank = int(np.asarray(factors.user_factors).shape[1])
    vfac = np.asarray(factors.item_factors, dtype=np.float64)
    urow = factor_row_lookup(factors.user_indices, history.num_users)
    irow = factor_row_lookup(factors.item_indices, history.num_items)

    order = np.argsort(train["user_idx"], kind="stable")
    t_user = train["user_idx"][order]
    t_item = train["item_idx"][order]
    t_val = train["value"][order]
    starts = np.searchsorted(t_user, np.arange(history.num_users + 1))
    counts = np.diff(starts)

    gram = vfac.T @ vfac if config.implicit_prefs else None
    rng = np.random.default_rng(seed)
    users_with = np.asarray(factors.user_indices, dtype=np.int64)
    pool = rng.choice(users_with, size=min(n_users, users_with.size), replace=False)
    # always include the heaviest and the lightest user (by total training rows)
    extremes = [int(users_with[np.argmax(counts[users_with])]), int(users_with[np.argmin(counts[users_with])])]
    sample = np.unique(np.concatenate([pool, np.asarray(extremes)]))

    rel_weighted: List[float] = []
    rel_unweighted: List[float] = []
    rel_wrong_count: List[float] = []  # implicit: total-obs count (incorrect Spark semantics)
    eye = np.eye(rank)
    for u in sample.tolist():
        lo, hi = int(starts[u]), int(starts[u + 1])
        y = vfac[irow[t_item[lo:hi]]]
        vals = t_val[lo:hi]
        n_obs = hi - lo
        x = np.asarray(factors.user_factors, dtype=np.float64)[urow[u]]
        if config.implicit_prefs:
            conf1 = float(config.alpha) * np.abs(vals)  # c - 1
            pos = vals > 0.0
            n_reg = int(pos.sum())  # Spark numExplicits for implicit
            a_base = gram + (y * conf1[:, None]).T @ y
            if n_reg:
                b = ((1.0 + conf1[pos])[:, None] * y[pos]).sum(axis=0)
            else:
                b = np.zeros(rank, dtype=np.float64)
        else:
            n_reg = n_obs  # Spark numExplicits for explicit: all observations
            a_base = y.T @ y
            b = (vals[:, None] * y).sum(axis=0)
        for lam_n, bucket in (
            (config.reg_param * n_reg, rel_weighted),
            (config.reg_param, rel_unweighted),
        ):
            resid = (a_base + lam_n * eye) @ x - b
            denom = max(np.linalg.norm(b), 1e-12)
            bucket.append(float(np.linalg.norm(resid) / denom))
        if config.implicit_prefs and n_obs != n_reg:
            resid_wrong = (a_base + (config.reg_param * n_obs) * eye) @ x - b
            rel_wrong_count.append(float(np.linalg.norm(resid_wrong) / max(np.linalg.norm(b), 1e-12)))
    w, uw = np.asarray(rel_weighted), np.asarray(rel_unweighted)
    out: Dict[str, Any] = {
        "num_users_checked": int(sample.size),
        "relative_residual_weighted_lambda_max": float(w.max()),
        "relative_residual_weighted_lambda_median": float(np.median(w)),
        "relative_residual_unweighted_lambda_max": float(uw.max()),
        "relative_residual_unweighted_lambda_median": float(np.median(uw)),
        "weighted_lambda_semantics_confirmed": bool(w.max() < 1e-3 and np.median(uw) > 10 * np.median(w)),
        "implicit_positive_count_regularization": bool(config.implicit_prefs),
        "note": (
            "residuals relative to |b|; factors are float32 (expected residual ~1e-6). "
            "Implicit ALS-WR uses positive-count n^+; explicit uses all observation counts."
        ),
    }
    if rel_wrong_count:
        wc = np.asarray(rel_wrong_count)
        out["relative_residual_total_obs_count_max"] = float(wc.max())
        out["relative_residual_total_obs_count_median"] = float(np.median(wc))
        # When negatives exist, total-obs counting should fit worse than positive-count
        out["positive_count_fits_better_than_total_obs_count"] = bool(
            float(np.median(w)) < float(np.median(wc))
        )
    return out


def explicit_train_rmse(factors: FactorArtifacts, train: Dict[str, np.ndarray], history: HistoryArtifacts) -> Dict[str, float]:
    """Training-set RMSE of the exported explicit factors (float64, clipped and unclipped); diagnostic only."""
    urow = factor_row_lookup(factors.user_indices, history.num_users)[train["user_idx"]]
    irow = factor_row_lookup(factors.item_indices, history.num_items)[train["item_idx"]]
    if (urow < 0).any() or (irow < 0).any():
        raise ModelValidationError("A training pair lacks an exported factor")
    uf = np.asarray(factors.user_factors, dtype=np.float64)
    vf = np.asarray(factors.item_factors, dtype=np.float64)
    pred = np.empty(train["value"].size, dtype=np.float64)
    for s in range(0, pred.size, 250_000):
        pred[s : s + 250_000] = np.einsum("ij,ij->i", uf[urow[s : s + 250_000]], vf[irow[s : s + 250_000]])
    return {
        "train_rmse_unclipped": float(np.sqrt(np.mean((pred - train["value"]) ** 2))),
        "train_rmse_clipped": float(np.sqrt(np.mean((np.clip(pred, 1.0, 5.0) - train["value"]) ** 2))),
    }


# --------------------------------------------------------------------------------------
# Spark session, resources, artifacts
# --------------------------------------------------------------------------------------
def create_spark_session(app_name: str = "m2a-als", settings: Optional[Dict[str, str]] = None) -> Any:
    from pyspark.sql import SparkSession

    settings = dict(SPARK_SETTINGS if settings is None else settings)
    builder = SparkSession.builder.appName(app_name).master(settings.pop("spark.master"))
    for k, v in settings.items():
        builder = builder.config(k, v)
    return builder.getOrCreate()


def _proc_status_kb(pid: int, field: str) -> Optional[int]:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def resource_snapshot(spark: Any) -> Dict[str, Any]:
    """Peak resident memory (Linux /proc) of the Spark JVM and the Python driver, in MiB."""
    jvm_pid = int(spark.sparkContext._jvm.java.lang.ProcessHandle.current().pid())
    jvm_hwm = _proc_status_kb(jvm_pid, "VmHWM")
    py_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KiB on Linux
    rt = spark.sparkContext._jvm.java.lang.Runtime.getRuntime()
    return {
        "jvm_pid": jvm_pid,
        "jvm_peak_rss_mib": None if jvm_hwm is None else round(jvm_hwm / 1024, 1),
        "python_peak_rss_mib": round(py_peak / 1024, 1),
        "jvm_heap_max_mib": round(rt.maxMemory() / 2**20, 1),
        "jvm_heap_used_mib": round((rt.totalMemory() - rt.freeMemory()) / 2**20, 1),
    }


def spark_environment(spark: Any) -> Dict[str, Any]:
    import numpy
    import pandas
    import pyarrow
    import pyspark

    conf = {k: v for k, v in spark.sparkContext.getConf().getAll() if k.startswith(("spark.master", "spark.driver.memory", "spark.sql.", "spark.default", "spark.ui", "spark.app.name"))}
    jvm = spark.sparkContext._jvm
    return {
        "pyspark": pyspark.__version__,
        "spark": spark.version,
        "java_version": str(jvm.java.lang.System.getProperty("java.version")),
        "scala_version": str(jvm.scala.util.Properties.versionString()),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "pyarrow": pyarrow.__version__,
        "platform": f"{platform.system()} {platform.machine()}",
        "cpu_count": os.cpu_count(),
        "spark_conf": dict(sorted(conf.items())),
        "default_parallelism": int(spark.sparkContext.defaultParallelism),
    }


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


FACTORS_FILE = "factors.npz"
TRAIN_MANIFEST_FILE = "train_manifest.json"


def save_factors_once(factors: FactorArtifacts, path: Path) -> str:
    """Write factors with exclusive creation (never overwrites); returns the file SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as fh:
        np.savez(
            fh,
            user_indices=np.asarray(factors.user_indices, dtype=np.int32),
            user_factors=np.asarray(factors.user_factors, dtype=np.float32),
            item_indices=np.asarray(factors.item_indices, dtype=np.int32),
            item_factors=np.asarray(factors.item_factors, dtype=np.float32),
            snapshot_id=np.array(factors.snapshot_id),
            mapping_version=np.array(factors.mapping_version),
        )
    return sha256_file(path)


def load_factors(path: Path, expected_sha256: Optional[str] = None) -> FactorArtifacts:
    """Load exported factors; verifies the stored digest when given (artifact round trip)."""
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise ModelValidationError(f"Factor file digest mismatch for {path}")
    d = np.load(path, allow_pickle=False)
    return FactorArtifacts(
        snapshot_id=str(d["snapshot_id"]),
        mapping_version=str(d["mapping_version"]),
        user_indices=d["user_indices"],
        user_factors=d["user_factors"],
        item_indices=d["item_indices"],
        item_factors=d["item_factors"],
    )


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


def write_manifest_once(path: Path, obj: Dict[str, Any]) -> None:
    text = json.dumps(obj, indent=2, default=_json_default, allow_nan=False)
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(text + "\n")


def train_and_export_one(
    spark: Any,
    config: AlsConfig,
    history: HistoryArtifacts,
    snapshot_id: str,
    benchmark_id: str,
    factors_root: Path,
    input_cache: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Path] = None,
    protocol_dir: Optional[Path] = None,
    allow_final: bool = False,
) -> Dict[str, Any]:
    """Train one configuration on history only, export + verify factors, write non-overwriting artifacts."""
    assert_training_snapshot(snapshot_id, allow_final)
    assert_als_namespace_isolated(snapshot_id, factors_root, protocol_dir)
    out_dir = Path(factors_root) / snapshot_id / benchmark_id / config.config_id
    out_dir.mkdir(parents=True, exist_ok=False)  # never reuse a directory
    timings: Dict[str, float] = {}
    t_all = time.perf_counter()

    t0 = time.perf_counter()
    input_summary = validate_training_input(history, config.family)
    train_arrays = read_training_arrays(history, config.family)
    expected_cov = expected_factor_coverage(history, train_arrays)
    timings["input_validation"] = time.perf_counter() - t0

    df = load_training_frame(spark, history, config.family)
    estimator = build_als(config)
    assert_params_respected(config, read_back_params(estimator))

    t0 = time.perf_counter()
    model = estimator.fit(df)
    timings["fit"] = time.perf_counter() - t0
    effective = read_back_params(model)
    assert_params_respected(config, effective)
    if int(model.rank) != config.rank:
        raise ModelValidationError(f"Fitted model rank {model.rank} != configured {config.rank}")
    res_after_fit = resource_snapshot(spark)

    t0 = time.perf_counter()
    factors = export_factors(model, history, snapshot_id, allow_final)
    timings["export"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    coverage = check_factor_coverage(factors, expected_cov)
    spark_agreement = spark_prediction_agreement(spark, model, factors, history)
    normal_eq = normal_equation_check(factors, config, train_arrays, history)
    extra_diag: Dict[str, Any] = {}
    if config.family == FAMILY_EXPLICIT:
        extra_diag["train_fit"] = explicit_train_rmse(factors, train_arrays, history)
    timings["verification"] = time.perf_counter() - t0

    factor_path = out_dir / FACTORS_FILE
    t0 = time.perf_counter()
    digest = save_factors_once(factors, factor_path)
    timings["write_factors"] = time.perf_counter() - t0
    reloaded = load_factors(factor_path, digest)
    round_trip_exact = bool(
        np.array_equal(reloaded.user_indices, factors.user_indices)
        and np.array_equal(reloaded.item_indices, factors.item_indices)
        and np.array_equal(reloaded.user_factors, factors.user_factors)
        and np.array_equal(reloaded.item_factors, factors.item_factors)
    )
    if not round_trip_exact:
        raise ModelValidationError("Factor artifact round trip is not exact")
    timings["total"] = time.perf_counter() - t_all
    res_end = resource_snapshot(spark)

    dataset_fp = None
    if protocol_dir is not None:
        mp = Path(protocol_dir) / "dataset_manifest.json"
        if mp.exists():
            dataset_fp = json.loads(mp.read_text()).get("dataset_fingerprint_sha256")

    manifest = {
        "status": "ok",
        "benchmark_id": benchmark_id,
        "config": config.to_dict(),
        "snapshot_id": snapshot_id,
        "mapping_version": history.mapping_version,
        "dataset_fingerprint": dataset_fp,
        "cutoff_unix": history.cutoff_unix,
        "training_input": input_summary,
        "trained_on": "history artifacts only (no evaluation/ files read)",
        "effective_spark_params": effective,
        "fixed_settings": FIXED_ALS_SETTINGS,
        "factor_dimensions": {
            "rank": int(np.asarray(factors.user_factors).shape[1]),
            "num_user_factors": int(np.asarray(factors.user_indices).size),
            "num_item_factors": int(np.asarray(factors.item_indices).size),
            "dtype": "float32",
            "user_index_min_max": [int(np.min(factors.user_indices)), int(np.max(factors.user_indices))],
            "item_index_min_max": [int(np.min(factors.item_indices)), int(np.max(factors.item_indices))],
            "spark_ids_contiguous": {
                "users": bool(np.asarray(factors.user_indices).size == history.num_users),
                "items": bool(np.asarray(factors.item_indices).size == history.num_items),
            },
        },
        "factor_coverage": coverage,
        "factor_norms": {
            "user_norm_mean": float(np.linalg.norm(np.asarray(factors.user_factors, dtype=np.float64), axis=1).mean()),
            "item_norm_mean": float(np.linalg.norm(np.asarray(factors.item_factors, dtype=np.float64), axis=1).mean()),
            "user_abs_max": float(np.abs(factors.user_factors).max()),
            "item_abs_max": float(np.abs(factors.item_factors).max()),
        },
        "validation": {
            "factors_pass_validate_factors": True,
            "spark_prediction_agreement": spark_agreement,
            "normal_equation_check": normal_eq,
            "artifact_round_trip_exact": round_trip_exact,
            **extra_diag,
        },
        "artifact": {"factors_file": FACTORS_FILE, "factors_sha256": digest, "factors_bytes": factor_path.stat().st_size},
        "timings_sec": {k: round(v, 3) for k, v in timings.items()},
        "resources_after_fit": res_after_fit,
        "resources_end": res_end,
        "environment": spark_environment(spark),
        **_collect_git_provenance(repo_root),
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    write_manifest_once(out_dir / TRAIN_MANIFEST_FILE, manifest)
    return manifest


def train_and_export_custom(
    spark: Any,
    config: AlsConfig,
    history: HistoryArtifacts,
    snapshot_id: str,
    benchmark_id: str,
    factors_root: Path,
    train_user_idx: np.ndarray,
    train_item_idx: np.ndarray,
    train_value: np.ndarray,
    representation: str,
    artifact_id: Optional[str] = None,
    repo_root: Optional[Path] = None,
    protocol_dir: Optional[Path] = None,
    allow_final: bool = False,
    staging_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train ALS from an explicit (user, item, value) matrix (Signed / residual encodings).

    Does not require the matrix to match history_positives or history_interactions; indices
    must lie in the frozen history mapping. `artifact_id` overrides the output directory name
    when the Spark config_id would collide with another representation (e.g. Signed vs Binary).
    """
    from pyspark.sql import functions as F

    assert_training_snapshot(snapshot_id, allow_final)
    assert_als_namespace_isolated(snapshot_id, factors_root, protocol_dir)
    u = np.asarray(train_user_idx, dtype=np.int64)
    i = np.asarray(train_item_idx, dtype=np.int64)
    v = np.asarray(train_value, dtype=np.float64)
    if not (u.shape == i.shape == v.shape) or u.ndim != 1 or u.size == 0:
        raise ModelValidationError("Custom training arrays must be equal-length non-empty 1-D")
    if not np.isfinite(v).all():
        raise ModelValidationError("Custom training values contain non-finite entries")
    if int(u.min()) < 0 or int(u.max()) >= history.num_users or int(i.min()) < 0 or int(i.max()) >= history.num_items:
        raise ModelValidationError("Custom training indices outside snapshot mapping")
    keys = u * np.int64(history.num_items) + i
    if np.unique(keys).size != keys.size:
        raise ModelValidationError("Duplicate (user, item) pairs in custom training input")

    aid = artifact_id or config.config_id
    out_dir = Path(factors_root) / snapshot_id / benchmark_id / aid
    out_dir.mkdir(parents=True, exist_ok=False)
    timings: Dict[str, float] = {}
    t_all = time.perf_counter()

    train_arrays = {"user_idx": u, "item_idx": i, "value": v}
    expected_cov = expected_factor_coverage(history, train_arrays)
    input_summary: Dict[str, Any] = {
        "family": config.family,
        "representation": representation,
        "artifact_id": aid,
        "source": "custom_training_arrays",
        "num_rows": int(u.size),
        "num_users": int(np.unique(u).size),
        "num_items": int(np.unique(i).size),
        "value_min": float(v.min()),
        "value_max": float(v.max()),
        "value_mean": float(v.mean()),
        "num_positive_values": int((v > 0).sum()),
        "num_negative_values": int((v < 0).sum()),
        "num_zero_values": int((v == 0).sum()),
    }
    timings["input_validation"] = 0.0

    stage = Path(staging_dir) if staging_dir is not None else out_dir / "_spark_input"
    stage.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "user_idx": pa.array(u.astype(np.int32), type=pa.int32()),
                "item_idx": pa.array(i.astype(np.int32), type=pa.int32()),
                "rating": pa.array(v.astype(np.float32), type=pa.float32()),
            }
        ),
        stage / "part-0.parquet",
    )
    df = (
        spark.read.parquet(str(stage))
        .select(
            F.col("user_idx").cast("int").alias("user_idx"),
            F.col("item_idx").cast("int").alias("item_idx"),
            F.col("rating").cast("float").alias("rating"),
        )
    )
    estimator = build_als(config)
    assert_params_respected(config, read_back_params(estimator))

    t0 = time.perf_counter()
    model = estimator.fit(df)
    timings["fit"] = time.perf_counter() - t0
    effective = read_back_params(model)
    assert_params_respected(config, effective)
    if int(model.rank) != config.rank:
        raise ModelValidationError(f"Fitted model rank {model.rank} != configured {config.rank}")
    res_after_fit = resource_snapshot(spark)

    t0 = time.perf_counter()
    factors = export_factors(model, history, snapshot_id, allow_final)
    timings["export"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    coverage = check_factor_coverage(factors, expected_cov)
    spark_agreement = spark_prediction_agreement(spark, model, factors, history)
    normal_eq = normal_equation_check(factors, config, train_arrays, history)
    extra_diag: Dict[str, Any] = {}
    if config.family == FAMILY_EXPLICIT:
        extra_diag["train_fit"] = explicit_train_rmse(factors, train_arrays, history)
    timings["verification"] = time.perf_counter() - t0

    factor_path = out_dir / FACTORS_FILE
    t0 = time.perf_counter()
    digest = save_factors_once(factors, factor_path)
    timings["write_factors"] = time.perf_counter() - t0
    reloaded = load_factors(factor_path, digest)
    round_trip_exact = bool(
        np.array_equal(reloaded.user_indices, factors.user_indices)
        and np.array_equal(reloaded.item_indices, factors.item_indices)
        and np.array_equal(reloaded.user_factors, factors.user_factors)
        and np.array_equal(reloaded.item_factors, factors.item_factors)
    )
    if not round_trip_exact:
        raise ModelValidationError("Factor artifact round trip is not exact")
    timings["total"] = time.perf_counter() - t_all

    dataset_fp = None
    if protocol_dir is not None:
        mp = Path(protocol_dir) / "dataset_manifest.json"
        if mp.exists():
            dataset_fp = json.loads(mp.read_text()).get("dataset_fingerprint_sha256")

    manifest = {
        "status": "ok",
        "benchmark_id": benchmark_id,
        "config": {**config.to_dict(), "artifact_id": aid, "representation": representation},
        "snapshot_id": snapshot_id,
        "mapping_version": history.mapping_version,
        "dataset_fingerprint": dataset_fp,
        "cutoff_unix": history.cutoff_unix,
        "training_input": input_summary,
        "trained_on": "custom Train-only encoding (no evaluation/ files read)",
        "effective_spark_params": effective,
        "fixed_settings": FIXED_ALS_SETTINGS,
        "factor_dimensions": {
            "rank": int(np.asarray(factors.user_factors).shape[1]),
            "num_user_factors": int(np.asarray(factors.user_indices).size),
            "num_item_factors": int(np.asarray(factors.item_indices).size),
            "dtype": "float32",
        },
        "factor_coverage": coverage,
        "factor_norms": {
            "user_norm_mean": float(np.linalg.norm(np.asarray(factors.user_factors, dtype=np.float64), axis=1).mean()),
            "item_norm_mean": float(np.linalg.norm(np.asarray(factors.item_factors, dtype=np.float64), axis=1).mean()),
            "user_abs_max": float(np.abs(factors.user_factors).max()),
            "item_abs_max": float(np.abs(factors.item_factors).max()),
            "n_exact_zero_user_factors": int(np.sum(np.all(np.asarray(factors.user_factors) == 0, axis=1))),
            "n_exact_zero_item_factors": int(np.sum(np.all(np.asarray(factors.item_factors) == 0, axis=1))),
        },
        "validation": {
            "factors_pass_validate_factors": True,
            "spark_prediction_agreement": spark_agreement,
            "normal_equation_check": normal_eq,
            "artifact_round_trip_exact": round_trip_exact,
            **extra_diag,
        },
        "artifact": {"factors_file": FACTORS_FILE, "factors_sha256": digest, "factors_bytes": factor_path.stat().st_size},
        "timings_sec": {k: round(v, 3) for k, v in timings.items()},
        "resources_after_fit": res_after_fit,
        "resources_end": resource_snapshot(spark),
        "environment": spark_environment(spark),
        **_collect_git_provenance(repo_root),
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    write_manifest_once(out_dir / TRAIN_MANIFEST_FILE, manifest)
    return manifest


def record_failure(
    config: AlsConfig, snapshot_id: str, benchmark_id: str, factors_root: Path, exc: BaseException,
    elapsed: float, repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Persist a failed attempt so it appears in every consolidated table (never silently skipped)."""
    out_dir = Path(factors_root) / snapshot_id / benchmark_id / config.config_id
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "failed",
        "benchmark_id": benchmark_id,
        "config": config.to_dict(),
        "snapshot_id": snapshot_id,
        "failure": {"type": type(exc).__name__, "message": str(exc)[:2000]},
        "elapsed_sec": round(elapsed, 3),
        **_collect_git_provenance(repo_root),
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    write_manifest_once(out_dir / TRAIN_MANIFEST_FILE, manifest)
    return manifest


def run_training(
    protocol_dir: Path,
    factors_root: Path,
    benchmark_id: str,
    config_ids: Optional[Sequence[str]] = None,
    snapshot_id: str = DEV_SNAPSHOT_ID,
    repo_root: Optional[Path] = None,
    configs: Optional[Sequence[AlsConfig]] = None,
    allow_final: bool = False,
) -> List[Dict[str, Any]]:
    """Train + export the requested declared configurations, one fresh Spark session each.

    Failures are recorded (never skipped silently) and do not stop the remaining configurations.
    Only `<snapshot>/history/` is read; evaluation artifacts are never opened.

    `configs` (M2a.2) supplies explicit `AlsConfig`s from a separately declared design instead of
    the frozen M2a grid; the M2a grid itself remains closed (`config_by_id` still rejects ids
    outside it). Passing both `configs` and `config_ids` is an error.
    """
    from loguru import logger

    from src.evaluation.snapshots import load_history_artifacts

    assert_training_snapshot(snapshot_id, allow_final)
    assert_als_namespace_isolated(snapshot_id, factors_root, protocol_dir)
    if configs is not None and config_ids:
        raise ValueError("Pass either explicit `configs` or declared-grid `config_ids`, not both")
    history = load_history_artifacts(Path(protocol_dir) / "snapshots" / snapshot_id / "history")
    if configs is not None:
        wanted = list(configs)
        if len({c.config_id for c in wanted}) != len(wanted):
            raise ValueError("Duplicate configuration ids in the explicit configuration list")
    else:
        wanted = [config_by_id(c) for c in config_ids] if config_ids else declared_grid()
    results: List[Dict[str, Any]] = []
    for cfg in wanted:
        t0 = time.perf_counter()
        spark = None
        try:
            spark = create_spark_session(f"m2a-{cfg.config_id}")
            spark.sparkContext.setLogLevel("WARN")
            logger.info(f"[{benchmark_id}] training {cfg.config_id}")
            m = train_and_export_one(spark, cfg, history, snapshot_id, benchmark_id, factors_root,
                                     repo_root=repo_root, protocol_dir=protocol_dir, allow_final=allow_final)
            logger.info(f"[{benchmark_id}] {cfg.config_id} ok: fit {m['timings_sec']['fit']}s export {m['timings_sec']['export']}s")
        except BaseException as exc:  # noqa: BLE001 - recorded, then continue with the next configuration
            if isinstance(exc, KeyboardInterrupt):
                raise
            logger.error(f"[{benchmark_id}] {cfg.config_id} FAILED: {type(exc).__name__}: {exc}")
            try:
                m = record_failure(cfg, snapshot_id, benchmark_id, factors_root, exc, time.perf_counter() - t0, repo_root)
            except FileExistsError:
                m = {"status": "failed", "config": cfg.to_dict(), "failure": {"type": type(exc).__name__, "message": str(exc)}}
        finally:
            if spark is not None:
                spark.stop()
        results.append(m)
    return results


__all__ = [
    "AlsConfig",
    "DEV_SNAPSHOT_ID",
    "DEV_SNAPSHOT_IDS",
    "FINAL_SNAPSHOT_ID",
    "ML1M_DEV_SNAPSHOT_ID",
    "ML1M_FINAL_SNAPSHOT_ID",
    "FAMILIES",
    "FAMILY_EXPLICIT",
    "FAMILY_IMPLICIT",
    "FACTORS_FILE",
    "FIXED_ALS_SETTINGS",
    "GLOBAL_SEED",
    "MAX_ITER",
    "PILOT_CONFIG_IDS",
    "SPARK_SETTINGS",
    "TRAIN_MANIFEST_FILE",
    "assert_als_namespace_isolated",
    "assert_dev_snapshot",
    "assert_params_respected",
    "assert_training_snapshot",
    "build_als",
    "check_factor_coverage",
    "config_by_id",
    "create_spark_session",
    "declared_grid",
    "explicit_train_rmse",
    "export_factors",
    "expected_factor_coverage",
    "factors_from_frames",
    "float64_dot_pairs",
    "grid_declaration",
    "load_factors",
    "load_training_frame",
    "normal_equation_check",
    "read_back_params",
    "read_training_arrays",
    "run_training",
    "record_failure",
    "save_factors_once",
    "spark_prediction_agreement",
    "train_and_export_one",
    "train_and_export_custom",
    "validate_training_input",
]
