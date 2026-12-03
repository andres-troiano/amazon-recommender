"""Shared pytest fixtures and marker registration for Protocol v1 tests."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "spark: tests requiring a local JVM / PySpark runtime")
    config.addinivalue_line(
        "markers", "real_data: tests verifying materialized protocol_v1 real-dataset artifacts"
    )


def _java_available() -> bool:
    java_bin = shutil.which("java")
    if not java_bin:
        return False
    try:
        proc = subprocess.run([java_bin, "-version"], capture_output=True, text=True, timeout=5)
        return proc.returncode == 0
    except Exception:  # noqa: BLE001
        return False


@pytest.fixture(scope="session")
def spark():
    """Session-scoped local PySpark SparkSession; skipped cleanly if Java is absent."""
    if not _java_available():
        pytest.skip("Java runtime not available on host; run Spark tests inside Docker.")

    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.master("local[2]")
        .appName("amazon-recommender-tests")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


TINY_CUTOFF = 1_388_534_400
_DAY = 86_400


@pytest.fixture(scope="session")
def tiny_snapshot(tmp_path_factory):
    """Hand-checkable 12-item snapshot (user idx: hA=0, u1=1, u2=2, u3=3, u4=4).

    History (< cutoff):
      hA: i00..i11 all 5*   (anchor so every item is in the catalog)
      u1: i00 5*, i01 2*          seen {0,1}   hist_pos 1  bin 1-2
      u2: i00 4*, i05 1*          seen {0,5}   hist_pos 1  bin 1-2
      u3: i00..i09 5*             seen {0..9}  hist_pos 10 bin 10-19
      u4: i00 2*                  seen {0}     hist_pos 0  bin 1-2
    Evaluation (>= cutoff):
      u1: i02,i03,i04 5* (targets), i05 3* (not relevant)  |C|=10
      u2: i06 5*                                            |C|=10
      u3: i10 5*                                            |C|=2
      u4: i07 5*                                            |C|=11  (Rule A only)
      zcold1: i02 5*, zcold2: i03 5*, zcold3: i04 2*  (cold users; zcold3 has no target)
    """
    import pandas as pd

    from src.evaluation.snapshots import build_snapshot, load_evaluation_snapshot

    def row(u, i, r, t):
        return {"user_id": u, "item_id": f"i{i:02d}", "rating": r, "unix_timestamp": t}

    h_ts, e_ts = TINY_CUTOFF - 10 * _DAY, TINY_CUTOFF + _DAY
    hist = [row("hA", j, 5.0, h_ts) for j in range(12)]
    hist += [row("u1", 0, 5.0, h_ts), row("u1", 1, 2.0, h_ts)]
    hist += [row("u2", 0, 4.0, h_ts), row("u2", 5, 1.0, h_ts)]
    hist += [row("u3", j, 5.0, h_ts) for j in range(10)]
    hist += [row("u4", 0, 2.0, h_ts)]
    ev = [row("u1", 2, 5.0, e_ts), row("u1", 3, 5.0, e_ts), row("u1", 4, 5.0, e_ts), row("u1", 5, 3.0, e_ts)]
    ev += [row("u2", 6, 5.0, e_ts), row("u3", 10, 5.0, e_ts), row("u4", 7, 5.0, e_ts)]
    ev += [row("zcold1", 2, 5.0, e_ts), row("zcold2", 3, 5.0, e_ts), row("zcold3", 4, 2.0, e_ts)]
    out = tmp_path_factory.mktemp("tiny_snapshot") / "snap"
    build_snapshot("dev_train_to_val", pd.DataFrame(hist), pd.DataFrame(ev), TINY_CUTOFF, out)
    return load_evaluation_snapshot(out)
