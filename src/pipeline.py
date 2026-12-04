"""Command-line interface for orchestrating the project workflow.

Supports Protocol v1 data preparation (`prepare-data`, `build-snapshots`), the
Validation baseline benchmark (`benchmark-baselines`) and the M2a ALS benchmark
(`train-als` in Docker/Spark, `benchmark-als` in NumPy), Development snapshot only, while
preserving legacy Stage 2/3 commands (`etl`, `train_als`, `serve_api`) untouched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Support direct script execution (`python src/pipeline.py`), module execution
# (`python -m src.pipeline`), and installed console script entry points.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.config import get_config
from src.utils.data import download_file
from src.utils.logging import logger, setup_logging


def _handle_etl(_: argparse.Namespace) -> int:
    logger.info("ETL step not yet implemented.")
    return 0


def _handle_train(_: argparse.Namespace) -> int:
    logger.info("Training step not yet implemented.")
    return 0


def _handle_eval(_: argparse.Namespace) -> int:
    logger.info("Evaluation step not yet implemented.")
    return 0


def _handle_deploy(_: argparse.Namespace) -> int:
    logger.info("Deployment step not yet implemented.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Amazon Recommender System — pipeline orchestrator"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- Protocol v1 (M1.1a) commands ---
    prepare_parser = subparsers.add_parser(
        "prepare-data",
        help="Validate raw reviews contract, write canonical table and G1 temporal splits (Spark)",
    )
    prepare_parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to raw reviews file (JSON/JSON.GZ/CSV/TSV). Defaults to RAW_REVIEWS_PATH in config",
    )
    prepare_parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for protocol_v1 data. Defaults to cfg.protocol_data_dir",
    )
    prepare_parser.add_argument(
        "--split",
        type=str,
        default="g1",
        choices=["g1", "ml1m_g1"],
        help="Temporal split identifier (approved: g1 for Electronics, ml1m_g1 for MovieLens 1M)",
    )
    prepare_parser.add_argument(
        "--dataset-id",
        type=str,
        default="amazon_electronics_5core",
        help="Canonical dataset identifier recorded in manifests",
    )
    prepare_parser.add_argument(
        "--t1-unix",
        type=int,
        default=None,
        help="Optional override for Train/Val cutoff Unix timestamp",
    )
    prepare_parser.add_argument(
        "--t2-unix",
        type=int,
        default=None,
        help="Optional override for Val/Test cutoff Unix timestamp",
    )
    prepare_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing protocol_v1 canonical/split outputs if present",
    )

    snapshots_parser = subparsers.add_parser(
        "build-snapshots",
        help="Build isolated history and evaluation snapshots from materialized temporal splits",
    )
    snapshots_parser.add_argument(
        "--protocol-dir",
        type=str,
        default=None,
        help="Protocol data directory. Defaults to cfg.protocol_data_dir",
    )
    snapshots_parser.add_argument(
        "--split",
        type=str,
        default="g1",
        choices=["g1", "ml1m_g1"],
        help="Temporal split identifier (approved: g1 or ml1m_g1)",
    )
    snapshots_parser.add_argument(
        "--snapshots",
        nargs="+",
        default=["dev_train_to_val", "final_trainval_to_test"],
        choices=[
            "dev_train_to_val",
            "final_trainval_to_test",
            "ml1m_dev_train_to_val",
            "ml1m_final_trainval_to_test",
        ],
        help="Snapshot IDs to build",
    )
    snapshots_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing snapshot directories if present",
    )

    benchmark_parser = subparsers.add_parser(
        "benchmark-baselines",
        help="Run the M1.2 Validation baseline benchmark on dev_train_to_val (Development snapshot only)",
    )
    benchmark_parser.add_argument(
        "--protocol-dir", type=str, default=None, help="Protocol v1 data directory (default cfg.protocol_data_dir)"
    )
    benchmark_parser.add_argument(
        "--runs-root", type=str, default=None, help="Run output root (default cfg.protocol_artifacts_dir/runs)"
    )
    benchmark_parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging (JSON only)")

    train_als_proto = subparsers.add_parser(
        "train-als",
        help="M2a stage 1 (Spark/Docker): train ALS on dev_train_to_val HISTORY only and export verified factors",
    )
    train_als_proto.add_argument("--protocol-dir", type=str, default=None)
    train_als_proto.add_argument("--factors-root", type=str, default=None, help="default cfg.protocol_artifacts_dir/factors")
    train_als_proto.add_argument("--benchmark-id", type=str, default=None, help="reuse an id to add configurations to a benchmark")
    train_als_proto.add_argument("--config-ids", nargs="+", default=None, help="declared config ids (default: whole grid)")
    train_als_proto.add_argument("--pilot", action="store_true", help="train only the declared pilot configurations")

    bench_als = subparsers.add_parser(
        "benchmark-als",
        help="M2a stage 2 (NumPy): evaluate exported ALS factors on Validation (dev_train_to_val only)",
    )
    bench_als.add_argument("--benchmark-id", type=str, required=True)
    bench_als.add_argument("--protocol-dir", type=str, default=None)
    bench_als.add_argument("--runs-root", type=str, default=None)
    bench_als.add_argument("--factors-root", type=str, default=None)
    bench_als.add_argument("--config-ids", nargs="+", default=None)
    bench_als.add_argument("--pilot", action="store_true")
    bench_als.add_argument("--summarize", action="store_true", help="write the consolidated summary run for the benchmark id")
    bench_als.add_argument("--no-mlflow", action="store_true")

    # --- Legacy commands (preserved unchanged for historical compatibility) ---
    etl_parser = subparsers.add_parser("etl", help="[Legacy] Run Stage 2 ETL & feature engineering")
    etl_parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to raw reviews file (CSV/TSV). Defaults to RAW_REVIEWS_PATH in config",
    )
    etl_parser.add_argument(
        "--min-interactions",
        type=int,
        default=None,
        help="Minimum interactions threshold per user/item (default from config)",
    )
    etl_parser.set_defaults(func=_handle_etl)

    train_parser = subparsers.add_parser("train", help="Train recommendation models")
    train_parser.set_defaults(func=_handle_train)

    train_als_parser = subparsers.add_parser("train_als", help="[Legacy] Train ALS model")
    train_als_parser.add_argument("--rank", type=int, default=50)
    train_als_parser.add_argument("--reg", type=float, default=0.1)
    train_als_parser.add_argument("--alpha", type=float, default=1.0)
    train_als_parser.add_argument("--maxiter", type=int, default=10)
    train_als_parser.add_argument(
        "--sample-fraction",
        type=float,
        default=1.0,
        help="Optional fraction (0-1] to subsample interactions for faster dev",
    )
    train_als_parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Random seed used for subsampling",
    )
    train_als_parser.set_defaults(func=_handle_train)

    serve_parser = subparsers.add_parser("serve_api", help="Run FastAPI serving layer")
    serve_parser.add_argument("--host", type=str, default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.set_defaults(func=_handle_deploy)

    eval_parser = subparsers.add_parser("eval", help="Evaluate trained models")
    eval_parser.set_defaults(func=_handle_eval)

    deploy_parser = subparsers.add_parser("deploy", help="Serve models via API")
    deploy_parser.set_defaults(func=_handle_deploy)

    return parser


def main(argv: list[str] | None = None) -> int:
    # Initialize config and logging as early as possible
    cfg = get_config()
    setup_logging(log_level=cfg.log_level)

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "prepare-data":
        from src.etl.protocol_data import prepare_protocol_data

        input_path = Path(args.input) if args.input else cfg.raw_reviews_path
        output_dir = Path(args.output_dir) if args.output_dir else cfg.protocol_data_dir

        if not input_path.exists():
            logger.info(
                f"Input file not found at {input_path}. Attempting download from configured URL."
            )
            download_file(cfg.raw_reviews_url, input_path)

        logger.info(
            f"Starting Protocol v1 prepare-data: input={input_path}, output_dir={output_dir}, "
            f"split={args.split}, force={args.force}"
        )
        result = prepare_protocol_data(
            input_path=input_path,
            output_dir=output_dir,
            split_id=args.split,
            dataset_id=args.dataset_id,
            t1_unix=args.t1_unix,
            t2_unix=args.t2_unix,
            force=bool(args.force),
        )
        parts = result.split_manifest["partitions"]
        logger.info(
            f"Protocol v1 data preparation complete | "
            f"total={result.split_manifest['total_rows']:,} | "
            f"train={parts['train']['rows']:,} | val={parts['val']['rows']:,} | test={parts['test']['rows']:,}"
        )
        return 0

    if args.command == "build-snapshots":
        from src.evaluation.snapshots import build_snapshots_from_split

        protocol_dir = Path(args.protocol_dir) if args.protocol_dir else cfg.protocol_data_dir
        logger.info(
            f"Building Protocol v1 snapshots: protocol_dir={protocol_dir}, "
            f"split={args.split}, snapshots={args.snapshots}, force={args.force}"
        )
        build_snapshots_from_split(
            protocol_dir=protocol_dir,
            split_id=args.split,
            snapshot_ids=args.snapshots,
            force=bool(args.force),
        )
        return 0

    if args.command == "benchmark-baselines":
        from src.evaluation.baseline_benchmark import DEV_SNAPSHOT_ID, run_validation_baselines
        from src.evaluation.snapshots import load_evaluation_snapshot

        protocol_dir = Path(args.protocol_dir) if args.protocol_dir else cfg.protocol_data_dir
        runs_root = Path(args.runs_root) if args.runs_root else cfg.protocol_artifacts_dir / "runs"
        snapshot = load_evaluation_snapshot(protocol_dir / "snapshots" / DEV_SNAPSHOT_ID)
        summary = run_validation_baselines(snapshot, runs_root, log_to_mlflow=not args.no_mlflow)
        logger.info(f"Baseline benchmark complete | summary run: {summary['summary_dir']}")
        return 0

    if args.command == "train-als":
        from src.evaluation.als_benchmark import new_benchmark_id
        from src.models.als_protocol import PILOT_CONFIG_IDS, run_training

        protocol_dir = Path(args.protocol_dir) if args.protocol_dir else cfg.protocol_data_dir
        factors_root = Path(args.factors_root) if args.factors_root else cfg.protocol_artifacts_dir / "factors"
        benchmark_id = args.benchmark_id or new_benchmark_id()
        ids = list(PILOT_CONFIG_IDS) if args.pilot else args.config_ids
        logger.info(f"M2a train-als | benchmark_id={benchmark_id} | configs={ids or 'whole declared grid'}")
        results = run_training(protocol_dir, factors_root, benchmark_id, ids, repo_root=_PROJECT_ROOT)
        logger.info(f"benchmark_id={benchmark_id} | ok={sum(r['status'] == 'ok' for r in results)} | "
                    f"failed={sum(r['status'] != 'ok' for r in results)}")
        return 0 if all(r["status"] == "ok" for r in results) else 1

    if args.command == "benchmark-als":
        from src.evaluation.als_benchmark import (
            CANONICAL_BASELINE_SUMMARY_ID, evaluate_benchmark, load_baseline_references, summarize_benchmark,
        )
        from src.evaluation.baseline_benchmark import DEV_SNAPSHOT_ID
        from src.evaluation.snapshots import load_evaluation_snapshot
        from src.models.als_protocol import PILOT_CONFIG_IDS

        protocol_dir = Path(args.protocol_dir) if args.protocol_dir else cfg.protocol_data_dir
        runs_root = Path(args.runs_root) if args.runs_root else cfg.protocol_artifacts_dir / "runs"
        factors_root = Path(args.factors_root) if args.factors_root else cfg.protocol_artifacts_dir / "factors"
        snapshot = load_evaluation_snapshot(protocol_dir / "snapshots" / DEV_SNAPSHOT_ID)
        ids = list(PILOT_CONFIG_IDS) if args.pilot else args.config_ids
        if not args.summarize or ids:
            out = evaluate_benchmark(snapshot, runs_root, factors_root, args.benchmark_id, ids,
                                     log_to_mlflow=not args.no_mlflow, repo_root=_PROJECT_ROOT)
            logger.info(f"evaluated {len(out['results'])} configuration(s) for {args.benchmark_id}")
        if args.summarize:
            refs = load_baseline_references(runs_root, snapshot.snapshot_id, CANONICAL_BASELINE_SUMMARY_ID)
            res = summarize_benchmark(snapshot, runs_root, factors_root, args.benchmark_id, refs,
                                      log_to_mlflow=not args.no_mlflow, repo_root=_PROJECT_ROOT,
                                      declaration_path=_PROJECT_ROOT / "docs/local/m2a/search_space_declaration.json")
            logger.info(f"M2a summary run: {res['summary_dir']}")
        return 0

    if args.command == "etl":
        from pyspark.sql import SparkSession
        from src.etl.feature_engineering import compute_popularity, save_popularity
        from src.etl.spark_preprocess import preprocess_reviews

        input_path = Path(args.input) if args.input else cfg.raw_reviews_path
        min_interactions = (
            args.min_interactions if args.min_interactions is not None else cfg.min_interactions
        )

        if not input_path.exists():
            logger.info(
                f"Input file not found at {input_path}. Attempting download from configured URL."
            )
            download_file(cfg.raw_reviews_url, input_path)

        logger.info(
            f"Starting ETL with input={input_path}, min_interactions={min_interactions}"
        )
        outputs = preprocess_reviews(
            input_path=input_path, output_dir=cfg.data_processed_dir, min_interactions=min_interactions
        )

        spark = SparkSession.builder.getOrCreate()
        try:
            interactions_df = spark.read.parquet(outputs["interactions"])
            popularity_df = compute_popularity(interactions_df)
            popular_path = save_popularity(popularity_df, cfg.data_processed_dir)
            logger.info(f"Saved popularity table to: {popular_path}")
        finally:
            spark.stop()

        return 0

    if args.command == "train_als":
        from pyspark.sql import SparkSession
        from src.models.als import train_als

        spark = SparkSession.builder.getOrCreate()
        try:
            interactions_path = cfg.data_processed_dir / "interactions.parquet"
            interactions_df = spark.read.parquet(str(interactions_path))
            if 0.0 < getattr(args, "sample_fraction", 1.0) < 1.0:
                frac = float(args.sample_fraction)
                seed = int(args.sample_seed)
                logger.info(f"Subsampling interactions with fraction={frac}, seed={seed}")
                interactions_df = interactions_df.sample(withReplacement=False, fraction=frac, seed=seed)
            result = train_als(
                spark=spark,
                interactions_df=interactions_df,
                artifacts_dir=cfg.artifacts_dir,
                rank=args.rank,
                reg=args.reg,
                alpha=args.alpha,
                maxIter=args.maxiter,
            )
            logger.info(
                f"✅ Trained ALS: RMSE={result.metrics['rmse']:.4f}, P@10={result.metrics['precision@k']:.4f}, NDCG@10={result.metrics['ndcg@k']:.4f}"
            )
            if result.run_id:
                logger.info(f"MLflow run_id: {result.run_id}")
        finally:
            spark.stop()

        return 0

    if args.command == "serve_api":
        import uvicorn

        logger.info("Starting serving API on FastAPI (http://localhost:8000/docs)")
        try:
            from src.serving.api import app as fastapi_app  # type: ignore
        except ModuleNotFoundError:
            try:
                from serving.api import app as fastapi_app  # type: ignore
            except ModuleNotFoundError:
                import sys as _sys
                from pathlib import Path as _Path

                _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
                from src.serving.api import app as fastapi_app  # type: ignore
        uvicorn.run(fastapi_app, host=args.host, port=args.port, reload=False)
        return 0

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
