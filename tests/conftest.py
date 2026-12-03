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
