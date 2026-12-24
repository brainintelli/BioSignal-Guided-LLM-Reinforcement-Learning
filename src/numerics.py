"""Numerical settings shared by the CLI, reference checks and run manifest."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, TypedDict


class FeatureTolerance(TypedDict):
    rtol: float
    atol: float


FLOAT_TOLERANCE = {"rel_tol": 1e-11, "abs_tol": 1e-11}
FEATURE_TOLERANCE: FeatureTolerance = {"rtol": 1e-12, "atol": 1e-14}
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
# Each command lists only the streams it actually uses. Audit-chain reruns stress.
STREAMS = {
    "exploration-intervals": {
        "supplement": "PCG64",
        "archive_tick": "PCG64",
        "archive_decisions": "LCG32",
    },
    "score": "PCG64",
    "stress": "PCG64",
    "stimulation": "PCG64",
    "cross-chip": "LCG32",
    "heldout": "PCG64",
}


def configure_cli_threads() -> None:
    """Set startup defaults before importing any analysis routines."""
    for key in THREAD_VARS:
        os.environ[key] = "1"


@contextmanager
def settings(command: str) -> Iterator[dict[str, Any]]:
    """Capture thread counts inside the same limit used for the computation."""
    target = "stress" if command == "audit-chain" else command
    if target == "all":
        streams = STREAMS
    elif target in STREAMS:
        streams = {target: STREAMS[target]}
    else:
        streams = {}
    record: dict[str, Any] = {
        "rng": streams,
        "thread_environment": {key: os.environ.get(key) for key in THREAD_VARS},
        "blas_pools": [],
    }
    if command in {"smoke", "exploration"} or streams:
        record["float_tolerance"] = FLOAT_TOLERANCE
        record["integer_comparison"] = "exact"
    if command in {"raw-windows", "audit-chain"}:
        record["feature_tolerance"] = FEATURE_TOLERANCE
    if not streams:
        yield record
        return

    # Load the backend first so an already initialized pool is limited too.
    # Keep the standard-library commands usable without either dependency.
    import numpy as np
    from threadpoolctl import threadpool_info, threadpool_limits

    record["numpy_version"] = np.__version__
    with threadpool_limits(limits=1, user_api="blas"):
        record["blas_pools"] = [
            {key: pool.get(key) for key in ("internal_api", "version", "num_threads")}
            for pool in threadpool_info()
            if pool["user_api"] == "blas"
        ]
        yield record
