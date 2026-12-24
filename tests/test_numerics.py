"""Reference comparisons, resampling streams and thread settings."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src import numerics, reproduce
from src.files import ROOT, read_json

try:
    import numpy as np
    from threadpoolctl import threadpool_info, threadpool_limits
except ImportError:
    np = None
else:
    from src import intervals


class ReferenceTests(unittest.TestCase):
    def test_counts_and_flags_require_exact_types_and_values(self):
        reproduce.matches({"pairs": 768}, {"pairs": 768})
        for actual, expected in (
            (768.0, 768),
            (768.0000000001, 768),
            (10**12 + 1, 10**12),
            (True, 1),
            (1, True),
        ):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                reproduce.matches(actual, expected)

    def test_reference_float_tolerance_has_both_bounds(self):
        self.assertEqual(numerics.FLOAT_TOLERANCE, {"rel_tol": 1e-11, "abs_tol": 1e-11})
        reproduce.matches(9e-12, 0.0)
        reproduce.matches(1000.0 + 9e-9, 1000.0)
        for actual, expected in ((2e-11, 0.0), (1000.0 + 2e-8, 1000.0), (True, 1.0)):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                reproduce.matches(actual, expected)

    def test_heldout_csv_keeps_pair_counts_exact(self):
        archived = [{"tick": "48", "endpoint": "cells", "pairs_per_comparison": "72"}]
        row = {"tick": 48, "endpoint": "cells", "pairs_per_comparison": 72}
        reproduce.validate_heldout([row], archived)
        with self.assertRaises(ValueError):
            reproduce.validate_heldout([dict(row, pairs_per_comparison=72.0000000001)], archived)

    def test_feature_checks_have_their_own_tolerance(self):
        with numerics.settings("raw-windows") as info:
            self.assertNotIn("float_tolerance", info)
            self.assertEqual(info["feature_tolerance"], {"rtol": 1e-12, "atol": 1e-14})

    def test_stdlib_smoke_omits_sampling_metadata(self):
        with TemporaryDirectory() as directory:
            proc = subprocess.run(
                [sys.executable, "-S", "-m", "src.reproduce", "smoke", "--output-dir", directory],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            folder = Path(json.loads(proc.stdout)["run_directory"])
            manifest = read_json(folder / "run_manifest.json")
            self.assertIsNone(manifest["seeds"])
            self.assertEqual(manifest["numerics"]["rng"], {})
            self.assertEqual(manifest["numerics"]["blas_pools"], [])
            self.assertEqual(manifest["config_inputs"]["exploration"]["pin_status"], "pinned")


@unittest.skipIf(np is None, "Install requirements.txt for the numerical tests")
class StreamTests(unittest.TestCase):
    # Captured from the pre-change implementation at 53ec39a with NumPy 2.3.5.
    def test_seed_weights_precede_map_weights_on_one_stream(self):
        seed, maps = intervals.weights(4, 5, 3, 2026112201)
        np.testing.assert_array_equal(seed, [[0, 3, 0, 1], [1, 2, 0, 1], [2, 0, 1, 1]])
        np.testing.assert_array_equal(maps, [[1, 0, 0, 2, 2], [0, 0, 1, 1, 3], [2, 1, 1, 0, 1]])

    def test_integer_draws_use_pcg64(self):
        rng = intervals.generator(220211119)
        self.assertEqual(type(rng.bit_generator).__name__, "PCG64")
        np.testing.assert_array_equal(rng.integers(4, size=(2, 4)), [[1, 3, 1, 1], [0, 1, 2, 2]])
        np.testing.assert_array_equal(
            rng.integers(5, size=(2, 5)), [[1, 3, 3, 2, 1], [3, 1, 1, 3, 0]]
        )

    def test_archived_unsigned_lcg(self):
        draws = intervals.decision_seed_draws(np.array([1.0, 3.0, 9.0, 27.0]), 6, 101)
        np.testing.assert_array_equal(draws, [9.0, 9.5, 16.5, 3.5, 9.5, 2.5])

    def test_in_process_limits_restore_existing_blas_settings(self):
        def counts():
            return [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]

        with threadpool_limits(limits=2, user_api="blas"):
            initial = counts()
            with numerics.settings("all") as record:
                self.assertEqual(counts(), [1] * len(initial))
                self.assertEqual([p["num_threads"] for p in record["blas_pools"]], counts())
                self.assertEqual(set(record["rng"]), set(numerics.STREAMS))
            self.assertEqual(counts(), initial)

    def test_direct_matrix_product_respects_and_restores_the_limit(self):
        observed = []

        class Weights(np.ndarray):
            def __matmul__(self, other):
                observed.append(
                    [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]
                )
                return np.asarray(self) @ other

        with threadpool_limits(limits=2, user_api="blas"):
            before = [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]
            weights = np.ones((1, 2)).view(Weights)
            result = intervals.crossed(np.ones((2, 2)), (weights, np.ones((1, 2))))
            np.testing.assert_array_equal(result, [1.0])
            self.assertEqual(observed, [[1] * len(before)])
            after = [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"]
            self.assertEqual(before, after)

    def test_audit_chain_records_both_comparisons(self):
        with numerics.settings("audit-chain") as info:
            self.assertEqual(info["float_tolerance"], numerics.FLOAT_TOLERANCE)
            self.assertEqual(info["feature_tolerance"], numerics.FEATURE_TOLERANCE)
            self.assertEqual(info["rng"], {"stress": "PCG64"})

    def test_cli_records_the_limits_and_seed_used(self):
        with TemporaryDirectory() as directory:
            proc = subprocess.run(
                [sys.executable, "-m", "src.reproduce", "cross-chip", "--output-dir", directory],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
                env={**os.environ, **dict.fromkeys(numerics.THREAD_VARS, "4")},
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            folder = Path(json.loads(proc.stdout)["run_directory"])
            manifest = read_json(folder / "run_manifest.json")
            info = manifest["numerics"]
            self.assertEqual(info["rng"], {"cross-chip": "LCG32"})
            self.assertEqual(info["thread_environment"], dict.fromkeys(numerics.THREAD_VARS, "1"))
            for pool in info["blas_pools"]:
                self.assertEqual(pool["num_threads"], 1)
            self.assertEqual(info["float_tolerance"], numerics.FLOAT_TOLERANCE)
            self.assertEqual(info["integer_comparison"], "exact")
            self.assertEqual(info["numpy_version"], np.__version__)
            spec = read_json(folder / "study.yaml")
            self.assertEqual(manifest["seeds"], spec["first_day_22554"]["seeds"])


if __name__ == "__main__":
    unittest.main()
