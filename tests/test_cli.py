import json
import math
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src import reproduce
from src.files import read_json, sha256

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-B", "-m", "src.reproduce", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )


class CliArgumentTests(unittest.TestCase):
    def check_arguments(self, command, args, rejected=None):
        with (
            patch.object(sys, "argv", ["reproduce", command, *args]),
            patch.dict(os.environ),
            patch.object(reproduce, "run", return_value=(Path("run"), {})) as run,
            redirect_stdout(StringIO()) as stdout,
            redirect_stderr(StringIO()) as stderr,
        ):
            if rejected is None:
                self.assertEqual(reproduce.main(), 0)
                run.assert_called_once()
                return
            with self.assertRaises(SystemExit) as error:
                reproduce.main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn(rejected, stderr.getvalue().splitlines()[-1])
            self.assertEqual(stdout.getvalue(), "")
            run.assert_not_called()

    def test_external_inputs_are_required_exactly_where_used(self):
        inputs = {
            "--archive": {"audit-chain", "archived-code"},
            "--data-dir": {"verify-h5", "raw-windows", "audit-chain"},
        }
        for command in reproduce.COMMANDS:
            required = {flag for flag, commands in inputs.items() if command in commands}
            args = [f"{flag}=local" for flag in sorted(required)]
            with self.subTest(command=command):
                self.check_arguments(command, args)
            for flag in inputs:
                with self.subTest(command=command, toggle=flag):
                    # Omit a required input or supply an unused one.
                    invalid = [f"{key}=local" for key in sorted(required ^ {flag})]
                    self.check_arguments(command, invalid, rejected=flag)
            with self.subTest(command=command, flag="--stress-only"):
                rejected = None if command == "verify-h5" else "--stress-only"
                self.check_arguments(command, [*args, "--stress-only"], rejected)

    def test_unused_inputs_do_not_create_a_run(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "runs"
            for flag in ("--archive", "--data-dir"):
                with self.subTest(flag=flag):
                    process = run_cli("smoke", flag, "unused", "--output-dir", str(output))
                    self.assertEqual(process.returncode, 2, process.stderr)
                    self.assertIn(flag, process.stderr.splitlines()[-1])
                    self.assertEqual(process.stdout, "")
                    self.assertFalse(output.exists())


class SmokeCliTests(unittest.TestCase):
    def run_smoke(self, output_root):
        process = run_cli("smoke", "--output-dir", str(output_root))
        self.assertEqual(process.returncode, 0, process.stderr or process.stdout)
        report = json.loads(process.stdout)
        self.assertEqual(report["command"], "smoke")
        run_directory = Path(report["run_directory"])
        self.assertEqual(run_directory.parent, output_root)
        self.assertTrue(run_directory.is_dir())
        return run_directory, report["summary"]

    def check_run(self, run_directory, summary, input_hashes, config_hash, expected):
        manifest = read_json(run_directory / "run_manifest.json")
        self.assertEqual(manifest["command"], "smoke")
        self.assertEqual(manifest["input_sha256"], input_hashes)
        self.assertEqual(manifest["config_sha256"], config_hash)
        self.assertEqual(set(manifest["outputs"]), {"result.json", "study.yaml"})
        for name, digest in manifest["outputs"].items():
            with self.subTest(output=name):
                self.assertEqual(sha256(run_directory / name), digest)
        self.assertEqual(manifest["outputs"]["study.yaml"], config_hash)

        result = read_json(run_directory / "result.json")
        self.assertEqual(summary, result)
        for field in ("pairs", "wins", "ties", "losses"):
            with self.subTest(field=field):
                self.assertIs(type(result[field]), int)
                self.assertEqual(result[field], expected[field])
        actual_mean = result["mean_difference"]
        expected_mean = expected["mean_difference"]
        self.assertIn(type(actual_mean), (int, float))
        self.assertTrue(
            math.isclose(actual_mean, expected_mean, **reproduce.numerics.FLOAT_TOLERANCE),
            f"mean_difference: measured {actual_mean!r}, published {expected_mean!r}",
        )
        return manifest["outputs"]

    def test_smoke_verifies_inputs_and_creates_two_immutable_runs(self):
        pins_path = REPO_ROOT / "data" / "input_hashes.json"
        config_path = REPO_ROOT / "configs" / "study.yaml"
        reference_path = REPO_ROOT / "results" / "exploration.json"
        pins = read_json(pins_path)
        expected = read_json(reference_path)["d6"]["intact"]
        release_files = {REPO_ROOT / name for name in pins}
        release_files.update((pins_path, config_path, reference_path))
        release_before = {path: sha256(path) for path in release_files}
        input_hashes = {name: release_before[REPO_ROOT / name] for name in pins}
        self.assertEqual(input_hashes, pins)
        config_hash = release_before[config_path]

        with TemporaryDirectory() as directory:
            output_root = Path(directory).resolve() / "runs"
            first, first_summary = self.run_smoke(output_root)
            first_outputs = self.check_run(
                first, first_summary, input_hashes, config_hash, expected
            )
            first_files = {path.name: path.read_bytes() for path in first.iterdir()}
            self.assertEqual(set(first_files), set(first_outputs) | {"run_manifest.json"})

            second, second_summary = self.run_smoke(output_root)
            self.assertNotEqual(first, second)
            self.assertEqual(set(output_root.iterdir()), {first, second})
            self.assertEqual(
                {path.name: path.read_bytes() for path in first.iterdir()}, first_files
            )
            second_outputs = self.check_run(
                second, second_summary, input_hashes, config_hash, expected
            )
            self.assertEqual(second_outputs, first_outputs)
            self.assertEqual({path.name for path in second.iterdir()}, set(first_files))

        self.assertEqual({path: sha256(path) for path in release_files}, release_before)

    def test_smoke_rejects_non_object_config_with_a_diagnostic(self):
        for name in ("array", "null"):
            with self.subTest(config=name), TemporaryDirectory() as directory:
                output_root = Path(directory) / "runs"
                process = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "src.reproduce",
                        "smoke",
                        "--config",
                        f"tests/fixtures/{name}.json",
                        "--output-dir",
                        str(output_root),
                    ],
                    cwd=REPO_ROOT,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=60,
                )
                self.assertEqual(process.returncode, 1, process.stderr or process.stdout)
                self.assertTrue(process.stderr.startswith("Analysis failed:"), process.stderr)
                self.assertIn("JSON object", process.stderr)
                self.assertNotIn("Traceback", process.stderr)
                self.assertFalse(output_root.exists())


if __name__ == "__main__":
    unittest.main()
