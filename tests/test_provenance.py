import gzip
import hashlib
import unittest
from argparse import Namespace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.files import ROOT, Release, csv_rows, encoded, read_json, sha256
from src.reproduce import run


class ConfigInputTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve() / "release"
        (self.root / "data").mkdir(parents=True)
        self.source = self.root / "data/table.csv"
        self.source.write_bytes(b"count\n1\n")
        self.pins = {"data/table.csv": sha256(self.source)}
        (self.root / "data/input_hashes.json").write_bytes(encoded(self.pins))
        self.config = self.root / "local.yaml"

    def release(self, **inputs):
        self.config.write_bytes(encoded({"schema_version": 1, "inputs": inputs}))
        release = Release(self.root, self.config.name)
        release.check_inputs()
        return release

    def test_custom_smoke_manifest_tracks_only_the_consumed_csv(self):
        (self.root / "results").mkdir()
        reference = "results/exploration.json"
        (self.root / reference).write_bytes((ROOT / reference).read_bytes())
        spec = read_json(ROOT / "configs/study.yaml")
        table = (ROOT / spec["inputs"]["exploration"]).read_bytes()
        spec["inputs"]["exploration"] = "data/../trial.csv"
        self.config.write_bytes(encoded(spec))
        args = Namespace(command="smoke", config=self.config.name, output_dir=self.root / "runs")
        manifests = []
        with (
            patch("src.reproduce.Release", partial(Release, root=self.root)),
            patch("src.reproduce.commit", return_value=None),
        ):
            # The same observations have different source bytes in the two runs.
            for raw in (table, table + b"\n"):
                (self.root / "trial.csv").write_bytes(raw)
                output, _ = run(args)
                manifest = read_json(output / "run_manifest.json")
                manifests.append(manifest)
                self.assertEqual(manifest["config_sha256"], sha256(self.config))
                self.assertEqual(manifest["input_sha256"], self.pins)
                self.assertEqual(
                    manifest["config_inputs"],
                    {
                        "exploration": {
                            "path": "trial.csv",
                            "sha256": hashlib.sha256(raw).hexdigest(),
                            "pin_status": "unpinned",
                        }
                    },
                )
        self.assertNotEqual(manifests[0]["config_inputs"], manifests[1]["config_inputs"])
        self.assertEqual(manifests[0]["outputs"], manifests[1]["outputs"])

    def test_pinned_table_is_checked_again_at_read_time(self):
        release = self.release(table="data/../data/table.csv", unused="missing.csv")
        self.assertEqual(release.config_inputs, {})
        self.assertEqual(release.locate("table"), self.source)
        self.assertEqual(release.rows("table"), [{"count": "1"}])
        entry = {"path": "data/table.csv", "sha256": sha256(self.source), "pin_status": "pinned"}
        self.assertEqual(release.config_inputs, {"table": entry})
        self.source.write_bytes(b"count\n2\n")
        with self.assertRaisesRegex(ValueError, "Input missing or changed"):
            release.rows("table")

    def test_csv_parser_uses_the_bytes_that_were_hashed(self):
        release = self.release(table="data/table.csv")
        read_bytes = Path.read_bytes

        def read_then_replace(path):
            self.assertEqual(path, self.source)
            data = read_bytes(path)
            self.source.write_bytes(b"count\n2\n")
            return data

        with patch.object(Path, "read_bytes", read_then_replace):
            self.assertEqual(release.rows("table"), [{"count": "1"}])
        self.assertEqual(release.config_inputs["table"]["sha256"], self.pins["data/table.csv"])
        self.assertEqual(csv_rows(self.source), [{"count": "2"}])

    def test_unpinned_input_cannot_change_mid_run(self):
        local = self.root / "local.csv"
        local.write_bytes(self.source.read_bytes())
        release = self.release(table=local.name)
        self.assertEqual(release.digest("table"), sha256(local))
        self.assertEqual(release.config_inputs["table"]["pin_status"], "unpinned")
        local.write_bytes(b"count\n2\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            release.rows("table")
        self.assertEqual(release.config_inputs["table"]["sha256"], sha256(self.source))

    def test_gzip_digest_covers_raw_bytes_and_preserves_csv_decoding(self):
        local = self.root / "local.csv.gz"
        local.write_bytes(gzip.compress(b'\xef\xbb\xbfnote\r\n"line 1\r\nline 2"\r\n'))
        release = self.release(table=local.name)
        self.assertEqual(release.rows("table"), [{"note": "line 1\r\nline 2"}])
        self.assertEqual(release.rows("table"), csv_rows(local))
        self.assertEqual(release.config_inputs["table"]["sha256"], sha256(local))

    def test_json_records_original_bytes(self):
        local = self.root / "record.json"
        local.write_bytes(b'{ "value": 2 }\r\n')
        release = self.release(record=local.name)
        self.assertEqual(release.json("record"), {"value": 2})
        self.assertEqual(release.config_inputs["record"]["sha256"], sha256(local))

    def test_config_input_paths_cannot_escape_or_be_absolute(self):
        for path in ("../outside.csv", str(self.source)):
            with self.subTest(path=path):
                release = self.release(table=path)
                with self.assertRaisesRegex(ValueError, "relative to the release directory"):
                    release.rows("table")
                self.assertEqual(release.config_inputs, {})
