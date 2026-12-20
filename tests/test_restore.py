import hashlib
import io
import json
import sys
import unittest
from importlib import util
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

RESTORE_PATH = Path(__file__).resolve().parents[1] / "docs" / "archives" / "restore.py"
DATA = b"abc"


def load_restore():
    spec = util.spec_from_file_location("archive_restore", RESTORE_PATH)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RestoreDownloadTests(unittest.TestCase):
    def setUp(self):
        self.restore = load_restore()
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "restored-archives"
        self.parts = self.root / "downloaded-parts"
        digest = hashlib.sha256(DATA).hexdigest()
        self.manifest_path = self.root / "manifest.json"
        self.manifest_path.write_text(
            json.dumps(
                {
                    "repository": self.restore.REPOSITORY,
                    "tag": self.restore.TAG,
                    "archives": [
                        {
                            "key": "one",
                            "archive_name": "one.zip",
                            "bytes": len(DATA),
                            "sha256": digest,
                            "parts": [
                                {"name": "one.zip.part001", "bytes": len(DATA), "sha256": digest}
                            ],
                        }
                    ],
                }
            )
        )

    def run_main(self, *extra):
        argv = [
            "restore.py",
            "one",
            "--manifest",
            str(self.manifest_path),
            "--parts",
            str(self.parts),
            "--output",
            str(self.output),
            *extra,
        ]
        with mock.patch.object(sys, "argv", argv):
            self.restore.main()

    def test_verified_destination_needs_no_volumes_or_request(self):
        self.output.mkdir()
        (self.output / "one.zip").write_bytes(DATA)
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            self.run_main("--download")
            self.run_main()
        self.assertFalse(self.parts.exists())
        self.assertEqual((self.output / "one.zip").read_bytes(), DATA)

    def test_same_size_mismatch_fails_before_network(self):
        self.output.mkdir()
        (self.output / "one.zip").write_bytes(b"xyz")
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            with self.assertRaises(ValueError) as raised:
                self.run_main("--download")
        self.assertIn("Existing file differs from the manifest", str(raised.exception))
        self.assertEqual((self.output / "one.zip").read_bytes(), b"xyz")

    def test_absent_destination_downloads_and_restores(self):
        request = mock.Mock(return_value=io.BytesIO(DATA))
        with mock.patch("urllib.request.urlopen", request):
            self.run_main("--download")
        request.assert_called_once()
        self.assertEqual((self.output / "one.zip").read_bytes(), DATA)

    def test_directory_at_destination_fails_with_manifest_error(self):
        dest_dir = self.output / "one.zip"
        dest_dir.mkdir(parents=True)
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest["archives"][0]["bytes"] = dest_dir.stat().st_size
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            with self.assertRaises(ValueError) as raised:
                self.run_main("--download")
        self.assertIn("Existing file differs from the manifest", str(raised.exception))
        self.assertTrue(dest_dir.is_dir())

    def test_multipart_download_and_restore(self):
        parts = [b"ab", b"c"]
        combined = b"".join(parts)
        manifest = {
            "repository": self.restore.REPOSITORY,
            "tag": self.restore.TAG,
            "archives": [
                {
                    "key": "one",
                    "archive_name": "one.zip",
                    "bytes": len(combined),
                    "sha256": hashlib.sha256(combined).hexdigest(),
                    "parts": [
                        {
                            "name": f"one.zip.part00{idx}",
                            "bytes": len(chunk),
                            "sha256": hashlib.sha256(chunk).hexdigest(),
                        }
                        for idx, chunk in enumerate(parts, 1)
                    ],
                }
            ],
        }
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        request = mock.Mock(side_effect=[io.BytesIO(chunk) for chunk in parts])
        with mock.patch("urllib.request.urlopen", request):
            self.run_main("--download")
        self.assertEqual(request.call_count, 2)
        self.assertEqual((self.output / "one.zip").read_bytes(), combined)


if __name__ == "__main__":
    unittest.main()
