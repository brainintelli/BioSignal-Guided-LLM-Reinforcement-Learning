import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "data/upstream/22021_逐局配对实测.csv"

with SOURCE.open(encoding="utf-8-sig") as stream:
    HEADER = stream.readline().rstrip("\n")
    FIRST_ROW = stream.readline().rstrip("\n")


def run_pack_pairs(source: Path, output: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/pack_pairs.py"), str(source), str(output)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )


class PackPairsTests(unittest.TestCase):
    def test_duplicate_header_is_rejected_in_either_position(self):
        lines = SOURCE.read_text(encoding="utf-8-sig").splitlines()
        for prepend in (True, False):
            with self.subTest(prepend=prepend), TemporaryDirectory() as tmp:
                source = Path(tmp) / "duplicate.csv"
                output = Path(tmp) / "out.csv"
                with source.open("w", encoding="utf-8", newline="") as stream:
                    for i, line in enumerate(lines):
                        extra = "屏蔽组新增格" if i == 0 else "999"
                        stream.write(f"{extra},{line}\n" if prepend else f"{line},{extra}\n")
                process = run_pack_pairs(source, output)
                self.assertEqual(process.returncode, 1)
                self.assertEqual(process.stdout, "")
                self.assertEqual(
                    process.stderr, "Pair packing failed: Duplicate CSV header '屏蔽组新增格'.\n"
                )
                self.assertFalse(output.exists())

    def test_short_seed_row_reports_map_seed(self):
        # Drop everything after the first value, keeping only the first column.
        short_row = FIRST_ROW.split(",", 1)[0]
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "short.csv"
            source.write_text("\n".join((HEADER, short_row)) + "\n", encoding="utf-8")
            process = run_pack_pairs(source, Path(tmp) / "out.csv")
            self.assertFalse((Path(tmp) / "out.csv").exists())
        self.assertEqual(process.returncode, 1)
        self.assertEqual(process.stdout, "")
        self.assertEqual(process.stderr, "Pair packing failed: Data row 2 is missing column '地图种子'.\n")
        self.assertNotIn("Traceback", process.stderr)

    def test_short_outcome_row_reports_last_field(self):
        # Drop the final comma and value, leaving the first 14 of 15 columns.
        cells = FIRST_ROW.split(",")
        short_row = ",".join(cells[:-1])
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "short.csv"
            source.write_text("\n".join((HEADER, short_row)) + "\n", encoding="utf-8")
            process = run_pack_pairs(source, Path(tmp) / "out.csv")
            self.assertFalse((Path(tmp) / "out.csv").exists())
        self.assertEqual(process.returncode, 1)
        self.assertEqual(process.stdout, "")
        expected = "Pair packing failed: Data row 2 is missing column '零输出组第6刻新增格'.\n"
        self.assertEqual(process.stderr, expected)
        self.assertNotIn("Traceback", process.stderr)

    def test_blank_outcome_cell_reports_row_and_column(self):
        cells = FIRST_ROW.split(",")
        cells[-1] = ""
        blank_row = ",".join(cells)
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "blank.csv"
            source.write_text("\n".join((HEADER, blank_row)) + "\n", encoding="utf-8")
            process = run_pack_pairs(source, Path(tmp) / "out.csv")
            self.assertFalse((Path(tmp) / "out.csv").exists())
        self.assertEqual(process.returncode, 1)
        self.assertEqual(process.stdout, "")
        expected = "Pair packing failed: Data row 2 has non-integer value in column '零输出组第6刻新增格'.\n"
        self.assertEqual(process.stderr, expected)
        self.assertNotIn("Traceback", process.stderr)


if __name__ == "__main__":
    unittest.main()
