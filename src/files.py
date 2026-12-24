"""Local inputs, numerical-series identifiers and release configuration."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from typing import Any, BinaryIO

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def root_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Expected a path relative to the release directory: {relative}")
    return path


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("rb") as source:
        return _csv_rows(path, source)


def _csv_rows(path: Path, source: BinaryIO) -> list[dict[str, str]]:
    raw = gzip.GzipFile(fileobj=source, mode="rb") if path.suffix == ".gz" else source
    with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    if not rows:
        raise ValueError("Cannot write a table with no observations.")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def encoded(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


class Release:
    def __init__(self, root: Path = ROOT, config: str = "configs/study.yaml"):
        self.root = root.resolve()
        self.config_path = root_path(self.root, config)
        self.config_bytes = self.config_path.read_bytes()
        self.spec = json.loads(self.config_bytes)
        if not isinstance(self.spec, dict):
            raise ValueError("Configuration must be a JSON object.")
        self.pins = read_json(self.root / "data/input_hashes.json")
        self.config_inputs: dict[str, dict[str, str]] = {}
        if self.spec["schema_version"] != 1:
            raise ValueError("Unsupported configuration schema. Use the included study.yaml.")

    def _read_input(self, key: str) -> tuple[Path, bytes]:
        """Hash the same bytes we parse, including any gzip wrapper."""
        path = self.locate(key)
        name = path.relative_to(self.root).as_posix()
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        pinned = name in self.pins
        if pinned and digest != self.pins[name]:
            raise ValueError(f"Input missing or changed: {name}. Restore it from this release.")
        record = {
            "path": name,
            "sha256": digest,
            "pin_status": "pinned" if pinned else "unpinned",
        }
        if key in self.config_inputs and self.config_inputs[key] != record:
            raise ValueError(f"Configured input changed during the run: {key}.")
        self.config_inputs[key] = record
        return path, data

    def locate(self, key: str) -> Path:
        """Record the file at lookup time. Use rows() or json() for snapshot parsing."""
        return root_path(self.root, self.spec["inputs"][key])

    def digest(self, key: str) -> str:
        self._read_input(key)
        return self.config_inputs[key]["sha256"]

    def rows(self, key: str) -> list[dict[str, str]]:
        path, data = self._read_input(key)
        return _csv_rows(path, io.BytesIO(data))

    def json(self, key: str) -> Any:
        _, data = self._read_input(key)
        return json.loads(data)

    def check_inputs(self) -> None:
        for name, expected in self.pins.items():
            source = root_path(self.root, name)
            # The config may have changed between parsing and this on-disk check.
            if (
                not source.is_file()
                or sha256(source) != expected
                or (
                    source == self.config_path
                    and hashlib.sha256(self.config_bytes).hexdigest() != expected
                )
            ):
                raise ValueError(f"Input missing or changed: {name}. Restore it from this release.")
