"""File input/output helpers shared by all pipeline stages.

All CSV files in this project are UTF-8 with a byte-order mark and use the csv module's
default ``\\r\\n`` line terminator. Keep these conventions so rebuilt files stay byte-identical.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path, PureWindowsPath
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of row dictionaries (all values are strings)."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(
    path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str] | None = None, atomic: bool = False
) -> None:
    """Write rows to ``path`` as UTF-8-BOM CSV.

    Args:
        path: Destination file.
        rows: Row mappings. Missing keys are an error (csv.DictWriter default).
        fields: Column order. Defaults to the keys of the first row.
        atomic: Write to ``path.with_suffix('.tmp')`` first, then rename.
    """
    if fields is None:
        fields = list(rows[0]) if rows else []
    target = path.with_suffix(".tmp") if atomic else path
    with target.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if atomic:
        target.replace(path)


def csv_bytes(
    rows: Sequence[Mapping[str, Any]], fields: Sequence[str], bom: bool = True, lineterminator: str = "\r\n"
) -> bytes:
    """Serialize rows as CSV bytes (by default exactly as ``write_csv`` would).

    The prompt-language study (Experiment 3) wrote its files without a BOM and with ``\n``.
    """
    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator=lineterminator)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig" if bom else "utf-8")


def json_text(value: Any, ensure_ascii: bool = False, trailing_newline: bool = False, allow_nan: bool = True) -> str:
    """Serialize ``value`` with indent 2, the format used by every summary file."""
    text = json.dumps(value, ensure_ascii=ensure_ascii, indent=2, allow_nan=allow_nan)
    return text + "\n" if trailing_newline else text


def save_json(
    path: Path,
    value: Any,
    ensure_ascii: bool = False,
    trailing_newline: bool = False,
    allow_nan: bool = True,
    atomic: bool = False,
) -> None:
    """Write ``value`` as indented JSON (UTF-8).

    Saved files differ in ``ensure_ascii`` and in whether a trailing newline is written;
    callers pass both so rewritten files stay byte-identical.
    """
    text = json_text(value, ensure_ascii, trailing_newline, allow_nan)
    target = path.with_suffix(".tmp") if atomic else path
    target.write_text(text, encoding="utf-8")
    if atomic:
        target.replace(path)


def load_json(path: Path) -> Any:
    """Read a JSON file (tolerates a UTF-8 byte-order mark)."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[Any]:
    """Read one JSON value per line."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_bytes(data: bytes) -> str:
    """Hex SHA-256 of a byte string."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file's contents."""
    return sha256_bytes(path.read_bytes())


def freeze(path: Path, data: bytes) -> None:
    """Write ``data`` once; on later runs require the existing file to be byte-identical.

    Raises:
        ValueError: if ``path`` exists with different contents.
    """
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen file differs from rebuilt content: {path}")
    else:
        path.write_bytes(data)


def resolve_recorded_path(path: str, data_root: Path) -> Path:
    """Resolve a source path recorded in a manifest.

    New manifests store POSIX paths relative to the data root.
    Manifests saved during the study store absolute Windows paths into the study's data folder,
    which was named "ragebait"; these are mapped to the data root by the part after that folder.
    """
    recorded = PureWindowsPath(path)
    if not recorded.is_absolute():
        return data_root / path
    parts = recorded.parts
    index = len(parts) - 1 - parts[::-1].index("ragebait")
    return data_root.joinpath(*parts[index + 1 :])


def require(condition: bool, message: str) -> None:
    """Raise ``ValueError(message)`` unless ``condition`` holds."""
    if not condition:
        raise ValueError(message)


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Render a GitHub-flavoured markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    return "\n".join(lines)


def write_markdown(path: Path, lines: Sequence[str]) -> None:
    """Write markdown lines joined by newlines, with a final newline."""
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
