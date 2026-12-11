"""Inputs and shared evaluation for the GPU encoder runs (scripts 42, 43; compared in 41).

The inputs come from ``private_inputs.zip`` (44_build_colab_inputs.py): ``train.csv`` (id, text,
label) and ``test.csv`` (id, version, text, gpt, gemini, distilmbert, tohoku, rinna, line,
ensemble). The SHA-256 hashes of the paper's inputs are below; other inputs only log a warning.
The zip's own hash depends on file timestamps.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import random
import zipfile
from collections import Counter
from pathlib import Path

LOGGER = logging.getLogger(__name__)
TRAIN_SHA256 = "701758e0fd7fa104ca15057988d2d142d6b334983be5472642cdf9d7f417aa9c"
TEST_SHA256 = "d9650ebb982d4a9a5d9bf8722efdd76e4284c5b9177392bef984f5b26bd7e3bc"
SPLIT_SHA256 = "f3fff957f99c9c2df6b7d0ad8e47f74c32505bf2a909eea478e908b338073d41"
VERSIONS = ("ja", "grok", "nmt", "tllm")
REFERENCES = ("gpt", "gemini")
THRESHOLD_GRID = [i / 100 for i in range(20, 81, 5)]


def read_inputs(path: Path) -> tuple[list[dict], list[dict]]:
    """(train rows, test rows) from the inputs zip; checks the holdout design."""
    with zipfile.ZipFile(path) as archive:
        raw = {name: archive.read(name) for name in ("train.csv", "test.csv")}
    if (
        hashlib.sha256(raw["train.csv"]).hexdigest() != TRAIN_SHA256
        or hashlib.sha256(raw["test.csv"]).hexdigest() != TEST_SHA256
    ):
        LOGGER.warning("Inputs differ from the paper's private_inputs.zip; results will not match the paper.")
    train, test = [
        list(csv.DictReader(io.StringIO(raw[n].decode("utf8"), newline=""))) for n in ("train.csv", "test.csv")
    ]

    # no duplicates, no overlap, and one test row per version
    held = {r["id"] for r in test}
    if len(train) != len({r["id"] for r in train}) or not held.isdisjoint(r["id"] for r in train):
        raise ValueError("Duplicate training IDs or train/test overlap.")
    if {(r["id"], r["version"]) for r in test} != {(tid, v) for tid in held for v in VERSIONS} or len(test) != 4 * len(
        held
    ):
        raise ValueError("Each held-out post needs exactly one row per version.")
    return train, test


def development_split(train: list[dict], seed: int, parts: int = 5) -> tuple[list[dict], list[dict]]:
    """Per label: sort by ID, shuffle with ``random.Random(f"{seed}-{label}")``, first ceil(n/parts) validate.

    Returns:
        (fit rows: NO then YES, validation rows: NO then YES)
    """
    fit, validation = [], []
    for label in ("NO", "YES"):
        rows = sorted((r for r in train if r["label"] == label), key=lambda r: r["id"])
        random.Random(f"{seed}-{label}").shuffle(rows)
        n = math.ceil(len(rows) / parts)
        validation += rows[:n]
        fit += rows[n:]
    return fit, validation


def split_sha256(fit: list[dict], validation: list[dict]) -> str:
    """Hash of the sorted (id, split) list, as recorded by the paper's runs."""
    manifest = sorted((r["id"], name) for name, group in (("train", fit), ("validation", validation)) for r in group)
    return hashlib.sha256(json.dumps(manifest, separators=(",", ":")).encode()).hexdigest()


def split_rows(fit: list[dict], validation: list[dict]) -> list[dict]:
    return [dict(id=r["id"], split=name) for name, group in (("train", fit), ("validation", validation)) for r in group]


def threshold_macro_f1(labels: list[bool], scores: list[float], threshold: float) -> float:
    """Macro-F1 of YES = score >= threshold (validation threshold selection of script 42)."""
    counts = Counter((label, score >= threshold) for label, score in zip(labels, scores))
    errors = counts[True, False] + counts[False, True]
    return sum(counts[k, k] / max(2 * counts[k, k] + errors, 1) for k in (False, True))


def label_metrics(rows: list[dict], predicted: str, reference: str) -> tuple[float, float]:
    """(macro-F1, agreement) of column ``predicted`` against column ``reference`` (YES/NO strings)."""
    m = Counter((r[predicted], r[reference]) for r in rows)
    errors = m["YES", "NO"] + m["NO", "YES"]
    f1 = [2 * m[k, k] / (2 * m[k, k] + errors) if 2 * m[k, k] + errors else 0.0 for k in ("YES", "NO")]
    return sum(f1) / 2, (m["YES", "YES"] + m["NO", "NO"]) / len(rows)


def flip_counts(by_post: dict[str, dict[str, dict]], method: str, version: str, reference: str) -> Counter:
    """Japanese-to-``version`` label changes of ``method`` and their overlap with ``reference``'s."""
    c: Counter = Counter()
    for versions in by_post.values():
        ja, en = versions["ja"], versions[version]
        change = ja[method] != en[method]
        reference_change = ja[reference] != en[reference]
        c["model_flips"] += change
        c["reference_flips"] += reference_change
        c["shared_flips"] += change and reference_change
        c["same_direction"] += change and reference_change and ja[method] == ja[reference]
        c["yes_to_no"] += change and ja[method] == "YES"
        c["no_to_yes"] += change and ja[method] == "NO"
    return c


def write_rows(path: Path, rows: list[dict]) -> None:
    """UTF-8 CSV without BOM (format of the Colab result files)."""
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
