"""Command-line conventions shared by the scripts in ``scripts/``.

* ``--data-root`` points at the study data (default: ``config.DATA_ROOT``).
* ``--output-root`` receives outputs under the same relative paths (default: the data root).
* If a result-affecting flag differs from its paper default, ``--output-root`` must point
  somewhere else, so a custom run cannot overwrite (or fail against) the frozen results.
* Every run writes its arguments to ``run_config.json`` next to its outputs.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ragebait import config


def base_parser(description: str | None) -> argparse.ArgumentParser:
    """Parser with ``--data-root`` and ``--output-root``."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=config.DATA_ROOT, help="folder holding the study data")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="write outputs here (same relative paths); default: the data root",
    )
    return parser


def setup_logging() -> None:
    """INFO-level logging to stderr in a plain format."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("fontTools", "matplotlib", "PIL", "urllib3", "httpx", "google"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def resolve_output_root(args: argparse.Namespace, defaults: Mapping[str, Any]) -> Path:
    """Return the output root, refusing to write non-default results over the frozen ones.

    Args:
        args: parsed arguments.
        defaults: ``{argument_name: paper_default}`` for every result-affecting flag.

    Raises:
        SystemExit: if a flag differs from its default and no separate output root is given.
    """
    changed = {name: getattr(args, name) for name, value in defaults.items() if getattr(args, name) != value}
    output_root = args.output_root or args.data_root
    if changed and output_root.resolve() == args.data_root.resolve():
        raise SystemExit(f"Non-default settings {sorted(changed)} require --output-root outside the data root.")
    return output_root


def write_run_config(folder: Path, args: argparse.Namespace) -> None:
    """Record all arguments of this run in ``folder/run_config.json``."""
    folder.mkdir(parents=True, exist_ok=True)
    values = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (folder / "run_config.json").write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
