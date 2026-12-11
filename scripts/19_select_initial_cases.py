"""Experiment 2, step 1: select the nine translator-disagreement cases for close reading.

Three strata of posts whose English labels differ between translators: under both judges,
under GPT only, and under Gemini only. Each stratum is shuffled in saved corpus order with
its own ``random.Random(seed)``, filtered to posts whose longest English translation has at
most ``--max-length`` characters, and the first ``--per-stratum`` posts are kept.

Input:  analysis/three_translators/paired_posts.csv
Output: analysis/three_translators/review_cases.csv (frozen: an existing file must match)
"""

from __future__ import annotations

import logging
import random

from ragebait import cli, config
from ragebait.io_utils import csv_bytes, freeze, read_csv

LOGGER = logging.getLogger("select_initial_cases")
SYSTEMS = config.TRANSLATORS
STRATA = ("both", "gpt_only", "gemini_only")

# TODO: excluded by hand as the already-discussed bugs/minions post; no further reason was
# recorded. Kept so the selection matches the saved review_cases.csv.
EXCLUDED_IDS = ("1620759641834819584",)


def stratum(row: dict[str, str]) -> str | None:
    """Return which judges disagree across the three English versions, or None."""
    gpt_differs = len({row[f"gpt_{s}"] for s in SYSTEMS}) > 1
    gemini_differs = len({row[f"gemini_{s}"] for s in SYSTEMS}) > 1
    if gpt_differs and gemini_differs:
        return "both"
    if gpt_differs:
        return "gpt_only"
    if gemini_differs:
        return "gemini_only"
    return None


def select_cases(rows: list[dict[str, str]], seed: int, max_length: int, per_stratum: int) -> list[dict[str, str]]:
    """Sample ``per_stratum`` posts from each stratum.

    The shuffle is applied before the length filter.
    """
    groups: dict[str, list[dict[str, str]]] = {name: [] for name in STRATA}
    for row in rows:
        if row["tweet_id"] in EXCLUDED_IDS:
            continue
        key = stratum(row)
        if key:
            groups[key].append(row)

    # shuffle each stratum, then keep short posts
    selected = []
    for key, members in groups.items():
        random.Random(seed).shuffle(members)
        short = [r for r in members if max(len(r[f"{s}_translation"]) for s in SYSTEMS) <= max_length]
        selected += [{"review_stratum": key, **r} for r in short[:per_stratum]]
    return selected


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=config.SEED_TRANSLATOR_BOOTSTRAP)
    parser.add_argument(
        "--max-length", type=int, default=650, help="maximum characters of the longest English translation"
    )
    parser.add_argument("--per-stratum", type=int, default=3)
    args = parser.parse_args()
    cli.setup_logging()
    output_root = cli.resolve_output_root(
        args, {"seed": config.SEED_TRANSLATOR_BOOTSTRAP, "max_length": 650, "per_stratum": 3}
    )

    # select and freeze
    rows = read_csv(args.data_root / "analysis/three_translators/paired_posts.csv")
    selected = select_cases(rows, args.seed, args.max_length, args.per_stratum)
    destination = output_root / "analysis/three_translators"
    destination.mkdir(parents=True, exist_ok=True)
    freeze(destination / "review_cases.csv", csv_bytes(selected, list(selected[0])))
    LOGGER.info("Selected %d cases: %s", len(selected), [r["tweet_id"] for r in selected])


if __name__ == "__main__":
    main()
