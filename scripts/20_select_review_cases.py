"""Experiment 2, step 2: freeze the 24-post case-review sample before reading the new cases.

Groups:
  prior_disagreement      the nine cases from 19_select_initial_cases.py
  shared_consistent_flip  posts that flip under every translator with unanimous GPT votes and
                          same-direction Gemini labels (flip_sets.json, all_three)
  unchanged_yes / _no     ``--per-label`` posts sampled from the posts whose 16 historical labels
                          (Japanese + 3 English, 3 GPT runs + 1 Gemini each) are all YES / all NO

Each control pool is sorted by ID and shuffled with ``random.Random(f"{seed}:{label}")``.

Output: analysis/extended_case_review/selected_cases.csv (frozen), selection_manifest.json
(written once), PROTOCOL.md.
"""

from __future__ import annotations

import logging
import random
from datetime import datetime, timezone

from ragebait import cli, config
from ragebait.io_utils import csv_bytes, freeze, load_json, read_csv, require, save_json, sha256_file

LOGGER = logging.getLogger("select_review_cases")
SYSTEMS = ("grok", "nmt", "tllm")
SOURCE_PATHS = {
    "paired_posts": "analysis/three_translators/paired_posts.csv",
    "paired_votes": "analysis/three_translators/robustness/paired_votes.csv",
    "flip_sets": "analysis/three_translators/robustness/flip_sets.json",
    "prior_cases": "analysis/three_translators/review_cases.csv",
}
STRICT_LEVEL = "gpt_unanimous_gemini_same"


def stable_label(votes: dict[str, dict[str, str]]) -> str | None:
    """Return YES/NO if all 16 saved labels of a post agree, else None.

    Args:
        votes: ``{translator: paired_votes row}``; the Japanese labels repeat in every row.
    """
    labels = []
    for system in SYSTEMS:
        row = votes[system]
        labels += [row[f"{lang}_gpt_run_{i}_label"] for lang in ("ja", "en") for i in (1, 2, 3)]
        labels += [row["ja_gemini_label"], row["en_gemini_label"]]
    return labels[0] if len(set(labels)) == 1 and labels[0] in ("YES", "NO") else None


def sample_controls(pools: dict[str, list[str]], seed: int, per_label: int) -> dict[str, list[str]]:
    """Shuffle each sorted pool with the string seed ``f"{seed}:{label}"`` and take the head."""
    selected = {}
    for label, pool in pools.items():
        shuffled = list(pool)
        random.Random(f"{seed}:{label}").shuffle(shuffled)
        selected[label] = shuffled[:per_label]
        if len(selected[label]) < per_label:
            LOGGER.warning("Pool %s has only %d of %d posts; taking all", label, len(pool), per_label)
    return selected


def case_rows(groups: list[tuple[str, list[str]]], posts: dict, votes: dict) -> list[dict[str, str]]:
    """One row per selected post: group, paired_posts columns and the run-level GPT votes."""
    rows = []
    for group, ids in groups:
        for tid in ids:
            row = {"group": group, **posts[tid]}
            for system in SYSTEMS:
                row[f"gpt_{system}_votes"] = "/".join(votes[tid][system][f"en_gpt_run_{i}_label"] for i in (1, 2, 3))
            row["gpt_ja_votes"] = "/".join(votes[tid]["grok"][f"ja_gpt_run_{i}_label"] for i in (1, 2, 3))
            rows.append(row)
    return rows


def protocol(seed: int, per_label: int) -> str:
    """Selection rules and coding categories (no results)."""
    return f"""# Case review: selection protocol

- prior_disagreement: the nine cases in three_translators/review_cases.csv.
- shared_consistent_flip: every post in robustness/flip_sets.json["{STRICT_LEVEL}"]["all_three"].
- unchanged_yes, unchanged_no: {per_label} posts each from the posts whose GPT runs (3) and Gemini label (1)
  agree for the Japanese text and all three English translations; the two groups above are excluded.
  Pools sorted by tweet ID, shuffled with Python `random.Random("{seed}:YES")` / `random.Random("{seed}:NO")`.
- No length, topic or wording filter. Selection frozen before review.

Coding categories (between-English contrasts, may overlap): charged_wording, idiom_metaphor,
omission_addition, changed_reference, grammatical_clarity. The author saw the model labels;
no independent bilingual verification.
"""


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=config.SEED_CASE_REVIEW)
    parser.add_argument("--per-label", type=int, default=5, help="controls sampled per stable label")
    args = parser.parse_args()
    cli.setup_logging()
    output_root = cli.resolve_output_root(args, {"seed": config.SEED_CASE_REVIEW, "per_label": 5})
    sources = {name: args.data_root / relative for name, relative in SOURCE_PATHS.items()}

    # inputs
    posts = {r["tweet_id"]: r for r in read_csv(sources["paired_posts"])}
    votes: dict[str, dict[str, dict[str, str]]] = {}
    for row in read_csv(sources["paired_votes"]):
        votes.setdefault(row["tweet_id"], {})[row["translator"]] = row
    prior_ids = [r["tweet_id"] for r in read_csv(sources["prior_cases"])]
    shared_ids = load_json(sources["flip_sets"])[STRICT_LEVEL]["all_three"]

    # pools of stable posts not already selected
    excluded = set(prior_ids + shared_ids)
    pools: dict[str, list[str]] = {"YES": [], "NO": []}
    for tid in sorted(posts):
        if tid in excluded:
            continue
        require(set(votes[tid]) == set(SYSTEMS), f"Missing translator votes: {tid}")
        label = stable_label(votes[tid])
        if label:
            pools[label].append(tid)

    # sample controls and build the case table
    selected = sample_controls(pools, args.seed, args.per_label)
    groups = [
        ("prior_disagreement", prior_ids),
        ("shared_consistent_flip", shared_ids),
        ("unchanged_yes", selected["YES"]),
        ("unchanged_no", selected["NO"]),
    ]
    rows = case_rows(groups, posts, votes)
    require(len({r["tweet_id"] for r in rows}) == len(rows), "Duplicate case")

    # freeze the selection; the manifest is written once
    destination = output_root / "analysis/extended_case_review"
    destination.mkdir(parents=True, exist_ok=True)
    freeze(destination / "selected_cases.csv", csv_bytes(rows, list(rows[0])))
    manifest_path = destination / "selection_manifest.json"
    if not manifest_path.exists():
        save_json(
            manifest_path,
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "seed": args.seed,
                "random_generator": 'Python random.Random, string seed f"{seed}:{label}", sorted IDs then shuffle',
                "sources": {k: {"path": SOURCE_PATHS[k], "sha256": sha256_file(p)} for k, p in sources.items()},
                "eligible_pool_counts": {k: len(v) for k, v in pools.items()},
                "eligible_pool_ids": pools,
                "selected_unchanged_ids": selected,
                "prior_ids": prior_ids,
                "shared_ids": shared_ids,
                "selected_cases_sha256": sha256_file(destination / "selected_cases.csv"),
            },
            trailing_newline=True,
        )
    (destination / "PROTOCOL.md").write_text(protocol(args.seed, args.per_label), encoding="utf-8")
    LOGGER.info("Pool sizes %s; controls %s", {k: len(v) for k, v in pools.items()}, selected)


if __name__ == "__main__":
    main()
