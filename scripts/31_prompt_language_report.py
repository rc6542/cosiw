"""Experiment 3: recount the four conditions from individual votes and tabulate (paper's prompt-language table).

For each provider, every (text language, instruction language) majority in
<provider>_paired_results.csv is recomputed from the reused and newly collected votes. A post
"flips" under an instruction language if its Japanese and English texts get different majorities.

Paired difference: d_i = flip_en_i - flip_ja_i in {-1, 0, 1}; 95% interval
mean(d) +/- 1.96 * sqrt((n_discordant / N - mean(d)^2) / (N - 1)) (normal approximation).

Output: analysis/instruction_language_full/breakdown.csv, REPORT.md.
"""

from __future__ import annotations

import csv
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path

from ragebait import cli, config, tables
from ragebait.io_utils import load_json, markdown_table, read_csv, require, write_markdown
from ragebait.stats import exact_mcnemar_p_comb
from ragebait.voting import count_instruction_flips

LOGGER = logging.getLogger("prompt_language_report")
FOLDER = "analysis/instruction_language_full"
PROVIDERS = ("gpt", "gemini")
CONDITIONS = (("ja", "ja"), ("ja", "en"), ("en", "ja"), ("en", "en"))  # (text language, instruction)
Z = 1.96  # the saved report used 1.96, not stats.Z_95
BATCHES = [
    ("gpt", "en", 1),
    ("gpt", "en", 2),
    ("gpt", "en", 3),
    ("gemini", "ja", 2),
    ("gemini", "ja", 3),
    ("gemini", "en", 1),
    ("gemini", "en", 2),
    ("gemini", "en", 3),
]


def verified_posts(folder: Path, provider: str) -> list[dict]:
    """Paired results of one provider, after checking every majority against the raw votes."""
    votes: dict[tuple, dict[int, str]] = defaultdict(dict)

    def add(post: dict, instruction: str, repeat: int, label: str) -> None:
        key = (post["tweet_id"], post["system"], post["text_language"], instruction)
        require(repeat in (1, 2, 3) and repeat not in votes[key] and label in config.LABELS, f"Bad vote: {key}")
        votes[key][repeat] = label

    # reused votes plus this provider's batches
    for row in read_csv(folder / "reused_votes.csv"):
        if row["provider"] == provider:
            add(row, row["instruction"], int(row["repeat"]), row["label"])
    for batch_provider, instruction, repeat in BATCHES:
        if batch_provider != provider:
            continue
        for row in read_csv(folder / f"{provider}_{instruction}_{repeat}" / "annotated_posts.csv"):
            if row["annotation_status"] == "ok":
                add(row, instruction, repeat, row["annotation_label"])

    # each majority must match the raw votes; posts missing a vote are not in the paired results
    posts = read_csv(folder / f"{provider}_paired_results.csv")
    require(len(posts) == len({p["tweet_id"] for p in posts}), "Duplicate posts")
    pairs = {key[:2] for key in votes}
    complete = {pair for pair in pairs if all(len(votes.get(pair + c, {})) == 3 for c in CONDITIONS)}
    require({(p["tweet_id"], p["system"]) for p in posts} == complete, "Paired results differ from the complete posts")
    for post in posts:
        for lang in ("ja", "en"):
            for instruction in ("ja", "en"):
                group = votes[post["tweet_id"], post["system"], lang, instruction]
                require(set(group) == {1, 2, 3}, "Missing run")
                require(
                    Counter(group.values()).most_common(1)[0][0] == post[f"{lang}_{instruction}"],
                    "Majority differs from paired results",
                )
    return posts


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    args = parser.parse_args()
    cli.setup_logging()
    output_root = cli.resolve_output_root(args, {})

    # every batch must be collected (posts still missing a vote are left out and counted)
    folder = args.data_root / FOLDER
    status = load_json(folder / "status.json")
    require(set(status["complete_comparisons"]) == set(PROVIDERS), "Collect every batch first")
    assignment = {r["tweet_id"]: r for r in read_csv(folder / "assignment.csv")}

    table, summary_rows, notes = [], [], []
    for provider in PROVIDERS:
        posts = verified_posts(folder, provider)
        if len(posts) < len(assignment):
            notes.append(f"{provider}: {len(assignment) - len(posts)} posts left out for a missing vote.")
            LOGGER.warning(notes[-1])
        require(all(p["system"] == assignment[p["tweet_id"]]["system"] for p in posts), "Assignment differs")
        scopes = tables.prompt_language_scopes(posts, assignment)
        for scope, group in scopes:
            counts = count_instruction_flips(group)
            table.append(dict(provider=provider, scope=scope, **counts))
            if scope != "all":
                continue

            # recount must match status.json
            discordant = counts["removed"] + counts["introduced"]
            p_value = exact_mcnemar_p_comb(counts["removed"], counts["introduced"])
            saved = status["complete_comparisons"][provider]
            require(
                [counts["ja"], counts["en"], counts["removed"], counts["introduced"], p_value]
                == [
                    saved["japanese_prompt_flips"],
                    saved["english_prompt_flips"],
                    saved["removed"],
                    saved["introduced"],
                    saved["paired_exact_p"],
                ],
                f"status.json differs from recount: {provider}",
            )

            # difference and normal-approximation ci
            total = counts["posts"]
            difference = (counts["introduced"] - counts["removed"]) / total
            margin = Z * math.sqrt((discordant / total - difference**2) / (total - 1))
            summary_rows.append(
                [
                    provider,
                    total,
                    f"{counts['ja']} ({counts['ja'] / total:.2%})",
                    f"{counts['en']} ({counts['en'] / total:.2%})",
                    f"{100 * difference:+.2f} [{100 * (difference - margin):+.2f}, {100 * (difference + margin):+.2f}]",
                    counts["removed"],
                    counts["introduced"],
                    counts["both"],
                    counts["neither"],
                    f"{p_value:.4g}",
                    counts["ja_text_changed"],
                    counts["en_text_changed"],
                ]
            )

    # breakdown table and report
    destination = output_root / FOLDER
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "breakdown.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    write_markdown(
        destination / "REPORT.md",
        [
            "# Prompt language: Japanese vs English instructions",
            "",
            markdown_table(
                [
                    "Judge",
                    "Posts",
                    "Flips, JA instr.",
                    "Flips, EN instr.",
                    "Diff. pp [95% CI]",
                    "Only JA",
                    "Only EN",
                    "Both",
                    "Neither",
                    "Exact McNemar p",
                    "JA text label changed",
                    "EN text label changed",
                ],
                summary_rows,
            ),
            *(["", *notes] if notes else []),
        ],
    )
    LOGGER.info("Wrote %s", destination / "REPORT.md")


if __name__ == "__main__":
    main()
