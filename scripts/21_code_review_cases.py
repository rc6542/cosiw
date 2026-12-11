"""Experiment 2, step 3: code the 24 reviewed cases into contrast categories and count them.

Reads the author's case-review notes (``--notes``, default the private
analysis/extended_case_review/review_notes.json). The notes are a JSON object with one entry per
selected case::

    {"<tweet_id>": {"title": str, "retained": str, "interpretation": str, "limit": str,
                    "evidence": [[category, version_a, excerpt_a, version_b, excerpt_b], ...]}}

category is one of CATEGORIES; versions are grok, nmt or tllm. Every quoted excerpt must occur
verbatim in its English translation; an empty excerpt claims the other excerpt is absent.
There was no independent bilingual verification.

Output: analysis/extended_case_review/coded_cases.csv, audit.json, REPORT.md (counts only).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

from ragebait import cli
from ragebait.io_utils import (
    load_json,
    markdown_table,
    read_csv,
    require,
    resolve_recorded_path,
    save_json,
    sha256_file,
    write_csv,
    write_markdown,
)

LOGGER = logging.getLogger("code_review_cases")
FOLDER = "analysis/extended_case_review"
CATEGORIES = ("charged_wording", "idiom_metaphor", "omission_addition", "changed_reference", "grammatical_clarity")
GROUPS = ("prior_disagreement", "shared_consistent_flip", "unchanged_yes", "unchanged_no")


def code_case(case: dict[str, str], note: dict) -> tuple[set[str], int]:
    """Check every evidence tuple against the translations.

    Returns:
        (categories present, number of verified verbatim excerpts)
    """
    categories, quotes = set(), 0
    for category, version_a, quote_a, version_b, quote_b in note["evidence"]:
        require(category in CATEGORIES and version_a != version_b, f"Bad evidence: {case['tweet_id']}")
        text_a, text_b = case[f"{version_a}_translation"], case[f"{version_b}_translation"]
        require(bool(quote_a or quote_b), f"Empty evidence: {case['tweet_id']}")

        # a quote must appear in its own text; a claimed absence must not appear in the other
        if quote_a:
            require(quote_a in text_a, f"Excerpt not found: {case['tweet_id']} {version_a}")
            quotes += 1
        else:
            require(quote_b not in text_a, f"Claimed absence is present: {case['tweet_id']} {version_a}")
        if quote_b:
            require(quote_b in text_b, f"Excerpt not found: {case['tweet_id']} {version_b}")
            quotes += 1
        else:
            require(quote_a not in text_b, f"Claimed absence is present: {case['tweet_id']} {version_b}")
        categories.add(category)
    return categories, quotes


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("--notes", type=Path, default=None, help=f"review notes (default: {FOLDER}/review_notes.json)")
    args = parser.parse_args()
    cli.setup_logging()
    output_root = cli.resolve_output_root(args, {"notes": None})

    # the selection and its sources must be unchanged
    folder = args.data_root / FOLDER
    manifest = load_json(folder / "selection_manifest.json")
    require(sha256_file(folder / "selected_cases.csv") == manifest["selected_cases_sha256"], "Selection changed")
    for name, source in manifest["sources"].items():
        require(
            sha256_file(resolve_recorded_path(source["path"], args.data_root)) == source["sha256"],
            f"Selection source changed: {name}",
        )

    # review notes cover exactly the selected cases
    cases = read_csv(folder / "selected_cases.csv")
    notes_path = args.notes or folder / "review_notes.json"
    notes = load_json(notes_path)
    require(set(notes) == {r["tweet_id"] for r in cases}, "Notes do not cover the selected cases")

    # code each case
    coded, quote_count = [], 0
    for case in cases:
        note = notes[case["tweet_id"]]
        categories, quotes = code_case(case, note)
        quote_count += quotes
        coded.append(
            {
                "tweet_id": case["tweet_id"],
                "group": case["group"],
                "title": note["title"],
                **{c: int(c in categories) for c in CATEGORIES},
                "retained_content": note["retained"],
                "interpretation": note["interpretation"],
                "limit": note["limit"],
            }
        )

    # counts per group
    counts = {
        g: {
            "posts": sum(r["group"] == g for r in coded),
            **{c: sum(r[c] for r in coded if r["group"] == g) for c in CATEGORIES},
        }
        for g in GROUPS
    }

    # coded table, audit record and report
    destination = output_root / FOLDER
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "coded_cases.csv", coded)
    save_json(
        destination / "audit.json",
        {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "reviewed_posts": len(cases),
            "new_posts": len(cases) - counts["prior_disagreement"]["posts"],
            "prior_posts": counts["prior_disagreement"]["posts"],
            "verified_verbatim_English_excerpts": quote_count,
            "source_hashes_match": True,
            "selection_hash_matches": True,
            "counts": counts,
            "notes_sha256": sha256_file(notes_path),
            "reviewer": "author, label-aware, no independent bilingual verification",
        },
        ensure_ascii=True,
        trailing_newline=True,
    )

    header = ["Category"] + [f"{g} (n={counts[g]['posts']})" for g in GROUPS]
    write_markdown(
        destination / "REPORT.md",
        [
            "# Case review: posts with a coded between-English contrast",
            "",
            markdown_table(header, [[c] + [counts[g][c] for g in GROUPS] for c in CATEGORIES]),
            "",
            f"Verified verbatim excerpts: {quote_count}.",
        ],
    )
    LOGGER.info("Coded %d cases, %d verified excerpts", len(cases), quote_count)


if __name__ == "__main__":
    main()
