"""Experiment 1, step 3: which posts flip under which translators (data for the paper's flip-overlap figure).

Uses saved judgments only. Rebuilds every GPT majority from the individual run labels, then
counts flips under five nested or overlapping evidence criteria and the exact translator
membership of every flipped post.

Output: analysis/three_translators/robustness/ (CSV tables, flip_sets.json, summary.json,
audit.json, two figures and a barebones REPORT.md).
"""

from __future__ import annotations

import itertools
import logging
from datetime import datetime, timezone
from pathlib import Path

from ragebait import cli, config
from ragebait.io_utils import (
    load_json,
    markdown_table,
    read_csv,
    require,
    save_json,
    sha256_file,
    write_csv,
    write_markdown,
)
from ragebait.voting import check_known_cases, classify_pair, vote_summary

LOGGER = logging.getLogger("translator_overlap")
SYSTEMS = config.TRANSLATORS
TITLES = {"grok": "Grok", "nmt": "Google NMT", "tllm": "Google TLLM"}
LEVELS = {
    "gpt_majority": "GPT majority flip",
    "gpt_unanimous": "Unanimous GPT flip",
    "gpt_unanimous_gemini_same": "Unanimous GPT + same-direction Gemini flip",
    "gpt_gemini_same": "GPT majority + same-direction Gemini flip",
    "gemini": "Gemini flip",
}
MAIN_LEVELS = tuple(LEVELS)[:3]  # nested: majority >= unanimous >= unanimous + Gemini
SOURCE_PATHS = {
    "baseline": "annotation_all_aggregate/aggregated_posts.csv",
    "nmt": "translation_google_nmt/comparison/paired_results.csv",
    "tllm": "translation_google_tllm/comparison/paired_results.csv",
    "prior_grok_summary": "annotation_all_aggregate/summary.json",
    "prior_three_translator_summary": "analysis/three_translators/summary.json",
}


def checked_votes(row: dict, prefix: str, majority_key: str, agreement_key: str) -> list[str]:
    """Return the three run labels and check them against the stored majority and agreement."""
    votes = [row[f"{prefix}{i}_label"] for i in (1, 2, 3)]
    require(
        all(row[f"{prefix}{i}_status"] == "ok" for i in (1, 2, 3)), f"Invalid run status: {row['tweet_id']} {prefix}"
    )
    result = vote_summary(votes)
    require(result["majority"] == row[majority_key], f"Stored majority mismatch: {row['tweet_id']}")
    require(result["agreement"] == row[agreement_key], f"Stored agreement mismatch: {row['tweet_id']}")
    return votes


def has_all_labels(original: dict, google: dict[str, dict]) -> bool:
    """All 16 labels of a post are valid: GPT runs 1-3 and Gemini on the Japanese and three English texts."""
    statuses = [original[f"{p}_run_{i}_status"] for p in ("ja", "grok") for i in (1, 2, 3)]
    statuses += [original["ja_gemini_status"], original["grok_gemini_status"]]
    for row in google.values():
        statuses += [row[f"google_gpt_run_{i}_status"] for i in (1, 2, 3)] + [row["google_gemini_status"]]
    return all(s == "ok" for s in statuses)


def make_panel(sources: dict[str, Path]) -> tuple[list[dict], list[dict], dict, int]:
    """One row per (post, translator) with all votes and flip flags.

    Returns:
        (panel, text_rows, source_orders_match, excluded): panel has 3 rows per post; text_rows has
        one row per post with its four texts; excluded counts posts left out for a missing label.
    """
    # baseline: japanese and grok votes, one row per post
    baseline = read_csv(sources["baseline"])
    ids = [r["tweet_id"] for r in baseline]
    require(len(ids) == len(set(ids)), "Baseline cohort has duplicate posts")

    # both google runs must cover the same posts
    google, orders_match = {}, {}
    for system in ("nmt", "tllm"):
        records = read_csv(sources[system])
        other_ids = [r["tweet_id"] for r in records]
        require(len(other_ids) == len(set(other_ids)), f"Duplicate posts in the {system} cohort")
        require(set(other_ids) == set(ids), f"Unmatched {system} IDs")
        orders_match[system] = other_ids == ids
        google[system] = {r["tweet_id"]: r for r in records}

    # per post: check the shared columns and collect every vote
    panel, text_rows, excluded = [], [], 0
    for original in baseline:
        ident = original["tweet_id"]
        if not has_all_labels(original, {s: google[s][ident] for s in ("nmt", "tllm")}):
            excluded += 1
            continue
        ja_votes = checked_votes(original, "ja_run_", "ja_majority_label", "ja_agreement")
        grok_votes = checked_votes(original, "grok_run_", "grok_majority_label", "grok_agreement")
        require(
            original["ja_gemini_status"] == original["grok_gemini_status"] == "ok",
            f"Invalid baseline Gemini status: {ident}",
        )
        texts = {k: original[k] for k in ("tweet_id", "url", "original_ja", "grok_translation")}
        en_votes = {"grok": grok_votes}
        en_gemini = {"grok": original["grok_gemini_label"]}

        # google translations and their votes
        for system in ("nmt", "tllm"):
            row = google[system][ident]
            for key in (
                "original_ja",
                "grok_translation",
                "ja_majority_label",
                "grok_majority_label",
                "ja_agreement",
                "grok_agreement",
                "ja_gemini_label",
                "grok_gemini_label",
            ):
                require(row[key] == original[key], f"Baseline mismatch: {system}/{ident}/{key}")
            texts[f"{system}_translation"] = row[f"google_{system}_translation"]
            require(bool(texts[f"{system}_translation"].strip()), f"Empty translation: {ident}")
            en_votes[system] = checked_votes(
                row, "google_gpt_run_", "google_gpt_majority_label", "google_gpt_agreement"
            )
            require(row["google_gemini_status"] == "ok", f"Invalid Google Gemini status: {ident}")
            en_gemini[system] = row["google_gemini_label"]
        text_rows.append(texts)

        # one panel row per translator
        for system in SYSTEMS:
            flags = classify_pair(ja_votes, en_votes[system], original["ja_gemini_label"], en_gemini[system])
            ja, en = vote_summary(ja_votes), vote_summary(en_votes[system])
            result = {"tweet_id": ident, "translator": system}
            for language, votes in (("ja", ja_votes), ("en", en_votes[system])):
                result.update({f"{language}_gpt_run_{i}_label": value for i, value in enumerate(votes, 1)})
            result.update(
                {
                    "ja_gpt_majority": ja["majority"],
                    "en_gpt_majority": en["majority"],
                    "ja_gpt_yes_votes": ja["yes_votes"],
                    "en_gpt_yes_votes": en["yes_votes"],
                    "ja_gpt_unanimous": ja["unanimous"],
                    "en_gpt_unanimous": en["unanimous"],
                    "ja_gemini_label": original["ja_gemini_label"],
                    "en_gemini_label": en_gemini[system],
                    **flags,
                }
            )
            panel.append(result)
    return panel, text_rows, orders_match, excluded


def derive_results(panel: list[dict], text_rows: list[dict]) -> tuple[dict, dict, list[dict]]:
    """Counts, overlaps and per-post memberships.

    Returns:
        (result, sets, memberships); ``sets[level][system]`` is the set of flipped tweet IDs.
    """
    universe = {r["tweet_id"] for r in text_rows}
    n = len(universe)

    # flipped post ids per criterion and translator
    by_system = {s: {r["tweet_id"]: r for r in panel if r["translator"] == s} for s in SYSTEMS}
    sets = {level: {s: {i for i, r in by_system[s].items() if r[level]} for s in SYSTEMS} for level in LEVELS}

    # per translator: flip counts, judge agreement and gpt vote patterns
    counts, evaluator_agreement, vote_patterns = [], [], []
    for system in SYSTEMS:
        rows = list(by_system[system].values())
        for level in LEVELS:
            included = [r for r in rows if r[level]]
            direction = "gemini_direction" if level == "gemini" else "gpt_direction"
            counts.append(
                {
                    "translator": system,
                    "criterion": level,
                    "n_posts": n,
                    "flips": len(included),
                    "rate_all_posts": len(included) / n,
                    "NO_to_YES": sum(r[direction] == "NO_to_YES" for r in included),
                    "YES_to_NO": sum(r[direction] == "YES_to_NO" for r in included),
                    "fraction_of_gpt_majority_flips": (
                        len(included) / len(sets["gpt_majority"][system])
                        if level != "gemini" and sets["gpt_majority"][system]
                        else None
                    ),
                }
            )

        # gpt vs gemini flips
        evaluator_agreement.append(
            {
                "translator": system,
                "both_flip_same_direction": sum(r["gpt_gemini_same"] for r in rows),
                "both_flip_opposite_direction": sum(r["opposite_direction_flips"] for r in rows),
                "gpt_only_flip": sum(r["gpt_majority"] and not r["gemini"] for r in rows),
                "gemini_only_flip": sum(r["gemini"] and not r["gpt_majority"] for r in rows),
                "neither_flip": sum(not r["gpt_majority"] and not r["gemini"] for r in rows),
            }
        )

        # majority flips by whether each side was unanimous
        for ja_unanimous, en_unanimous in itertools.product((True, False), repeat=2):
            matches = [
                r
                for r in rows
                if r["gpt_majority"] and r["ja_gpt_unanimous"] == ja_unanimous and r["en_gpt_unanimous"] == en_unanimous
            ]
            vote_patterns.append(
                {
                    "translator": system,
                    "ja_gpt_unanimous": ja_unanimous,
                    "en_gpt_unanimous": en_unanimous,
                    "majority_flips": len(matches),
                    "NO_to_YES": sum(r["gpt_direction"] == "NO_to_YES" for r in matches),
                    "YES_to_NO": sum(r["gpt_direction"] == "YES_to_NO" for r in matches),
                }
            )

    # per criterion: pairwise and three-way overlaps, exact membership
    pairs, intersections, partitions, memberships = [], [], [], []
    for level, groups in sets.items():
        for a, b in itertools.combinations(SYSTEMS, 2):
            common, union = groups[a] & groups[b], groups[a] | groups[b]
            pairs.append(
                {
                    "criterion": level,
                    "translator_a": a,
                    "translator_b": b,
                    "a_total": len(groups[a]),
                    "b_total": len(groups[b]),
                    "both": len(common),
                    "a_only": len(groups[a] - groups[b]),
                    "b_only": len(groups[b] - groups[a]),
                    "either": len(union),
                    "neither": n - len(union),
                    "jaccard_both_over_either": len(common) / len(union) if union else None,
                }
            )

        # three-way overlap
        count_by_id = {i: sum(i in groups[s] for s in SYSTEMS) for i in universe}
        common = set.intersection(*groups.values())
        either = set.union(*groups.values())
        direction = "gemini_direction" if level == "gemini" else "gpt_direction"
        intersections.append(
            {
                "criterion": level,
                "any_translator": len(either),
                "all_three": len(common),
                "exactly_one": sum(v == 1 for v in count_by_id.values()),
                "exactly_two": sum(v == 2 for v in count_by_id.values()),
                "none": sum(v == 0 for v in count_by_id.values()),
                "all_three_NO_to_YES": sum(by_system["grok"][i][direction] == "NO_to_YES" for i in common),
                "all_three_YES_to_NO": sum(by_system["grok"][i][direction] == "YES_to_NO" for i in common),
                "all_three_over_any": len(common) / len(either) if either else None,
            }
        )

        # every combination of translators
        for bits in itertools.product((False, True), repeat=3):
            selected = {i for i in universe if tuple(i in groups[s] for s in SYSTEMS) == bits}
            active = [s for s, bit in zip(SYSTEMS, bits) if bit]
            reference = active[0] if active else None
            partitions.append(
                {
                    "criterion": level,
                    "grok": bits[0],
                    "nmt": bits[1],
                    "tllm": bits[2],
                    "membership": "+".join(active) or "none",
                    "posts": len(selected),
                    "NO_to_YES": sum(by_system[reference][i][direction] == "NO_to_YES" for i in selected)
                    if reference
                    else None,
                    "YES_to_NO": sum(by_system[reference][i][direction] == "YES_to_NO" for i in selected)
                    if reference
                    else None,
                }
            )

        # with one binary Japanese label per judge, a post that flips under several
        # translators must flip in the same direction under each of them.
        for i in either:
            require(
                len({by_system[s][i][direction] for s in SYSTEMS if i in groups[s]}) == 1,
                f"Incompatible shared-baseline direction: {level}/{i}",
            )

    # per-post membership table
    for text in text_rows:
        ident = text["tweet_id"]
        row = {"tweet_id": ident, "url": text["url"]}
        for level, groups in sets.items():
            members = [s for s in SYSTEMS if ident in groups[s]]
            row[f"{level}_translators"] = "+".join(members) or "none"
            row[f"{level}_n_translators"] = len(members)
        row["ja_gpt_majority"] = by_system["grok"][ident]["ja_gpt_majority"]
        row["ja_gemini_label"] = by_system["grok"][ident]["ja_gemini_label"]
        for system in SYSTEMS:
            record = by_system[system][ident]
            for key in ("gpt_direction", "gemini_direction", "en_gpt_majority", "en_gemini_label"):
                row[f"{system}_{key}"] = record[key]
        memberships.append(row)
    return (
        {
            "n_posts": n,
            "counts": counts,
            "evaluator_agreement": evaluator_agreement,
            "vote_patterns": vote_patterns,
            "pairwise_overlap": pairs,
            "three_way_overlap": intersections,
            "exact_membership": partitions,
        },
        sets,
        memberships,
    )


def validate_results(panel: list[dict], result: dict, sets: dict, sources: dict[str, Path], excluded: int) -> None:
    """Reproduce earlier totals and check that the criteria nest and the partitions add up.

    The Grok totals of 10_aggregate_judgments.py cover a different set of posts when posts were
    left out here for a missing Google label, so that check needs ``excluded == 0``.
    """
    counts = {(r["translator"], r["criterion"]): r for r in result["counts"]}

    # grok totals must equal the earlier aggregate
    prior = load_json(sources["prior_grok_summary"])["joint"]
    expected_grok = {
        "gpt_majority": prior["majority_label_changed"],
        "gpt_unanimous": prior["gpt_stable_translation_flip"],
        "gpt_unanimous_gemini_same": prior["stable_flip_both_models"],
        "gpt_gemini_same": prior["both_models_same_translation_flip"],
        "gemini": prior["gemini_label_changed"],
    }
    for level, expected in expected_grok.items():
        require(excluded or counts["grok", level]["flips"] == expected, f"Prior Grok result differs: {level}")

    # totals and pairwise overlaps must equal the three-way comparison
    three = load_json(sources["prior_three_translator_summary"])
    for old in three["rates"]:
        current = counts[old["translator"], "gpt_majority" if old["evaluator"] == "gpt" else "gemini"]
        for key in ("flips", "NO_to_YES", "YES_to_NO"):
            require(current[key] == old[key], f"Prior total differs: {old['translator']}/{key}")
    for old in three["tests"]:
        level = "gpt_majority" if old["evaluator"] == "gpt" else "gemini"
        match = next(
            r
            for r in result["pairwise_overlap"]
            if r["criterion"] == level and r["translator_a"] == old["a"] and r["translator_b"] == old["b"]
        )
        require(
            match["both"] == old["both_flip"]
            and match["a_only"] == old["a_only_flips"]
            and match["b_only"] == old["b_only_flips"],
            "Prior pairwise overlap differs",
        )

    # criteria nest and vote patterns add up
    for system in SYSTEMS:
        require(
            sets["gpt_unanimous_gemini_same"][system] <= sets["gpt_unanimous"][system] <= sets["gpt_majority"][system],
            "Main levels are not nested",
        )
        require(
            sets["gpt_unanimous_gemini_same"][system]
            == sets["gpt_unanimous"][system] & sets["gpt_gemini_same"][system],
            "Wrong strict intersection",
        )
        require(
            sum(r["majority_flips"] for r in result["vote_patterns"] if r["translator"] == system)
            == len(sets["gpt_majority"][system]),
            "Vote-pattern totals differ",
        )

    # membership cells partition the cohort
    n_posts = len({r["tweet_id"] for r in panel})
    for level in LEVELS:
        records = [r for r in result["exact_membership"] if r["criterion"] == level]
        require(sum(r["posts"] for r in records) == n_posts, "Membership cells do not partition cohort")
        for system in SYSTEMS:
            require(
                sum(r["posts"] for r in records if r[system]) == len(sets[level][system]),
                "Membership cells do not reconstruct translator totals",
            )
    require(len(panel) == 3 * n_posts, "Panel is incomplete")


def make_figures(result: dict, destination: Path) -> None:
    """Bar charts of flip counts per criterion and of exact translator membership."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # flip counts per criterion
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    colors = ["#33658A", "#2A9D8F", "#B56576"]
    labels = ["GPT majority", "Unanimous GPT", "Unanimous GPT +\nsame-direction Gemini"]
    lookup = {(r["translator"], r["criterion"]): r["flips"] for r in result["counts"]}
    fig, ax = plt.subplots(figsize=(10.4, 5.5))
    for j, level in enumerate(MAIN_LEVELS):
        bars = ax.bar(
            [i + (j - 1) * 0.25 for i in range(3)],
            [lookup[s, level] for s in SYSTEMS],
            width=0.23,
            color=colors[j],
            label=labels[j],
        )
        ax.bar_label(bars, padding=3, fontsize=11)
    ax.set_xticks(range(3), [TITLES[s] for s in SYSTEMS])
    ax.set_ylabel("Posts with a Japanese–English label flip")
    ax.set_ylim(0, max(lookup.values()) * 1.2 or 1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#E5E7EB")
    fig.suptitle("Translation flips under increasingly strict agreement criteria", fontsize=14, y=0.98)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.51, 0.91),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    fig.subplots_adjust(top=0.75, bottom=0.13, left=0.09, right=0.98)
    for ext in ("png", "pdf"):
        fig.savefig(destination / f"robustness_counts.{ext}", dpi=190)
    plt.close(fig)

    # exact translator membership, one panel per criterion
    patterns = ["grok", "nmt", "tllm", "grok+nmt", "grok+tllm", "nmt+tllm", "grok+nmt+tllm"]
    ticks = [
        "Grok\nonly",
        "NMT\nonly",
        "TLLM\nonly",
        "Grok +\nNMT only",
        "Grok +\nTLLM only",
        "NMT +\nTLLM only",
        "All three",
    ]
    lookup = {(r["criterion"], r["membership"]): r["posts"] for r in result["exact_membership"]}
    fig, axes = plt.subplots(3, 1, figsize=(11.2, 8.8), sharex=True)
    for j, (ax, level) in enumerate(zip(axes, MAIN_LEVELS)):
        values = [lookup[level, pattern] for pattern in patterns]
        bars = ax.bar(range(7), values, color=colors[j], width=0.65)
        ax.bar_label(bars, padding=3, fontsize=10)
        ax.set_title(labels[j].replace("\n", " "), loc="left", fontsize=11)
        ax.set_ylabel("Posts")
        ax.set_ylim(0, max(values) * 1.27 + 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#E5E7EB")
    axes[-1].set_xticks(range(7), ticks)
    fig.suptitle("Which posts flip across translators?", fontsize=15, y=0.98)
    fig.subplots_adjust(top=0.91, bottom=0.1, left=0.08, right=0.98, hspace=0.45)
    for ext in ("png", "pdf"):
        fig.savefig(destination / f"translator_overlap.{ext}", dpi=190)
    plt.close(fig)


def write_report(result: dict, destination: Path) -> None:
    """Barebones REPORT.md: counts, directions and overlaps."""
    lookup = {(r["translator"], r["criterion"]): r for r in result["counts"]}
    overlap = {r["criterion"]: r for r in result["three_way_overlap"]}
    write_markdown(
        destination / "REPORT.md",
        [
            "# Translator overlap of Japanese→English label flips",
            "",
            f"n = {result['n_posts']:,} posts. GPT: 3-run majority. Gemini: 1 run.",
            "",
            markdown_table(
                ["Translator", *[LEVELS[level] for level in MAIN_LEVELS]],
                [[TITLES[s], *[lookup[s, level]["flips"] for level in MAIN_LEVELS]] for s in SYSTEMS],
            ),
            "",
            markdown_table(
                ["Translator", "Criterion", "NO→YES", "YES→NO", "Total"],
                [
                    [
                        TITLES[s],
                        LEVELS[level],
                        lookup[s, level]["NO_to_YES"],
                        lookup[s, level]["YES_to_NO"],
                        lookup[s, level]["flips"],
                    ]
                    for s in SYSTEMS
                    for level in MAIN_LEVELS
                ],
            ),
            "",
            markdown_table(
                ["Criterion", "≥1 translator", "Exactly 1", "Exactly 2", "All 3"],
                [
                    [
                        LEVELS[level],
                        *[overlap[level][k] for k in ("any_translator", "exactly_one", "exactly_two", "all_three")],
                    ]
                    for level in MAIN_LEVELS
                ],
            ),
            "",
            markdown_table(
                ["Criterion", "Pair", "Both", "First only", "Second only", "Jaccard"],
                [
                    [
                        LEVELS[r["criterion"]],
                        f"{TITLES[r['translator_a']]} / {TITLES[r['translator_b']]}",
                        r["both"],
                        r["a_only"],
                        r["b_only"],
                        f"{100 * r['jaccard_both_over_either']:.1f}%"
                        if r["jaccard_both_over_either"] is not None
                        else "n/a",
                    ]
                    for r in result["pairwise_overlap"]
                    if r["criterion"] in MAIN_LEVELS
                ],
            ),
            "",
            markdown_table(
                ["Translator", "Both, same direction", "Both, opposite", "GPT only", "Gemini only", "Neither"],
                [
                    [
                        TITLES[r["translator"]],
                        r["both_flip_same_direction"],
                        r["both_flip_opposite_direction"],
                        r["gpt_only_flip"],
                        r["gemini_only_flip"],
                        r["neither_flip"],
                    ]
                    for r in result["evaluator_agreement"]
                ],
            ),
        ],
    )


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    args = parser.parse_args()
    cli.setup_logging()

    # self-check of the flip classification on known vote patterns
    check_known_cases()
    output_root = cli.resolve_output_root(args, {})
    destination = output_root / "analysis/three_translators/robustness"

    # hash the inputs before reading them
    sources = {name: args.data_root / relative for name, relative in SOURCE_PATHS.items()}
    hashes_before = {name: sha256_file(path) for name, path in sources.items()}

    # build, derive and validate
    panel, texts, orders, excluded = make_panel(sources)
    result, sets, memberships = derive_results(panel, texts)
    validate_results(panel, result, sets, sources, excluded)
    if excluded:
        LOGGER.warning("Left out %d posts with a missing label", excluded)
        result["excluded_missing_labels"] = excluded

    # write the tables and the flip sets
    destination.mkdir(parents=True, exist_ok=True)
    for name in (
        "counts",
        "evaluator_agreement",
        "vote_patterns",
        "pairwise_overlap",
        "three_way_overlap",
        "exact_membership",
    ):
        write_csv(destination / f"{name}.csv", result[name])
    write_csv(destination / "paired_votes.csv", panel)
    write_csv(destination / "post_membership.csv", memberships)
    save_json(
        destination / "flip_sets.json",
        {
            level: {
                **{s: sorted(ids) for s, ids in groups.items()},
                "all_three": sorted(set.intersection(*groups.values())),
                "any_translator": sorted(set.union(*groups.values())),
            }
            for level, groups in sets.items()
        },
    )

    # summary, figures and report
    result.update(
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "main_criteria": list(MAIN_LEVELS),
            "criterion_names": LEVELS,
            "source_paths": dict(SOURCE_PATHS),
            "source_sha256": hashes_before,
            "source_orders_match_baseline": orders,
            "unique_saved_judgments": len(texts) * 16,  # 2 judges x (4 + 4) texts/runs per post
            "new_model_calls": 0,
        }
    )
    save_json(destination / "summary.json", result)
    make_figures(result, destination)
    write_report(result, destination)

    # inputs must be unchanged; write the audit record
    hashes_after = {name: sha256_file(path) for name, path in sources.items()}
    require(hashes_after == hashes_before, "Source file changed during analysis")
    save_json(
        destination / "audit.json",
        {
            "n_unique_posts": len(texts),
            "post_translator_rows": len(panel),
            "all_three_translator_cohorts_match": True,
            "all_individual_labels_valid": not excluded,
            "all_saved_gpt_majorities_and_agreement_flags_recomputed": True,
            "original_grok_results_reproduced": not excluded,
            "prior_six_translator_pair_overlaps_reproduced": True,
            "nested_criteria_and_membership_partitions_verified": True,
            "five_known_label_patterns_and_missing_label_rejection_passed": True,
            "source_files_unchanged": hashes_after == hashes_before,
            "source_sha256": hashes_after,
            "new_model_calls": 0,
        },
    )
    cli.write_run_config(destination, args)
    LOGGER.info(
        "Strict flips shared by all three translators: %d",
        len(set.intersection(*sets["gpt_unanimous_gemini_same"].values())),
    )


if __name__ == "__main__":
    main()
