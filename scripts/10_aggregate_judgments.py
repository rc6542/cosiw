"""Experiment 1, step 1: aggregate the Japanese and Grok-English judgments.

Builds the per-post GPT majority over three independent batch runs, then joins the single
Gemini run. GPT and Gemini are kept separate (no pooled 3:1 weighting).

Inputs (under --data-root):
    annotation_both{,_repeat_2,_repeat_3}/          three GPT runs (state.json, annotated_posts.csv)
    annotation_vertex_gemini_3_8_flash/             one Gemini run
Outputs (under --output-root):
    annotation_mini_aggregate/   aggregated_posts.csv, disagreements.csv, summary.json, summary.md
    annotation_all_aggregate/    aggregated_posts.csv, review_posts.csv, summary.json
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

from ragebait import cli, config
from ragebait.io_utils import (
    load_json,
    markdown_table,
    read_csv,
    read_jsonl,
    save_json,
    sha256_file,
    write_csv,
    write_markdown,
)

LOGGER = logging.getLogger("aggregate_judgments")
GPT_RUNS = ("annotation_both", "annotation_both_repeat_2", "annotation_both_repeat_3")
GEMINI_RUN = "annotation_vertex_gemini_3_8_flash"
RUN_FIELDS = ("label", "reason", "status", "error", "model", "batch_id")
TEXTS = ("ja", "grok")  # column prefixes: Japanese original, Grok English translation


def load_gpt_runs(data_root: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Load and cross-check the three GPT runs.

    Returns:
        (states, tables, provenance): one entry per run; ``tables`` map tweet_id -> row.
    """
    states, tables, provenance = [], [], []
    for name in GPT_RUNS:
        folder = data_root / name
        state = load_json(folder / "state.json")
        assert state["column"] == "both", name

        # rows must match the frozen source rows
        rows = read_csv(folder / "annotated_posts.csv")
        table = {row["tweet_id"]: row for row in rows}
        assert len(table) == len(rows) == len(state["rows"]), f"Duplicate/missing IDs: {name}"
        for original in state["rows"]:
            assert {k: table[original["tweet_id"]][k] for k in state["fields"]} == original, (
                f"Source row mismatch: {name}"
            )

        # later runs must reuse the first run's settings and requests
        if states:
            for key in (
                "rows",
                "fields",
                "column",
                "skipped",
                "model",
                "prompt_sha256",
                "temperature",
                "reasoning_effort",
            ):
                assert state[key] == states[0][key], f"Experiment settings differ: {key}"
            assert (folder / "requests.jsonl").read_bytes() == (data_root / GPT_RUNS[0] / "requests.jsonl").read_bytes()

        states.append(state)
        tables.append(table)
        provenance.append(
            {"run": name, "batch_id": state["batch_id"], "csv_sha256": sha256_file(folder / "annotated_posts.csv")}
        )
    assert len({s["batch_id"] for s in states}) == 3, "Runs must be independent batches"
    return states, tables, provenance


def aggregate_gpt(states: list[dict], tables: list[dict]) -> tuple[list[dict], dict, Counter]:
    """Per-post majority vote within each text (requires all three valid labels).

    Returns:
        (rows, summaries, pair_counts): output rows in source order, label/agreement counters
        per text, and counts of (Japanese majority, English majority) pairs.
    """
    output = []
    summaries = {prefix: Counter() for prefix in TEXTS}
    pair_counts = Counter()
    for original in states[0]["rows"]:
        row = dict(original)
        row["annotation_model"] = states[0]["model"]
        for prefix in TEXTS:
            # copy each run's fields; keep only valid labels
            labels = []
            for number, table in enumerate(tables, 1):
                source = table[original["tweet_id"]]
                for field in RUN_FIELDS:
                    row[f"{prefix}_run_{number}_{field}"] = source[f"{prefix}_{field}"]
                batch_id = source[f"{prefix}_batch_id"]
                assert batch_id == states[number - 1]["batch_id"] or batch_id.startswith("online-recovery:")
                if source[f"{prefix}_status"] == "ok":
                    assert source[f"{prefix}_label"] in config.LABELS
                    assert source[f"{prefix}_model"].startswith(states[0]["model"])
                    labels.append(source[f"{prefix}_label"])

            # majority needs all three valid labels
            counts = Counter(labels)
            complete = len(labels) == 3
            row[f"{prefix}_valid_runs"] = len(labels)
            row[f"{prefix}_yes_votes"] = counts["YES"]
            row[f"{prefix}_no_votes"] = counts["NO"]
            row[f"{prefix}_majority_label"] = ("YES" if counts["YES"] >= 2 else "NO") if complete else ""
            row[f"{prefix}_agreement"] = ("3/3" if len(counts) == 1 else "2/3") if complete else "incomplete"
            summaries[prefix][row[f"{prefix}_majority_label"] or "incomplete"] += 1
            summaries[prefix][row[f"{prefix}_agreement"]] += 1

        # did the majority label change after translation
        ja, en = row["ja_majority_label"], row["grok_majority_label"]
        row["majority_label_changed"] = ("YES" if ja != en else "NO") if ja and en else ""
        row["any_run_disagreement"] = "YES" if any(row[f"{p}_agreement"] == "2/3" for p in TEXTS) else "NO"
        pair_counts[f"{ja or 'missing'}/{en or 'missing'}"] += 1
        output.append(row)
    return output, summaries, pair_counts


def write_gpt_aggregate(
    destination: Path, output: list[dict], summaries: dict, pair_counts: Counter, provenance: list[dict]
) -> None:
    """Write annotation_mini_aggregate/ (CSV, JSON summary, barebones markdown)."""
    destination.mkdir(parents=True, exist_ok=True)

    # full table and the posts with any split vote
    for filename, rows in [
        ("aggregated_posts.csv", output),
        ("disagreements.csv", [r for r in output if r["any_run_disagreement"] == "YES"]),
    ]:
        write_csv(destination / filename, rows, fields=list(output[0]))
        reread = read_csv(destination / filename)
        assert [r["tweet_id"] for r in reread] == [r["tweet_id"] for r in rows]

    # json summary
    model = output[0]["annotation_model"]
    summary = {
        "model": model,
        "posts": len(output),
        "runs": provenance,
        "method": "Separate majority vote for original_ja and grok_translation. Require all three valid labels. "
        "Reasons are retained per run, not synthesized.",
        "languages": {p: dict(v) for p, v in summaries.items()},
        "majority_pairs_ja_english": dict(pair_counts),
        "posts_with_any_run_disagreement": sum(r["any_run_disagreement"] == "YES" for r in output),
        "posts_with_majority_translation_label_change": sum(r["majority_label_changed"] == "YES" for r in output),
    }
    save_json(destination / "summary.json", summary)

    # markdown summary
    table = [
        [name, summaries[p]["YES"], summaries[p]["NO"], summaries[p]["3/3"], summaries[p]["2/3"]]
        for p, name in (("ja", "Japanese"), ("grok", "Grok English"))
    ]
    write_markdown(
        destination / "summary.md",
        [
            f"# {model}: three-run aggregate",
            "",
            f"n = {len(output)} posts, 3 runs per text.",
            "",
            markdown_table(["Text", "Majority YES", "Majority NO", "3/3", "2/3"], table),
            "",
            f"Posts with any 2/3 split: {summary['posts_with_any_run_disagreement']}",
            "",
            f"Japanese vs English majority differs: {summary['posts_with_majority_translation_label_change']}",
        ],
    )


def join_gemini(data_root: Path, mini: list[dict]) -> tuple[list[dict], dict, Counter, dict]:
    """Join the single Gemini run to the GPT aggregate and derive agreement flags.

    Returns:
        (rows, per_text_stats, joint_counts, gemini_state).
    """
    # gemini must use the same rows, prompt and temperature as the gpt baseline
    vertex = data_root / GEMINI_RUN
    gemini = read_csv(vertex / "annotated_posts.csv")
    state = load_json(vertex / "state.json")
    baseline = load_json(data_root / "annotation_both/state.json")
    assert state["rows"] == baseline["rows"]
    assert state["prompt_sha256"] == baseline["prompt_sha256"]
    assert state["temperature"] == baseline["temperature"]

    # same post ids as the gpt aggregate
    gemini_by_id = {r["tweet_id"]: r for r in gemini}
    assert len(gemini_by_id) == len(gemini) == len(mini)
    assert set(gemini_by_id) == {r["tweet_id"] for r in mini}

    # compare the submitted prompt text itself, not only the metadata hashes
    openai_requests = read_jsonl(data_root / "annotation_both/requests.jsonl")
    vertex_requests = read_jsonl(vertex / "requests.jsonl")
    assert len(openai_requests) == len(vertex_requests)
    for a, b in zip(openai_requests, vertex_requests):
        assert a["body"]["messages"][0]["content"] == b["request"]["contents"][0]["parts"][0]["text"]

    # join gemini to the gpt majority, one row per post
    combined = []
    stats = {p: Counter() for p in TEXTS}
    joint = Counter()
    for source in mini:
        row = dict(source)
        row.pop("annotation_model")
        g = gemini_by_id[row["tweet_id"]]
        for field in baseline["fields"]:
            assert row[field] == g[field]

        # a post without all four labels (two gpt majorities, two gemini) is left out of every count
        complete = all(row[p + "_majority_label"] and g[p + "_status"] == "ok" for p in TEXTS)
        for p in TEXTS:
            if g[p + "_status"] == "ok":
                assert g[p + "_label"] in config.LABELS and g[p + "_model"] == state["model"]
            assert g[p + "_batch_id"] == state["batch_id"] or g[p + "_batch_id"].startswith("online-recovery:")
            for field in RUN_FIELDS:
                row[f"{p}_gemini_{field}"] = g[f"{p}_{field}"]
            if not complete:
                row[p + "_models_agree"] = row[p + "_consensus_label"] = ""
                row[p + "_consensus_status"] = "missing_label"
                continue
            gpt_label, gemini_label = row[p + "_majority_label"], g[p + "_label"]
            row[p + "_models_agree"] = "YES" if gpt_label == gemini_label else "NO"
            row[p + "_consensus_label"] = gpt_label if gpt_label == gemini_label else ""
            row[p + "_consensus_status"] = "agreed" if gpt_label == gemini_label else "model_disagreement"

            # agreement counts per text
            c = stats[p]
            c["gpt_" + gpt_label] += 1
            c["gemini_" + gemini_label] += 1
            c["gpt_" + gpt_label + "_gemini_" + gemini_label] += 1
            c["agreement" if gpt_label == gemini_label else "disagreement"] += 1
            c["gpt_unanimous" if row[p + "_agreement"] == "3/3" else "gpt_split"] += 1
            if gpt_label != gemini_label:
                c["disagree_gpt_unanimous" if row[p + "_agreement"] == "3/3" else "disagree_gpt_split"] += 1

        # post-level flip and review flags
        if not complete:
            row.update(
                gemini_label_changed="",
                gpt_stable_translation_flip="",
                both_models_same_translation_flip="",
                review_needed="",
            )
            combined.append(row)
            continue
        row["gemini_label_changed"] = "YES" if g["ja_label"] != g["grok_label"] else "NO"
        row["gpt_stable_translation_flip"] = (
            "YES"
            if row["majority_label_changed"] == "YES" and row["ja_agreement"] == row["grok_agreement"] == "3/3"
            else "NO"
        )
        row["both_models_same_translation_flip"] = (
            "YES"
            if row["majority_label_changed"] == row["gemini_label_changed"] == "YES"
            and row["ja_models_agree"] == row["grok_models_agree"] == "YES"
            else "NO"
        )
        row["review_needed"] = (
            "YES"
            if row["any_run_disagreement"] == "YES"
            or row["ja_models_agree"] == "NO"
            or row["grok_models_agree"] == "NO"
            else "NO"
        )

        # joint counts across both texts
        for flag in (
            "majority_label_changed",
            "gemini_label_changed",
            "gpt_stable_translation_flip",
            "both_models_same_translation_flip",
            "review_needed",
        ):
            joint[flag] += row[flag] == "YES"
        joint["gemini_translation_" + g["ja_label"] + "_" + g["grok_label"]] += 1
        if row["majority_label_changed"] == row["gemini_label_changed"] == "YES":
            joint["both_flip"] += 1
        if row["gpt_stable_translation_flip"] == row["both_models_same_translation_flip"] == "YES":
            joint["stable_flip_both_models"] += 1
        if row["ja_models_agree"] == row["grok_models_agree"] == "YES":
            joint["models_agree_both_languages"] += 1
        if (
            row["ja_agreement"] == row["grok_agreement"] == "3/3"
            and row["ja_models_agree"] == row["grok_models_agree"] == "YES"
        ):
            joint["all_runs_agree_within_each_language"] += 1
        combined.append(row)

    for c in stats.values():  # Cohen's kappa between GPT majority and Gemini
        n = c["agreement"] + c["disagreement"]
        observed = c["agreement"] / n
        expected = (c["gpt_YES"] * c["gemini_YES"] + c["gpt_NO"] * c["gemini_NO"]) / n**2
        c["cohen_kappa"] = (observed - expected) / (1 - expected)
    return combined, stats, joint, state


def write_all_aggregate(
    destination: Path, data_root: Path, combined: list[dict], stats: dict, joint: Counter, state: dict
) -> None:
    """Write annotation_all_aggregate/ (CSV and JSON summary)."""
    destination.mkdir(parents=True, exist_ok=True)

    # full table and the posts needing review
    for filename, rows in [
        ("aggregated_posts.csv", combined),
        ("review_posts.csv", [r for r in combined if r["review_needed"] == "YES"]),
    ]:
        write_csv(destination / filename, rows, fields=list(combined[0]))
        assert [r["tweet_id"] for r in read_csv(destination / filename)] == [r["tweet_id"] for r in rows]

    # json summary
    n = len(combined)
    gpt_effort = load_json(data_root / "annotation_both/state.json")["reasoning_effort"]
    valid = sum(row[f"{p}_run_{i}_status"] == "ok" for row in combined for p in TEXTS for i in (1, 2, 3)) + sum(
        row[f"{p}_gemini_status"] == "ok" for row in combined for p in TEXTS
    )
    summary = {
        "posts": n,
        "valid_labels": valid,
        "method": "Majority vote within three GPT runs; compare to one Gemini run. Consensus only when models agree. "
        "No pooled 3-to-1 model weighting.",
        "languages": {p: dict(c) for p, c in stats.items()},
        "joint": dict(joint),
        "gemini_batch_id": state["batch_id"],
        "gemini_csv_sha256": sha256_file(data_root / GEMINI_RUN / "annotated_posts.csv"),
        "limitations": [
            "One Gemini run, three GPT runs.",
            f"GPT reasoning_effort={gpt_effort}; Gemini thinking={state['thinking']}.",
            "Same Japanese prompt applied separately to Japanese text and Grok English translation.",
            "Agreement is not human-validated accuracy. Language differences do not alone establish "
            "translation errors.",
        ],
    }
    missing = sum(row["review_needed"] == "" for row in combined)
    if missing:
        summary["excluded_missing_labels"] = missing
    save_json(destination / "summary.json", summary, ensure_ascii=True)


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    args = parser.parse_args()
    cli.setup_logging()
    output_root = cli.resolve_output_root(args, {})
    states, tables, provenance = load_gpt_runs(args.data_root)
    mini, summaries, pair_counts = aggregate_gpt(states, tables)
    write_gpt_aggregate(output_root / "annotation_mini_aggregate", mini, summaries, pair_counts, provenance)
    combined, stats, joint, state = join_gemini(args.data_root, mini)
    write_all_aggregate(output_root / "annotation_all_aggregate", args.data_root, combined, stats, joint, state)
    cli.write_run_config(output_root / "annotation_all_aggregate", args)
    LOGGER.info("Aggregated %d posts: %s", len(combined), dict(joint))


if __name__ == "__main__":
    main()
