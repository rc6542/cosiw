"""Recompute the paper's tables and figures from the public data alone (data/public/).

No post text is needed. Files the private pipeline also writes keep its relative path and format:

  analysis/three_translators/flip_rates.csv, paired_tests.csv        translator table
  analysis/instruction_language_full/breakdown.csv                    prompt-language table
  analysis/week_final/paired_ap.json, constant_baseline_ap.json       AP gains (Exp. 5)

New files under public_reproduction/:
  phrase_changes.csv          phrase-swap table (posts where a swap changed the majority label)
  prediction_ap.csv           flip-prediction table (average precision of out-of-fold scores)
  evaluation_overlap.png, evaluation_classifiers.png    flip-overlap and classifier figures

Not reproducible without text: fitting the flip-prediction models, the encoders and Qi et al.'s
classifiers (their saved scores are used), and the case review.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

from ragebait import cli, config, figures, tables
from ragebait.io_utils import read_csv, require, write_csv
from ragebait.voting import count_instruction_flips

LOGGER = logging.getLogger("reproduce_from_public")
VERSIONS = ("ja",) + config.TRANSLATORS
JUDGES = ("gpt", "gemini")
NEW = "public_reproduction"


def majority(labels: list[str]) -> str:
    return Counter(labels).most_common(1)[0][0]


def exp1_rows(public: Path) -> list[dict]:
    """Per post: GPT 3-run majority and Gemini label of each version, columns <judge>_<version>."""
    labels: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for r in read_csv(public / "exp1_judgments.csv"):
        labels[r["tweet_id"], r["judge"], r["version"]].append(r["label"])

    # majority per post, judge and version
    rows = []
    for r in read_csv(public / "tweet_ids.csv"):
        row = {"tweet_id": r["tweet_id"]}
        for judge in JUDGES:
            for version in VERSIONS:
                votes = labels[r["tweet_id"], judge, version]
                require(len(votes) == (3 if judge == "gpt" else 1), f"Vote count: {r['tweet_id']}")
                row[f"{judge}_{version}"] = majority(votes)
        rows.append(row)
    return rows


def translator_tables(rows: list[dict], destination: Path, seed: int, n_resamples: int) -> None:
    """Same files and format as 11_compare_translators.py."""
    rates, tests = tables.three_translator_tables(rows, seed, n_resamples)
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "paired_tests.csv", tests, atomic=True)
    write_csv(
        destination / "flip_rates.csv",
        [{k: v for k, v in r.items() if not isinstance(v, list)} for r in rates],
        atomic=True,
    )


def prompt_language_table(public: Path, destination: Path) -> None:
    """Same breakdown.csv as 31_prompt_language_report.py, from the individual votes."""
    assignment = {r["tweet_id"]: r for r in read_csv(public / "exp3_assignment.csv")}
    votes: dict[tuple, dict[str, str]] = defaultdict(dict)
    for r in read_csv(public / "exp3_votes.csv"):
        key = (r["provider"], r["tweet_id"], r["system"], r["text_language"], r["instruction"])
        require(r["repeat"] not in votes[key], f"Duplicate vote: {key}")
        votes[key][r["repeat"]] = r["label"]

    # majority per condition, then flips per scope
    table = []
    for provider in JUDGES:
        posts = []
        for tid, unit in assignment.items():
            post = {"tweet_id": tid, "system": unit["system"]}
            for lang in ("ja", "en"):
                for instruction in ("ja", "en"):
                    group = votes[provider, tid, unit["system"], lang, instruction]
                    require(set(group) == {"1", "2", "3"}, f"Missing run: {provider} {tid}")
                    post[f"{lang}_{instruction}"] = majority(list(group.values()))
            posts.append(post)
        for scope, group in tables.prompt_language_scopes(posts, assignment):
            table.append(dict(provider=provider, scope=scope, **count_instruction_flips(group)))

    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "breakdown.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def ap_gains(public: Path, destination: Path, seed: int, resamples: int) -> None:
    """Same JSON files as 52_bootstrap_ap_gain.py (style and constant baselines)."""
    scores = pd.read_csv(public / "exp5_qi_oof_scores.csv", dtype={"pair_id": str})
    data = pd.read_csv(public / "exp5_pairs.csv", dtype={"tweet_id": str})
    destination.mkdir(parents=True, exist_ok=True)
    for baseline, filename in (("style", "paired_ap.json"), ("constant", "constant_baseline_ap.json")):
        out = tables.ap_gain_summary(scores, data, baseline, seed, resamples)
        (destination / filename).write_text(json.dumps(out, indent=2), encoding="utf8")


def phrase_changes(public: Path) -> list[dict]:
    """Phrase-swap table: posts where swapping a phrase changed the fresh majority label."""
    # fresh phrase-swap labels and follow-up votes
    variants = {r["variant_id"]: r for r in read_csv(public / "exp2_phrase_variants.csv")}
    runs: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in read_csv(public / "exp2_phrase_labels.csv"):
        if r["status"] == "ok" and r["label"] in config.LABELS:
            runs[r["provider"], r["variant_id"]].append(r["label"])
    follow_variants = {r["variant_id"]: r for r in read_csv(public / "exp2_followup_variants.csv")}
    follow = {(r["provider"], r["variant"]): r["majority"] for r in read_csv(public / "exp2_followup_votes.csv")}
    pairs = read_csv(public / "exp2_word_swaps.csv")
    rows = []
    for provider in JUDGES:
        # phrase16: majority per frame and condition, complete experiments only
        majorities: dict[tuple[str, str, str], str] = {}
        complete: dict[str, bool] = defaultdict(lambda: True)
        for vid, v in variants.items():
            labels = runs[provider, vid]
            complete[v["experiment_id"]] &= len(labels) == 3
            if len(labels) == 3:
                majorities[v["experiment_id"], v["frame"], v["condition"]] = majority(labels)
        good = [e for e in sorted(complete) if complete[e]]
        changed = sum(any(majorities[e, f, "original"] != majorities[e, f, "swap"] for f in ("a", "b")) for e in good)
        rows.append(dict(sample="phrase16", provider=provider, posts_changed=changed, posts=len(good)))

        # followup20: saved majorities, after checking the variant naming
        changed = 0
        for pair in pairs:
            frames = [[follow[provider, pair["pair"] + f + c] for c in "01"] for f in "ab"]
            for f, system in zip("ab", (pair["a"], pair["b"])):
                for c, condition in zip("01", ("original", "swap")):
                    variant = follow_variants[pair["pair"] + f + c]
                    require(variant["system"] == system and variant["condition"] == condition, "Variant naming")
            changed += any(original != swap for original, swap in frames)
        rows.append(dict(sample="followup20", provider=provider, posts_changed=changed, posts=len(pairs)))
    return rows


def prediction_ap(public: Path) -> list[dict]:
    """Flip-prediction table: average precision of each model's out-of-fold scores (4,671 pairs)."""
    pairs = pd.read_csv(public / "exp5_pairs.csv", dtype={"pair_id": str})
    oof = pd.read_csv(public / "exp5_oof_scores.csv", dtype={"pair_id": str})
    qi = pd.read_csv(public / "exp5_qi_oof_scores.csv", dtype={"pair_id": str})
    rows = []
    for provider in JUDGES:
        y = pairs.set_index("pair_id")[f"{provider}_flip"]
        rows.append(dict(provider=provider, inputs="constant", average_precision=float(y.mean())))

        # style, text and combined logistic models
        for model, inputs in (
            ("style_logreg", "style"),
            ("text_logreg", "text"),
            ("combined_logreg", "style_and_text"),
        ):
            part = oof[(oof.provider == provider) & (oof.model == model)]
            require(len(part) == len(pairs), f"OOF rows: {provider} {model}")
            rows.append(
                dict(
                    provider=provider, inputs=inputs, average_precision=average_precision_score(part.target, part.score)
                )
            )

        # qi score models
        for variant in ("qi_scores", "style_and_qi"):
            part = qi[(qi.provider == provider) & (qi.variant == variant)].set_index("pair_id").loc[y.index]
            rows.append(
                dict(provider=provider, inputs=variant, average_precision=average_precision_score(y, part.score))
            )
    return rows


def paper_figures(rows: list[dict], public: Path, destination: Path) -> None:
    figures.setup_style()
    destination.mkdir(parents=True, exist_ok=True)
    figures.overlap_figure(pd.DataFrame(rows), destination / "evaluation_overlap.png")
    encoders = pd.read_csv(public / "exp4_encoder_predictions.csv", dtype={"tweet_id": str})
    labels = {m: g.pivot(index="tweet_id", columns="version", values="label") for m, g in encoders.groupby("model")}
    holdout = labels["xlmt"].index
    judged = pd.DataFrame(rows).set_index("tweet_id").loc[holdout]
    for judge in JUDGES:
        labels[judge] = judged[[f"{judge}_{v}" for v in VERSIONS]].set_axis(list(VERSIONS), axis=1)
    figures.classifier_figure(labels, destination / "evaluation_classifiers.png")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--public-dir", type=Path, default=config.PROJECT_ROOT / "data/public")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--seed", type=int, default=config.SEED_TRANSLATOR_BOOTSTRAP, help="translator-table bootstrap seed"
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=config.BOOTSTRAP_RESAMPLES)
    parser.add_argument("--ap-seed", type=int, default=config.SEED_FOLLOWUP, help="AP-gain bootstrap seed")
    parser.add_argument("--ap-resamples", type=int, default=1000)
    args = parser.parse_args()
    cli.setup_logging()

    # rebuild each table from data/public
    public, out = args.public_dir, args.output_root
    rows = exp1_rows(public)
    translator_tables(rows, out / "analysis/three_translators", args.seed, args.bootstrap_resamples)
    prompt_language_table(public, out / "analysis/instruction_language_full")
    ap_gains(public, out / "analysis/week_final", args.ap_seed, args.ap_resamples)

    # new tables and figures
    (out / NEW).mkdir(parents=True, exist_ok=True)
    for name, table in (("phrase_changes", phrase_changes(public)), ("prediction_ap", prediction_ap(public))):
        write_csv(out / NEW / f"{name}.csv", table)
        LOGGER.info("%s: %s", name, table)
    paper_figures(rows, public, out / NEW)
    LOGGER.info("Wrote %s", out)


if __name__ == "__main__":
    main()
