"""Write the public data release (data/public/) from the private study data.

Every table is built from saved pipeline outputs (scripts 10-52), with an explicit column list.
The one exception is qi_test_ids.csv, which also reads test_ids.csv, the 2,000 IDs of Qi et al.'s
test split that the posts were collected from.
Nothing that contains or is computed from post text is written: no texts, translations, LLM
reasons, raw responses, review notes, text hashes or style features. The only text excerpts
are the swapped phrases of Experiment 2 (SPAN_COLUMNS).

Before anything is written, every table is checked:
  * its columns are exactly the declared ones, and none matches DENIED_COLUMN;
  * every cell outside SPAN_COLUMNS is ASCII without spaces (IDs, labels, numbers, enums);
  * every span cell is at most MAX_SPAN_CHARS characters.

Output: one CSV per table (UTF-8, no BOM, LF) and README.md (column descriptions).
"""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import zipfile
from collections import Counter
from pathlib import Path

from ragebait import cli, config
from ragebait.io_utils import csv_bytes, read_csv, require

LOGGER = logging.getLogger("export_release")
DEFAULT_OUTPUT = config.PROJECT_ROOT / "data/public"
COHORT = "analysis/three_translators"
PHRASE = "analysis/translation_phrase_experiment"
FOLLOWUP = "analysis/week_final"
PROMPT = "analysis/instruction_language_full"
FLIP = "analysis/ml_flip_prediction"
COLAB = "analysis/week_final/colab"
VERSIONS = ("ja",) + config.TRANSLATORS
QI_MODELS = ("tohoku", "rinna", "line")
ENCODER_ZIPS = (
    ("xlmr", "xlmr_four_block_results.zip"),
    ("xlmt", "xlmt_four_block_results.zip"),
    ("e5", "e5_logistic_results.zip"),
)
PROMPT_BATCHES = (
    "gpt_en_1",
    "gpt_en_2",
    "gpt_en_3",
    "gemini_ja_2",
    "gemini_ja_3",
    "gemini_en_1",
    "gemini_en_2",
    "gemini_en_3",
)
CASE_CATEGORIES = ("charged_wording", "idiom_metaphor", "omission_addition", "changed_reference", "grammatical_clarity")

SPAN_COLUMNS = {"span_a", "span_b", "left", "right"}
MAX_SPAN_CHARS = 80
SAFE_CELL = re.compile(r"^[A-Za-z0-9_.:/+\-]*$")
DENIED_COLUMN = re.compile(
    r"text$|_ja$|^original|translation|reason|raw|rationale|interpretation|^title$|notes?$|retained_content|^limit$"
    r"|sha256|^ja_|^delta_|log_length_ratio|alignment|_start$|_end$|^url$"
)

# table name -> (columns, description used in README.md)
SCHEMAS: dict[str, tuple[tuple[str, ...], str]] = {
    "tweet_ids": (("tweet_id",), "The 1,557 recovered posts, in cohort order."),
    "qi_test_ids": (
        ("tweet_id", "status"),
        "All 2,000 IDs of Qi et al.'s test split. status: recovered or unavailable (post could not "
        "be retrieved when collected).",
    ),
    "exp1_judgments": (
        ("tweet_id", "version", "judge", "run", "label"),
        "Experiment 1. version: ja (original) or the translator (grok, nmt, tllm). judge: gpt "
        "(runs 1-3) or gemini (run 1). Japanese prompt.",
    ),
    "exp2_case_review": (
        ("tweet_id", "group", *CASE_CATEGORIES),
        "Experiment 2, 24-post case review: sample group and coded contrast categories (1 = present).",
    ),
    "exp2_phrase_contexts": (
        (
            "experiment_id",
            "tweet_id",
            "group",
            "category",
            "system_a",
            "system_b",
            "span_a",
            "span_b",
            "historical_gpt_a",
            "historical_gpt_a_votes",
            "historical_gemini_a",
            "historical_gpt_b",
            "historical_gpt_b_votes",
            "historical_gemini_b",
        ),
        "Experiment 2, 16 phrase swaps: the span of translation A swapped with the span of "
        "translation B, and the Experiment 1 labels of A and B.",
    ),
    "exp2_phrase_variants": (
        ("variant_id", "experiment_id", "tweet_id", "frame", "frame_system", "donor_system", "condition"),
        "The 64 judged texts: frame translation, donor of the swapped span, original or swapped.",
    ),
    "exp2_phrase_labels": (
        ("provider", "variant_id", "repeat", "status", "label"),
        "Labels of the 64 texts, 3 runs per provider.",
    ),
    "exp2_followup_excluded_ids": (
        ("tweet_id",),
        "Posts already examined before the follow-up selection, excluded from it (23_prepare_followups.py): "
        "the 24 case-review posts (scripts 19 and 20) and 43 posts from earlier pilots and notes whose code "
        "is not part of this repository. A fixed input; posts outside the cohort are left out.",
    ),
    "exp2_word_swaps": (
        ("pair", "tweet_id", "a", "b", "left", "right"),
        "Experiment 2 follow-up: word `left` in translation a swapped with word `right` in translation b.",
    ),
    "exp2_followup_variants": (
        ("variant_id", "tweet_id", "system", "condition", "instruction"),
        "Follow-up texts: word swaps (condition original/swap) and the 24-post prompt pilot "
        "(condition prompt; system ja = Japanese text). instruction: prompt language.",
    ),
    "exp2_followup_votes": (
        ("provider", "variant", "tweet_id", "votes", "majority"),
        "Labels of the follow-up texts: 3 runs (votes, run order) and their majority.",
    ),
    "exp3_assignment": (
        ("tweet_id", "system", "pilot"),
        "Experiment 3: the translation judged for each post; pilot = 1 for the 24 pilot posts.",
    ),
    "exp3_votes": (
        ("tweet_id", "system", "text_language", "provider", "instruction", "repeat", "label", "origin"),
        "Experiment 3: every vote per (post, text language, instruction language, provider), runs 1-3. "
        "origin: historical (Experiment 1 run), pilot (prompt pilot) or the new batch.",
    ),
    "exp4_qi_scores": (
        (
            "tweet_id",
            *[f"{m}_ja_{field}" for m in QI_MODELS for field in ("label", "p_yes", "truncated")],
            "ensemble_ja_label",
            "ensemble_ja_yes_votes",
            "ensemble_ja_unanimous",
        ),
        "Experiment 4: Qi et al.'s three classifiers on the Japanese text (P(YES), label, input "
        "truncated at 256 tokens) and their 2-of-3 ensemble.",
    ),
    "exp4_encoder_predictions": (
        ("tweet_id", "version", "model", "p_yes", "label"),
        "Experiment 4: fine-tuned DistilBERT, XLM-R, XLM-T and E5 + logistic regression on the 311 "
        "held-out posts (fold 1), Japanese and each translation.",
    ),
    "exp5_pairs": (
        ("pair_id", "tweet_id", "group_id", "translator", "fold", "gpt_flip", "gemini_flip"),
        "Experiment 5: one row per (post, translator). flip = 1 if the Japanese and English "
        "majority labels differ. group_id: posts sharing identical text; fold: CV fold.",
    ),
    "exp5_oof_scores": (
        ("pair_id", "provider", "model", "target", "score", "predicted_flip"),
        "Out-of-fold flip scores of the four models of 50_flip_prediction.py.",
    ),
    "exp5_qi_oof_scores": (
        ("pair_id", "provider", "variant", "score"),
        "Out-of-fold flip scores of the models of 51_flip_prediction_qi.py.",
    ),
}


def majority(labels: list[str]) -> str:
    return Counter(labels).most_common(1)[0][0]


def tweet_ids(root: Path) -> list[dict]:
    return [{"tweet_id": r["tweet_id"]} for r in read_csv(root / COHORT / "paired_posts.csv")]


def qi_test_ids(root: Path) -> list[dict]:
    """Every test-split ID: recovered if its post was collected, otherwise unavailable."""
    test_ids = [r["tweet_id"] for r in read_csv(root / "test_ids.csv")]
    recovered = {r["tweet_id"] for r in read_csv(root / "collected_posts_paired_v2.csv") if r["status"] == "extracted"}
    require(len(set(test_ids)) == len(test_ids), "Duplicate IDs in test_ids.csv")
    require(recovered <= set(test_ids), "Collected posts outside the test split")
    return [{"tweet_id": tid, "status": "recovered" if tid in recovered else "unavailable"} for tid in test_ids]


def exp1_judgments(root: Path) -> list[dict]:
    posts = read_csv(root / COHORT / "paired_posts.csv")
    votes = {(r["tweet_id"], r["translator"]): r for r in read_csv(root / COHORT / "robustness/paired_votes.csv")}
    rows = []
    for post in posts:
        tid = post["tweet_id"]
        labels: dict[str, dict[str, list[str]]] = {}

        # all three translator rows must carry the same japanese labels
        for version in VERSIONS:
            sources = [votes[tid, t] for t in config.TRANSLATORS] if version == "ja" else [votes[tid, version]]
            side = "ja" if version == "ja" else "en"
            gpt = [[s[f"{side}_gpt_run_{i}_label"] for i in (1, 2, 3)] for s in sources]
            gemini = [[s[f"{side}_gemini_label"]] for s in sources]
            require(all(g == gpt[0] for g in gpt) and all(g == gemini[0] for g in gemini), f"ja labels differ: {tid}")
            labels[version] = {"gpt": gpt[0], "gemini": gemini[0]}
            require(majority(gpt[0]) == post[f"gpt_{version}"], f"GPT majority differs: {tid} {version}")
            require(gemini[0][0] == post[f"gemini_{version}"], f"Gemini label differs: {tid} {version}")

        # one row per vote
        for version in VERSIONS:
            for judge in ("gpt", "gemini"):
                for run, label in enumerate(labels[version][judge], 1):
                    require(label in config.LABELS, f"Bad label: {tid}")
                    rows.append(dict(tweet_id=tid, version=version, judge=judge, run=run, label=label))
    return rows


def exp2_case_review(root: Path) -> list[dict]:
    return read_csv(root / "analysis/extended_case_review/coded_cases.csv")


def exp2_phrase_contexts(root: Path) -> list[dict]:
    rows = read_csv(root / PHRASE / "contexts.csv")
    require(len(rows) == 16, "Expected 16 phrase contexts")
    return rows


def exp2_phrase_variants(root: Path) -> list[dict]:
    return read_csv(root / PHRASE / "variants.csv")


def exp2_phrase_labels(root: Path) -> list[dict]:
    return read_csv(root / PHRASE / "run_labels.csv")


def exp2_followup_excluded_ids(root: Path) -> list[dict]:
    cohort = {r["tweet_id"] for r in read_csv(root / COHORT / "paired_posts.csv")}
    excluded = json.loads((root / FOLLOWUP / "manifest.json").read_text(encoding="utf-8-sig"))["excluded_ids"]
    return [{"tweet_id": tid} for tid in excluded if tid in cohort]


def exp2_word_swaps(root: Path) -> list[dict]:
    return json.loads((root / FOLLOWUP / "pairs.json").read_text(encoding="utf-8-sig"))


def exp2_followup_variants(root: Path) -> list[dict]:
    return read_csv(root / FOLLOWUP / "variants.csv")


def exp2_followup_votes(root: Path) -> list[dict]:
    rows = read_csv(root / FOLLOWUP / "condition_votes.csv")
    for row in rows:
        labels = row["votes"].split("/")
        require(len(labels) == 3 and set(labels) <= set(config.LABELS), f"Bad votes: {row['variant']}")
        require(majority(labels) == row["majority"], f"Majority differs: {row['variant']}")
    return rows


def exp3_assignment(root: Path) -> list[dict]:
    return read_csv(root / PROMPT / "assignment.csv")


def exp3_votes(root: Path) -> list[dict]:
    rows = read_csv(root / PROMPT / "reused_votes.csv")
    for batch in PROMPT_BATCHES:
        provider, instruction, repeat = batch.split("_")
        for row in read_csv(root / PROMPT / batch / "annotated_posts.csv"):
            require(row["annotation_status"] == "ok", f"Invalid label in {batch}")
            rows.append(
                dict(
                    tweet_id=row["tweet_id"],
                    system=row["system"],
                    text_language=row["text_language"],
                    provider=provider,
                    instruction=instruction,
                    repeat=repeat,
                    label=row["annotation_label"],
                    origin=batch,
                )
            )

    # one vote per post, text, provider, instruction and repeat
    keys = [(r["tweet_id"], r["text_language"], r["provider"], r["instruction"], r["repeat"]) for r in rows]
    n_posts = len({r["tweet_id"] for r in rows})
    require(len(keys) == len(set(keys)) == n_posts * 2 * 2 * 2 * 3, "Experiment 3 vote count")
    return rows


def exp4_qi_scores(root: Path) -> list[dict]:
    rows = read_csv(root / "posts_with_three_classifiers.csv")
    require(len(rows) == len({r["tweet_id"] for r in rows}), "Duplicate Qi score rows")
    return rows


def _zip_rows(path: Path) -> list[dict]:
    with zipfile.ZipFile(path) as archive:
        return list(csv.DictReader(io.TextIOWrapper(archive.open("holdout_predictions.csv"), encoding="utf-8-sig")))


def exp4_encoder_predictions(root: Path) -> list[dict]:
    distilmbert = read_csv(root / FOLLOWUP / "encoder_holdout.csv")
    rows = [
        dict(
            tweet_id=r["tweet_id"],
            version=r["language_or_system"],
            model="distilmbert",
            p_yes=r["p_yes"],
            label=r["label"],
        )
        for r in distilmbert
    ]

    # colab runs; their distilmbert labels must match the local run
    reference = {(r["tweet_id"], r["language_or_system"]): r["label"] for r in distilmbert}
    for model, archive in ENCODER_ZIPS:
        for r in _zip_rows(root / COLAB / archive):
            if "distilmbert" in r:
                require(r["distilmbert"] == reference[r["id"], r["version"]], f"DistilBERT label differs in {archive}")
            rows.append(
                dict(tweet_id=r["id"], version=r["version"], model=model, p_yes=r[f"{model}_p_yes"], label=r[model])
            )
    require(len(rows) == 4 * len(distilmbert), "Encoder prediction count")
    return rows


def exp5_pairs(root: Path) -> list[dict]:
    return read_csv(root / FLIP / "splits.csv")


def exp5_oof_scores(root: Path) -> list[dict]:
    return read_csv(root / FLIP / "oof_predictions.csv")


def exp5_qi_oof_scores(root: Path) -> list[dict]:
    return read_csv(root / FOLLOWUP / "new_oof.csv")


BUILDERS = {
    "tweet_ids": tweet_ids,
    "qi_test_ids": qi_test_ids,
    "exp1_judgments": exp1_judgments,
    "exp2_case_review": exp2_case_review,
    "exp2_phrase_contexts": exp2_phrase_contexts,
    "exp2_phrase_variants": exp2_phrase_variants,
    "exp2_phrase_labels": exp2_phrase_labels,
    "exp2_followup_excluded_ids": exp2_followup_excluded_ids,
    "exp2_word_swaps": exp2_word_swaps,
    "exp2_followup_variants": exp2_followup_variants,
    "exp2_followup_votes": exp2_followup_votes,
    "exp3_assignment": exp3_assignment,
    "exp3_votes": exp3_votes,
    "exp4_qi_scores": exp4_qi_scores,
    "exp4_encoder_predictions": exp4_encoder_predictions,
    "exp5_pairs": exp5_pairs,
    "exp5_oof_scores": exp5_oof_scores,
    "exp5_qi_oof_scores": exp5_qi_oof_scores,
}


def select(rows: list[dict], columns: tuple[str, ...], name: str) -> list[dict]:
    """Keep only the declared columns (all must exist in the source rows)."""
    require(bool(rows), f"{name}: no rows")
    missing = set(columns) - set(rows[0])
    require(not missing, f"{name}: source lacks {sorted(missing)}")
    return [{c: str(r[c]) for c in columns} for r in rows]


def check_table(name: str, columns: tuple[str, ...], rows: list[dict]) -> None:
    """Refuse a table with a denied column, free text outside SPAN_COLUMNS, or a long span."""
    denied = [c for c in columns if DENIED_COLUMN.search(c)]
    require(not denied, f"{name}: denied columns {denied}")
    for row in rows:
        require(list(row) == list(columns), f"{name}: unexpected columns")
        for column, value in row.items():
            if column in SPAN_COLUMNS:
                require(len(value) <= MAX_SPAN_CHARS, f"{name}.{column}: span longer than {MAX_SPAN_CHARS}")
            else:
                require(bool(SAFE_CELL.match(value)), f"{name}.{column}: free text {value[:20]!r}")


def readme(counts: dict[str, int]) -> str:
    lines = [
        "# Public data",
        "",
        "Written by `scripts/90_export_release.py`. No post text, translations, LLM reasons or raw",
        "responses. Labels are YES/NO. See the repository README for how each table is used.",
        "",
        "| File | Rows | Columns | Description |",
        "|---|---:|---|---|",
    ]
    for name, (columns, description) in SCHEMAS.items():
        lines.append(f"| `{name}.csv` | {counts[name]:,} | {', '.join(columns)} | {description} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    cli.setup_logging()

    # build and check every table before writing any
    tables = {}
    for name, (columns, _) in SCHEMAS.items():
        rows = select(BUILDERS[name](args.data_root), columns, name)
        check_table(name, columns, rows)
        tables[name] = rows

    # write the tables and the readme
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        (args.output_dir / f"{name}.csv").write_bytes(
            csv_bytes(rows, list(SCHEMAS[name][0]), bom=False, lineterminator="\n")
        )
        LOGGER.info("%s: %d rows", name, len(rows))
    counts = {name: len(rows) for name, rows in tables.items()}
    (args.output_dir / "README.md").write_bytes(readme(counts).encode("utf-8"))


if __name__ == "__main__":
    main()
