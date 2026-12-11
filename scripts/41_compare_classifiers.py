"""Experiment 4: compare the Japanese classifiers with the LLM judges, and DistilBERT's language flips.

Japanese comparison: for Qi et al.'s three classifiers, their 2-of-3 ensemble and (on the
holdout fold) the fine-tuned DistilBERT, agreement / macro-F1 / YES precision / YES recall
against the GPT 3-run majority and the Gemini label of the Japanese text, on all posts and on
fold 1.
Translation check: on fold 1, how often DistilBERT's label for an English translation differs
from its Japanese label, and how that overlaps with the judges' Japanese-to-English flips.
Encoder comparison (from the GPU result zips of scripts 42 and 43): per model and version, YES
count, macro-F1 against each judge, and label changes from the Japanese text.

Output: analysis/week_final/japanese_model_comparison.csv, encoder_translation_check.csv,
encoder_comparison.csv.
"""

from __future__ import annotations

import csv
import io
import logging
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from threadpoolctl import threadpool_limits

from ragebait import cli, config
from ragebait.io_utils import require

LOGGER = logging.getLogger("compare_classifiers")
FOLDER = "analysis/week_final"
JUDGES = ("gpt", "gemini")
HOLDOUT_FOLD = 1

# (model column, result zip) of the GPU runs; DistilBERT labels are carried in every zip.
ENCODER_RUNS = (
    ("distilmbert", "xlmr_four_block_results.zip"),
    ("xlmr", "xlmr_four_block_results.zip"),
    ("xlmt", "xlmt_four_block_results.zip"),
    ("e5", "e5_logistic_results.zip"),
)
VERSIONS = ("ja",) + config.TRANSLATORS


def read(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"tweet_id": str, "group_id": str}, keep_default_na=False)


def japanese_agreement(joined: pd.DataFrame, holdout: set[str], encoder: pd.DataFrame | None) -> list[dict]:
    """Agreement rows for every (subset, judge, classifier)."""
    rows = []
    for subset, frame in (("all", joined), (f"fold_{HOLDOUT_FOLD}", joined[joined.tweet_id.isin(holdout)])):
        frame = frame.copy()
        columns = {m: f"{m}_ja_label" for m in ("tohoku", "rinna", "line", "ensemble")}

        # the fine-tuned encoder only has holdout predictions
        if subset != "all" and encoder is not None:
            japanese = encoder[encoder.language_or_system == "ja"]
            require(set(japanese.tweet_id) == holdout, "Encoder predictions do not cover the holdout")
            frame = frame.merge(japanese[["tweet_id", "label"]], validate="one_to_one")
            columns["fine_tuned_distilmbert"] = "label"

        # agreement with each judge's japanese label
        for judge in JUDGES:
            y = frame[f"{judge}_ja"].eq("YES")
            for model, column in columns.items():
                predicted = frame[column].eq("YES")
                rows.append(
                    dict(
                        subset=subset,
                        n=len(y),
                        reference=judge,
                        model=model,
                        agreement=accuracy_score(y, predicted),
                        macro_f1=f1_score(y, predicted, average="macro"),
                        yes_precision=precision_score(y, predicted),
                        yes_recall=recall_score(y, predicted),
                    )
                )
    return rows


def translation_check(joined: pd.DataFrame, holdout: set[str], encoder: pd.DataFrame) -> list[dict]:
    """Per translator and judge: encoder flips, their direction and overlap with the judge's flips."""
    labels = encoder.pivot(index="tweet_id", columns="language_or_system", values="label")
    require(set(labels.index) == holdout and not labels.isna().any().any(), "Incomplete encoder predictions")
    frozen = joined.set_index("tweet_id").loc[labels.index]

    # encoder flips vs the judge's flips, per translator
    rows = []
    for system in config.TRANSLATORS:
        different = labels.ja.ne(labels[system])
        for judge in JUDGES:
            reference = frozen[f"{judge}_ja"].ne(frozen[f"{judge}_{system}"])
            rows.append(
                dict(
                    system=system,
                    reference=judge,
                    posts=len(labels),
                    encoder_flips=int(different.sum()),
                    yes_to_no=int((different & labels.ja.eq("YES")).sum()),
                    no_to_yes=int((different & labels.ja.eq("NO")).sum()),
                    reference_flips=int(reference.sum()),
                    shared_flips=int((different & reference).sum()),
                    flip_f1=f1_score(reference, different, zero_division=0),
                    same_direction=int((different & reference & labels.ja.eq(frozen[f"{judge}_ja"])).sum()),
                )
            )
    return rows


def zip_predictions(path: Path) -> dict[tuple[str, str], dict]:
    """{(id, version): row} of a result zip's holdout_predictions.csv."""
    with zipfile.ZipFile(path) as archive, archive.open("holdout_predictions.csv") as stream:
        rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")))
    return {(r["id"], r["version"]): r for r in rows}


def encoder_comparison(colab: Path) -> list[dict]:
    """YES counts, macro-F1 against each judge, and flips from Japanese, per encoder and version."""
    rows = []
    for model, archive in ENCODER_RUNS:
        predictions = zip_predictions(colab / archive)
        ids = sorted({tid for tid, _ in predictions})
        for version in VERSIONS:
            part = [predictions[tid, version] for tid in ids]
            predicted = [r[model] == "YES" for r in part]
            changed = [predictions[tid, "ja"][model] != predictions[tid, version][model] for tid in ids]
            japanese_yes = [predictions[tid, "ja"][model] == "YES" for tid in ids]
            rows.append(
                dict(
                    model=model,
                    version=version,
                    n=len(part),
                    yes=sum(predicted),
                    **{
                        f"{judge}_macro_f1": f1_score(
                            [r[judge] == "YES" for r in part],
                            predicted,
                            labels=[False, True],
                            average="macro",
                            zero_division=0,
                        )
                        for judge in JUDGES
                    },
                    flips_from_ja=sum(changed),
                    yes_to_no=sum(c and y for c, y in zip(changed, japanese_yes)),
                    no_to_yes=sum(c and not y for c, y in zip(changed, japanese_yes)),
                )
            )
    return rows


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    args = parser.parse_args()
    cli.setup_logging()
    output_root = cli.resolve_output_root(args, {})

    # cohort and qi scores
    pairs = read(args.data_root / "analysis/ml_flip_prediction/dataset.csv")
    posts = read(args.data_root / "analysis/three_translators/paired_posts.csv")
    qi = read(args.data_root / "posts_with_three_classifiers.csv")
    require(
        posts.tweet_id.is_unique and qi.tweet_id.is_unique and set(posts.tweet_id) == set(qi.tweet_id),
        "Qi scores do not cover the cohort",
    )

    # join qi scores; texts must match
    joined = posts.merge(qi, on="tweet_id", validate="one_to_one", suffixes=("", "_qi"))
    require(bool(joined.original_ja.eq(joined.original_ja_qi).all()), "Qi input text differs")

    # holdout fold and encoder predictions (if present)
    holdout = set(pairs.loc[pairs.fold == HOLDOUT_FOLD, "tweet_id"])
    encoder_path = args.data_root / FOLDER / "encoder_holdout.csv"
    encoder = read(encoder_path) if encoder_path.exists() else None

    destination = output_root / FOLDER
    destination.mkdir(parents=True, exist_ok=True)

    # write each table whose inputs exist
    with threadpool_limits(limits=2):
        agreement = japanese_agreement(joined, holdout, encoder)
        pd.DataFrame(agreement).to_csv(destination / "japanese_model_comparison.csv", index=False)
        if encoder is not None:
            pd.DataFrame(translation_check(joined, holdout, encoder)).to_csv(
                destination / "encoder_translation_check.csv", index=False
            )
        colab = args.data_root / FOLDER / "colab"
        if all((colab / archive).exists() for _, archive in ENCODER_RUNS):
            pd.DataFrame(encoder_comparison(colab)).to_csv(destination / "encoder_comparison.csv", index=False)
    LOGGER.info("\n%s", pd.DataFrame(agreement).query("subset != 'all'").to_string(index=False))


if __name__ == "__main__":
    main()
