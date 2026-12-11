"""Experiment 4: build the private train/test inputs for the Colab encoder runs (scripts 42, 43).

train.csv: posts outside the holdout fold: id, Japanese text, GPT Japanese majority label.
test.csv:  holdout posts x {ja, grok, nmt, tllm}: text, GPT and Gemini labels, the fine-tuned
           DistilBERT label, and (Japanese rows only) Qi et al.'s classifier labels.
Both contain tweet text: keep the zip private.

Output: analysis/week_final/colab/private_inputs.zip (UTF-8 CSVs without BOM, CRLF rows).
"""

from __future__ import annotations

import logging
import zipfile

from ragebait import cli, config
from ragebait.io_utils import csv_bytes, read_csv, require, sha256_file

LOGGER = logging.getLogger("build_colab_inputs")
DESTINATION = "analysis/week_final/colab/private_inputs.zip"
QI_MODELS = ("tohoku", "rinna", "line", "ensemble")
VERSIONS = ("ja",) + config.TRANSLATORS


def build(data_root, holdout_fold: int) -> tuple[list[dict], list[dict]]:
    # posts, folds, qi labels and encoder predictions
    posts = read_csv(data_root / "analysis/three_translators/paired_posts.csv")
    folds: dict[str, str] = {}
    for row in read_csv(data_root / "analysis/ml_flip_prediction/splits.csv"):
        require(folds.setdefault(row["tweet_id"], row["fold"]) == row["fold"], "A post spans folds")
    qi = {r["tweet_id"]: r for r in read_csv(data_root / "posts_with_three_classifiers.csv")}
    encoder = {
        (r["tweet_id"], r["language_or_system"]): r["label"]
        for r in read_csv(data_root / "analysis/week_final/encoder_holdout.csv")
    }

    # train on the other folds (japanese only); test on the holdout in every version
    train, test = [], []
    for post in posts:
        tid = post["tweet_id"]
        if folds[tid] != str(holdout_fold):
            train.append(dict(id=tid, text=post["original_ja"], label=post["gpt_ja"]))
            continue
        require(qi[tid]["original_ja"] == post["original_ja"], f"Qi input text differs: {tid}")
        for version in VERSIONS:
            test.append(
                dict(
                    id=tid,
                    version=version,
                    text=post["original_ja" if version == "ja" else f"{version}_translation"],
                    gpt=post[f"gpt_{version}"],
                    gemini=post[f"gemini_{version}"],
                    distilmbert=encoder[tid, version],
                    **{m: qi[tid][f"{m}_ja_label"] if version == "ja" else "" for m in QI_MODELS},
                )
            )
    require({r["id"] for r in train}.isdisjoint(r["id"] for r in test), "Train and test overlap")
    return train, test


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("--holdout-fold", type=int, default=1)
    args = parser.parse_args()
    cli.setup_logging()
    output_root = cli.resolve_output_root(args, {"holdout_fold": 1})
    train, test = build(args.data_root, args.holdout_fold)
    destination = output_root / DESTINATION
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, rows in (("train.csv", train), ("test.csv", test)):
            archive.writestr(name, csv_bytes(rows, list(rows[0]), bom=False))

    # the zip hash includes file timestamps; scripts 42/43 check the CSV contents instead
    LOGGER.info("%d training posts, %d test rows; zip SHA-256 %s", len(train), len(test), sha256_file(destination))


if __name__ == "__main__":
    main()
