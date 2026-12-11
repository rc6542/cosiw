"""Paper figures: flip overlap (fig:eval-overlap) and classifier label changes (fig:eval-classifiers).

evaluation_overlap.png: per judge, the posts whose majority label differs between Japanese and
    the English translation under exactly 1, 2 or 3 translators (percent of posts with >= 1 flip).
evaluation_classifiers.png: on the 311 held-out posts, Japanese -> Grok label changes of each
    judge and classifier, split into YES->NO and NO->YES (percent of 311).

Drawing code: ragebait/figures.py. This script reads the private study data.
"""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from ragebait import cli, config, figures

COLAB = "analysis/week_final/colab"

# label column -> result zip holding it (GPT, Gemini and DistilBERT labels are in every zip)
ARCHIVES = {
    "gpt": "xlmt_four_block",
    "gemini": "xlmt_four_block",
    "e5": "e5_logistic",
    "xlmr": "xlmr_four_block",
    "distilmbert": "xlmt_four_block",
    "xlmt": "xlmt_four_block",
}


def holdout_labels(colab: Path) -> dict[str, pd.DataFrame]:
    """Per label column: table indexed by post id with one column per version."""
    labels = {}
    for column, archive in ARCHIVES.items():
        with ZipFile(colab / f"{archive}_results.zip") as z:
            labels[column] = pd.read_csv(z.open("holdout_predictions.csv")).pivot(
                index="id", columns="version", values=column
            )
    return labels


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=config.PROJECT_ROOT / "paper/figures")
    args = parser.parse_args()
    cli.setup_logging()
    figures.setup_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures.overlap_figure(
        pd.read_csv(args.data_root / "analysis/three_translators/paired_posts.csv"),
        args.output_dir / "evaluation_overlap.png",
    )
    figures.classifier_figure(holdout_labels(args.data_root / COLAB), args.output_dir / "evaluation_classifiers.png")


if __name__ == "__main__":
    main()
