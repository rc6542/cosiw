"""Paper figures (flip overlap, classifier label changes), drawn from label tables.

Used by scripts/60_paper_figures.py (private data) and scripts/91_reproduce_from_public.py.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ragebait import config

LOGGER = logging.getLogger("figures")
BLUE, ORANGE = "#1f77b4", "#ff7f0e"

# (bar label, label column); order of the bars in the classifier figure
CLASSIFIER_BARS = [
    ("GPT", "gpt"),
    ("Gemini", "gemini"),
    ("E5 + logistic regression", "e5"),
    ("XLM-R", "xlmr"),
    ("Multilingual DistilBERT", "distilmbert"),
    ("XLM-T", "xlmt"),
]


def setup_style() -> None:
    """Non-interactive backend and the fonts used in the paper."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 9,
            "savefig.facecolor": "white",
        }
    )


def canvas(title: str, names: list[str], xmax: int):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, ax = plt.subplots(figsize=(7, 3.6))
    fig.subplots_adjust(left=0.235, right=0.985, top=0.77, bottom=0.155)
    fig.suptitle(title, y=0.965, fontsize=12)
    ax.set(
        yticks=np.arange(len(names)),
        yticklabels=names,
        xlim=(0, xmax),
        ylim=(len(names) - 0.5, -0.5),
        xlabel="Number of tweets",
    )
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines[["right", "top"]].set_visible(False)
    return fig, ax


def annotate(ax, n: int, y: float, total: int) -> None:
    ax.annotate(
        f"{n} ({100 * n / total:.1f}%)", (n, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.6
    )


def save(fig, ax, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.89),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.savefig(path, dpi=300)
    plt.close(fig)


def overlap_figure(posts: pd.DataFrame, path: Path) -> None:
    """Posts whose label differs from Japanese under exactly 1, 2 or 3 translators, per judge.

    Args:
        posts: one row per post with columns ``<judge>_<version>`` for judge in (gpt, gemini) and
            version in (ja, grok, nmt, tllm): the GPT majority / Gemini label.
    """
    fig, ax = canvas(
        "Translation overlap among tweets that flipped",
        ["Exactly one translator", "Exactly two translators", "All three translators"],
        208,
    )
    for j, (judge, title, color) in enumerate([("gpt", "GPT", BLUE), ("gemini", "Gemini", ORANGE)]):
        k = sum(posts[f"{judge}_{t}"].ne(posts[f"{judge}_ja"]).astype(int) for t in config.TRANSLATORS)
        counts = [int((k == i).sum()) for i in (1, 2, 3)]
        y = np.arange(3) + (j - 0.5) * 0.34
        ax.barh(y, counts, height=0.30, color=color, label=title)
        for n, row in zip(counts, y):
            annotate(ax, n, row, sum(counts))
        LOGGER.info("%s flips under 1/2/3 translators: %s", title, counts)
    save(fig, ax, path)


def classifier_figure(labels: dict[str, pd.DataFrame], path: Path) -> None:
    """Japanese -> Grok label changes of each judge and classifier on the held-out posts.

    Args:
        labels: per CLASSIFIER_BARS column, a table indexed by post with columns ``ja`` and ``grok``
            (YES/NO labels), shape (n_holdout, >= 2).
    """
    fig, ax = canvas("Label changes on Japanese and Grok-translated tweets", [b[0] for b in CLASSIFIER_BARS], 103)
    yes_to_no, no_to_yes = [], []
    for title, column in CLASSIFIER_BARS:
        table = labels[column]
        yes_to_no.append(int(((table.ja == "YES") & (table.grok == "NO")).sum()))
        no_to_yes.append(int(((table.ja == "NO") & (table.grok == "YES")).sum()))
        LOGGER.info("%s: %d YES->NO, %d NO->YES of %d", title, yes_to_no[-1], no_to_yes[-1], len(table))

    # stacked bars with totals
    ax.barh(range(len(CLASSIFIER_BARS)), yes_to_no, height=0.62, color=BLUE, label="YES to NO")
    ax.barh(range(len(CLASSIFIER_BARS)), no_to_yes, left=yes_to_no, height=0.62, color=ORANGE, label="NO to YES")
    total = len(labels[CLASSIFIER_BARS[-1][1]])
    for y, n in enumerate(np.add(yes_to_no, no_to_yes)):
        annotate(ax, n, y, total)
    save(fig, ax, path)
