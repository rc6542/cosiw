"""Paper tables computed from label and score tables (no text needed).

Shared by the private pipeline (scripts 11, 31, 52) and scripts/91_reproduce_from_public.py, so
both compute every number with the same code.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from ragebait import config
from ragebait.io_utils import require
from ragebait.stats import benjamini_hochberg, bootstrap_ap_gain, flip_statistics, paired_flip_test


def three_translator_tables(rows: list[dict], seed: int, n_resamples: int) -> tuple[list[dict], list[dict]]:
    """Flip rates per (judge, translator) and the six paired translator tests (paper's translator table).

    Args:
        rows: one per post with ``<judge>_<version>`` labels for judge in (gpt, gemini) and version
            in (ja, grok, nmt, tllm).
    """
    rates, tests = [], []
    for judge in ("gpt", "gemini"):
        reference = [r[judge + "_ja"] for r in rows]
        for system in config.TRANSLATORS:
            rates.append(
                {
                    "evaluator": judge,
                    "translator": system,
                    **flip_statistics(reference, [r[judge + "_" + system] for r in rows]),
                }
            )

        # paired test for each translator pair
        for a, b in itertools.combinations(config.TRANSLATORS, 2):
            test = paired_flip_test(
                reference, [r[judge + "_" + a] for r in rows], [r[judge + "_" + b] for r in rows], seed, n_resamples
            )
            tests.append(
                {
                    "evaluator": judge,
                    "a": a,
                    "b": b,
                    "n": len(reference),
                    "a_only_flips": test["only_a"],
                    "b_only_flips": test["only_b"],
                    "both_flip": test["both"],
                    "neither_flip": test["neither"],
                    "english_label_disagreements": test["only_a"] + test["only_b"],
                    "difference_b_minus_a": float(test["difference"]),
                    "bootstrap95_low": float(test["interval"][0]),
                    "bootstrap95_high": float(test["interval"][1]),
                    "exact_mcnemar_p": float(test["p"]),
                }
            )

    # bh correction over the six tests
    for test, q in zip(tests, benjamini_hochberg([t["exact_mcnemar_p"] for t in tests])):
        test["bh_q_six_comparisons"] = float(q)
    return rates, tests


def prompt_language_scopes(posts: list[dict], assignment: dict[str, dict]) -> list[tuple[str, list[dict]]]:
    """Experiment 3 scopes: all posts, per translator, pilot and extension (paper's prompt-language table)."""
    return [
        ("all", posts),
        *[(s, [p for p in posts if p["system"] == s]) for s in config.TRANSLATORS],
        *[
            (s, [p for p in posts if assignment[p["tweet_id"]]["pilot"] == flag])
            for s, flag in (("pilot", "1"), ("extension", "0"))
        ],
    ]


def ap_gain_summary(scores: pd.DataFrame, data: pd.DataFrame, baseline: str, seed: int, resamples: int) -> dict:
    """AP of style + Qi scores vs a baseline, with a paired source-post bootstrap interval.

    Args:
        scores: out-of-fold scores, columns pair_id, provider, variant, score.
        data: one row per pair, columns pair_id, tweet_id, gpt_flip, gemini_flip.
        baseline: "style" (the saved style-only model) or "constant".
    """
    from sklearn.metrics import average_precision_score

    ids, group, counts = np.unique(data.tweet_id, return_inverse=True, return_counts=True)
    require(bool(np.all(counts == 3)) and data.pair_id.is_unique, "Bad splits")

    out = {}
    for judge in ("gpt", "gemini"):
        y = data[f"{judge}_flip"].to_numpy()
        model = scores[scores.provider == judge].pivot(index="pair_id", columns="variant", values="score")
        model = model.loc[data.pair_id]
        high = model.style_and_qi.to_numpy()
        low = np.zeros(len(y)) if baseline == "constant" else model.prior_style.to_numpy()
        high_ap, low_ap = average_precision_score(y, high), average_precision_score(y, low)
        differences = bootstrap_ap_gain(y, high, low, group, len(ids), seed, resamples)
        out[judge] = {
            baseline: float(low_ap),
            "augmented": float(high_ap),
            "difference": float(high_ap - low_ap),
            "interval": np.quantile(differences, [0.025, 0.975]).tolist(),
        }
    return out
