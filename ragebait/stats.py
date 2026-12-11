"""Statistical helpers: Wilson intervals, exact McNemar tests, BH adjustment, paired bootstrap.

Several functions keep a fixed operation order and random draw pattern on purpose: changing
either changes the saved floats.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest

Z_95 = 1.959963984540054  # two-sided 95% normal quantile
BOOTSTRAP_BLOCKS = 50  # 50 blocks x 100 resamples = 5,000 bootstrap replicates
BOOTSTRAP_BLOCK_SIZE = 100


def wilson_interval(successes: int, n: int, z: float = Z_95) -> list[float | None]:
    """Wilson score interval for a binomial proportion.

    Returns:
        ``[low, high]``, or ``[None, None]`` when ``n == 0``.
    """
    if not n:
        return [None, None]
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [centre - half_width, centre + half_width]


def exact_mcnemar_p(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value via ``scipy.stats.binomtest`` (Experiment 1).

    Args:
        only_a: discordant pairs favouring A (e.g. posts that flip only under A).
        only_b: discordant pairs favouring B.

    Returns:
        ``binomtest(only_b, only_a + only_b).pvalue``, or 1.0 with no discordant pairs.
    """
    discordant = only_a + only_b
    return binomtest(only_b, discordant).pvalue if discordant else 1.0


def exact_mcnemar_p_comb(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the binomial tail sum (Experiments 2-3).

    Mathematically equal to :func:`exact_mcnemar_p`, but computed with integer arithmetic,
    so stored floats can differ in the last bits. Each experiment keeps its original variant.
    """
    n = only_a + only_b
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted q-values, in the input order.

    Args:
        p_values: shape (m,).

    Returns:
        Array of shape (m,), capped at 1.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m)
    q[order] = np.minimum(1, np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1])
    return q


def paired_bootstrap_means(
    differences: np.ndarray, seed: int, n_resamples: int = BOOTSTRAP_BLOCKS * BOOTSTRAP_BLOCK_SIZE
) -> np.ndarray:
    """Bootstrap the mean of per-post paired differences.

    A fresh ``default_rng(seed)`` is created on every call, and resamples are drawn in
    blocks of 100 (shape (100, n) each). Drawing all 5,000 at once gives different numbers.

    Args:
        differences: shape (n_posts,), integer or float per-post differences.
        seed: NumPy seed.
        n_resamples: total resamples; must be a multiple of 100 (paper: 5,000).

    Returns:
        Array of shape (n_resamples,) with the resampled means.
    """
    if n_resamples % BOOTSTRAP_BLOCK_SIZE:
        raise ValueError(f"n_resamples must be a multiple of {BOOTSTRAP_BLOCK_SIZE}")
    rng = np.random.default_rng(seed)
    n = len(differences)
    return np.concatenate(
        [
            differences[rng.integers(0, n, size=(BOOTSTRAP_BLOCK_SIZE, n))].mean(axis=1)
            for _ in range(n_resamples // BOOTSTRAP_BLOCK_SIZE)
        ]
    )


def flip_statistics(original: Sequence[str], translated: Sequence[str]) -> dict:
    """Counts and rates of Japanese->English label changes for one translator.

    Args:
        original: Japanese YES/NO labels, length n.
        translated: English YES/NO labels for the same posts, length n.

    Returns:
        Dictionary with transition counts, flip rate, its Wilson interval and directional rates.
    """
    assert len(original) == len(translated) > 0
    transitions = Counter(zip(original, translated))
    n = len(original)
    no_to_yes = transitions["NO", "YES"]
    yes_to_no = transitions["YES", "NO"]
    flips = no_to_yes + yes_to_no
    original_yes = sum(label == "YES" for label in original)
    original_no = n - original_yes
    return {
        "n": n,
        "original_yes": original_yes,
        "translated_yes": sum(label == "YES" for label in translated),
        "YES_to_NO": yes_to_no,
        "NO_to_YES": no_to_yes,
        "YES_to_YES": transitions["YES", "YES"],
        "NO_to_NO": transitions["NO", "NO"],
        "flips": flips,
        "flip_rate": flips / n,
        "flip_rate_wilson95": wilson_interval(flips, n),
        "YES_to_NO_all_posts": yes_to_no / n,
        "NO_to_YES_all_posts": no_to_yes / n,
        "YES_to_NO_conditional_on_original_YES": yes_to_no / original_yes if original_yes else None,
        "NO_to_YES_conditional_on_original_NO": no_to_yes / original_no if original_no else None,
        "net_positive_change": (no_to_yes - yes_to_no) / n,
    }


def paired_flip_test(reference, labels_a, labels_b, seed: int, n_resamples: int) -> dict:
    """Compare two translators' per-post flip indicators against a shared reference.

    Args:
        reference: Japanese YES/NO labels, length n_posts.
        labels_a, labels_b: English labels from translators A and B, same order.
        seed: bootstrap seed (a fresh generator per call).
        n_resamples: bootstrap resamples (multiple of 100).

    Returns:
        Discordant counts, mean difference (B minus A), 95% percentile interval, exact McNemar p.
    """
    flips_a = np.array(labels_a) != np.array(reference)
    flips_b = np.array(labels_b) != np.array(reference)
    difference = flips_b.astype(int) - flips_a.astype(int)  # shape (n_posts,)
    only_a, only_b = int((flips_a & ~flips_b).sum()), int((flips_b & ~flips_a).sum())
    resampled = paired_bootstrap_means(difference, seed, n_resamples)
    return {
        "only_a": only_a,
        "only_b": only_b,
        "both": int((flips_a & flips_b).sum()),
        "neither": int((~flips_a & ~flips_b).sum()),
        "difference": difference.mean(),
        "interval": np.quantile(resampled, [0.025, 0.975]),
        "p": exact_mcnemar_p(only_a, only_b),
        "label_disagreements": int((np.array(labels_a) != np.array(labels_b)).sum()),
    }


def bootstrap_ap_gain(
    y: np.ndarray, high: np.ndarray, low: np.ndarray, group: np.ndarray, n_groups: int, seed: int, resamples: int
) -> list[float]:
    """AP(high) - AP(low) under ``resamples`` cluster-bootstrap weightings.

    Args:
        y, high, low: shape (n_pairs,): targets and the two models' scores.
        group: shape (n_pairs,): index of each pair's source post in [0, n_groups).
    """
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(resamples):
        weights = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)[group]
        differences.append(
            average_precision_score(y, high, sample_weight=weights)
            - average_precision_score(y, low, sample_weight=weights)
        )
    return differences
