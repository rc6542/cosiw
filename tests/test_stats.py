"""Statistics helpers and the paired translator comparison."""

from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import load_script

from ragebait.stats import (
    benjamini_hochberg,
    exact_mcnemar_p,
    exact_mcnemar_p_comb,
    flip_statistics,
    paired_bootstrap_means,
    wilson_interval,
)
from ragebait.voting import check_known_cases, majority_label


def test_direction_denominators():
    s = flip_statistics(["YES", "NO", "NO", "NO"], ["NO", "YES", "NO", "NO"])
    assert s["YES_to_NO_all_posts"] == 0.25
    assert s["YES_to_NO_conditional_on_original_YES"] == 1
    assert s["NO_to_YES_conditional_on_original_NO"] == pytest.approx(1 / 3)


def test_wilson_boundary():
    low, high = wilson_interval(0, 100)
    assert low == pytest.approx(0) and 0 < high < 0.05


@pytest.mark.parametrize("a,b", [(0, 0), (1, 1), (3, 10), (111, 117)])
def test_mcnemar_variants_agree(a, b):
    assert exact_mcnemar_p(a, b) == pytest.approx(exact_mcnemar_p_comb(a, b))


def test_benjamini_hochberg_monotone():
    q = benjamini_hochberg([0.01, 0.04, 0.03, 0.5])
    assert list(q) == pytest.approx([0.04, 4 / 75, 4 / 75, 0.5])


def test_bootstrap_is_seeded():
    differences = np.array([1, 0, -1, 0, 1])
    assert list(paired_bootstrap_means(differences, 7, 200)) == list(paired_bootstrap_means(differences, 7, 200))


def test_paired_discordance_and_zero_flips():
    compare = load_script("11_compare_translators")
    d = compare.paired_flip_test(
        ["YES", "YES", "NO", "NO"], ["NO", "YES", "NO", "YES"], ["YES", "NO", "NO", "YES"], seed=1, n_resamples=100
    )
    assert [d[k] for k in ("both", "neither", "only_a", "only_b")] == [1, 1, 1, 1]
    assert d["difference"] == 0 and d["p"] == 1
    d = compare.paired_flip_test(["YES", "NO"], ["YES", "NO"], ["YES", "NO"], seed=1, n_resamples=100)
    assert d["p"] == 1 and list(d["interval"]) == [0, 0]


def test_voting_rules():
    check_known_cases()
    assert majority_label(["YES", "YES", "NO"]) == "YES" and majority_label(["YES", "NO", "NO"]) == "NO"
    assert not math.isnan(exact_mcnemar_p(5, 0))
