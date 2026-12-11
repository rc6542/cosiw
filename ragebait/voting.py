"""Majority voting over repeated LLM runs and per-post flip classification."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from ragebait.io_utils import require

LABELS = {"YES", "NO"}


def majority_label(labels: Sequence[str], n_required: int = 3) -> str:
    """YES if at least 2 of 3 valid labels are YES; empty string unless all runs are valid."""
    if len(labels) != n_required:
        return ""
    return "YES" if labels.count("YES") >= 2 else "NO"


def run_agreement(labels: Sequence[str], n_required: int = 3) -> str:
    """'3/3' when all runs agree, '2/3' for a split, '' when a run is missing."""
    if len(labels) != n_required:
        return ""
    return "3/3" if len(set(labels)) == 1 else "2/3"


def vote_summary(labels: Sequence[str]) -> dict:
    """Majority, YES count and unanimity for exactly three valid labels."""
    require(len(labels) == 3 and set(labels) <= LABELS, "Three valid GPT labels required")
    yes = list(labels).count("YES")
    return {
        "majority": "YES" if yes >= 2 else "NO",
        "yes_votes": yes,
        "unanimous": yes in (0, 3),
        "agreement": "3/3" if yes in (0, 3) else "2/3",
    }


def classify_pair(ja_votes: Sequence[str], en_votes: Sequence[str], ja_gemini: str, en_gemini: str) -> dict:
    """Flip indicators for one post and one translation under the five evidence criteria.

    Args:
        ja_votes: three GPT labels for the Japanese text.
        en_votes: three GPT labels for the English translation.
        ja_gemini, en_gemini: single Gemini labels for the two texts.

    Returns:
        Booleans for ``gpt_majority``, ``gpt_unanimous``, ``gpt_unanimous_gemini_same``,
        ``gpt_gemini_same`` and ``gemini``, plus the flip directions.
    """
    require(ja_gemini in LABELS and en_gemini in LABELS, "Valid Gemini labels required")
    ja, en = vote_summary(ja_votes), vote_summary(en_votes)
    changed = ja["majority"] != en["majority"]
    gemini_changed = ja_gemini != en_gemini
    same_direction = changed and gemini_changed and ja["majority"] == ja_gemini
    unanimous = changed and ja["unanimous"] and en["unanimous"]
    return {
        "gpt_majority": changed,
        "gpt_unanimous": unanimous,
        "gpt_unanimous_gemini_same": unanimous and same_direction,
        "gpt_gemini_same": same_direction,
        "gemini": gemini_changed,
        "gpt_direction": f"{ja['majority']}_to_{en['majority']}" if changed else "UNCHANGED",
        "gemini_direction": f"{ja_gemini}_to_{en_gemini}" if gemini_changed else "UNCHANGED",
        "both_evaluators_flip": changed and gemini_changed,
        "opposite_direction_flips": changed and gemini_changed and not same_direction,
    }


# (Japanese GPT votes, English GPT votes, Japanese Gemini, English Gemini) -> expected flags for
# gpt_majority, gpt_unanimous, gpt_unanimous_gemini_same, gpt_gemini_same, gemini.
KNOWN_CASES = [
    (["YES"] * 3, ["NO"] * 3, "YES", "NO", (True, True, True, True, True)),
    (["YES", "YES", "NO"], ["NO", "NO", "YES"], "YES", "NO", (True, False, False, True, True)),
    (["YES"] * 3, ["NO"] * 3, "NO", "YES", (True, True, False, False, True)),
    (["YES"] * 3, ["YES", "YES", "NO"], "YES", "NO", (False, False, False, False, True)),
    (["NO"] * 3, ["YES"] * 3, "NO", "YES", (True, True, True, True, True)),
]
CRITERIA = ("gpt_majority", "gpt_unanimous", "gpt_unanimous_gemini_same", "gpt_gemini_same", "gemini")


def check_known_cases() -> None:
    """Fail loudly if classify_pair mislabels a known case or accepts a missing label."""
    for ja, en, ja_gemini, en_gemini, expected in KNOWN_CASES:
        result = classify_pair(ja, en, ja_gemini, en_gemini)
        require(tuple(result[c] for c in CRITERIA) == expected, "Known-case classification failed")
    try:
        vote_summary(["YES", "NO", ""])
    except ValueError:
        return
    raise ValueError("Invalid label was silently accepted")


def count_instruction_flips(posts: list[dict]) -> Counter:
    """Flip counts for a set of paired-result rows."""
    counts: Counter = Counter()
    for post in posts:
        flip_ja = post["ja_ja"] != post["en_ja"]
        flip_en = post["ja_en"] != post["en_en"]
        counts["posts"] += 1
        counts["ja"] += flip_ja
        counts["en"] += flip_en
        counts["removed"] += flip_ja and not flip_en
        counts["introduced"] += flip_en and not flip_ja
        counts["both"] += flip_en and flip_ja
        counts["neither"] += not flip_en and not flip_ja
        for lang in ("ja", "en"):
            counts[f"{lang}_text_changed"] += post[f"{lang}_ja"] != post[f"{lang}_en"]
    return counts
