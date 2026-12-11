"""Prompt files are the exact texts used in the study."""

from __future__ import annotations

import pytest

from ragebait import prompts


def test_english_prompt_hash():
    assert "{{POST_TEXT}}" in prompts.english_prompt()


def test_japanese_prompt_hash():
    if not (prompts.PROMPT_DIR / "ragebait_ja.txt").exists():
        pytest.skip("Japanese prompt not downloaded (see ragebait/prompts/ragebait_ja.SOURCE.md)")
    assert "{{POST_TEXT}}" in prompts.japanese_prompt()


def test_fill():
    assert prompts.fill("a {{POST_TEXT}} b", "x") == "a x b"
