"""Load the two classification prompts and verify them by SHA-256.

* ``prompts/ragebait_ja.txt``: Qi et al.'s released Japanese prompt. It is not redistributed
  with this repository; download it as described in ``prompts/ragebait_ja.SOURCE.md``.
* ``prompts/ragebait_en.txt``: the English translation used in Experiment 3.

Both prompts end with the placeholder ``{{POST_TEXT}}``, replaced by the post text.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent
PLACEHOLDER = "{{POST_TEXT}}"

JA_PROMPT_URL = "https://github.com/ZhiyangQi/japanese-x-ragebait/blob/main/prompts/ragebait_annotation_ja.txt"
JA_PROMPT_BLOB_SHA = "11881af7280979656cd16c605296ca7a38063e0d"
JA_PROMPT_SHA256 = "b7850204915f4b0cceb8fa7489c59ff685cd1c0f70c791f14751a0eaccb0e345"  # LF line endings
EN_PROMPT_SHA256 = "f07990e740ea55268cb599789c8c2072297045566d7ef8a2ea8312b0180865f1"  # no trailing newline


def _load(name: str, expected_sha256: str, hint: str) -> str:
    path = PROMPT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. {hint}")
    text = path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    actual = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"{path} has SHA-256 {actual}, expected {expected_sha256}. {hint}")
    return text


def japanese_prompt() -> str:
    """Qi et al.'s Japanese annotation prompt, exactly as used in every experiment."""
    return _load("ragebait_ja.txt", JA_PROMPT_SHA256, "See prompts/ragebait_ja.SOURCE.md.")


def english_prompt() -> str:
    """English translation of the Japanese prompt (Experiment 3)."""
    return _load(
        "ragebait_en.txt", EN_PROMPT_SHA256, "Restore it from the repository; do not re-save it with a newline."
    )


def fill(prompt: str, post_text: str) -> str:
    """Insert one post into a prompt template."""
    return prompt.replace(PLACEHOLDER, post_text)
