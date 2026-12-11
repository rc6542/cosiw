"""Surface style features of a post (moved from the style pilot's analyze_styles.py).

All features are computed on ``clean(text)``: HTML entities unescaped, NFC-normalized, a line
break after ``http(s)://`` repaired, whitespace collapsed.
"""

from __future__ import annotations

import html
import unicodedata

import emoji
import regex

URL = regex.compile(r"(?i)\b(?:https?://|www\.|pic\.twitter\.com/)\S+")
HASHTAG = regex.compile(r"(?<![\p{L}\p{N}_])(?:#|＃)[\p{L}\p{N}_]+")
MENTION = regex.compile(r"(?<![\p{L}\p{N}_])(?:@|＠)[A-Za-z0-9_]{1,15}(?![A-Za-z0-9_])")
FEATURES = [
    "chars",
    "chars_no_url",
    "punct_per100",
    "has_exclamation",
    "has_question",
    "has_emoji",
    "has_hashtag",
    "has_mention",
    "has_link",
]


def clean(text: str) -> str:
    """Normalize a post's text (see module docstring)."""
    text = unicodedata.normalize("NFC", html.unescape(str(text)))

    # browser-extracted links put a line break after the scheme; repair only that boundary
    text = regex.sub(r"(?i)(https?://)\s+(?=[A-Za-z0-9])", r"\1", text)
    return regex.sub(r"\s+", " ", text).strip()


def style_features(text: str) -> dict[str, float | int]:
    """The nine FEATURES of one text.

    chars / chars_no_url: length with and without URL spans; punct_per100: Unicode punctuation
    per 100 non-URL characters, after removing hashtags, mentions and emoji (so keycap '#' is not
    punctuation); has_*: presence of !/！, ?/？, emoji, hashtag, mention or URL.
    """
    text = clean(text)
    no_url = regex.sub(r"\s+", " ", URL.sub("", text)).strip()
    body = MENTION.sub("", HASHTAG.sub("", no_url))
    prose = emoji.replace_emoji(body, replace="")
    punctuation = sum(unicodedata.category(c).startswith("P") for c in prose)
    return {
        "chars": len(text),
        "chars_no_url": len(no_url),
        "punct_per100": 100 * punctuation / max(1, len(no_url)),
        "has_exclamation": int(any(c in "!！" for c in prose)),
        "has_question": int(any(c in "?？" for c in prose)),
        "has_emoji": int(len(emoji.emoji_list(body)) > 0),
        "has_hashtag": int(len(HASHTAG.findall(no_url)) > 0),
        "has_mention": int(len(MENTION.findall(no_url)) > 0),
        "has_link": int(len(URL.findall(text)) > 0),
    }


def lexical_text(text: str) -> str:
    """Cleaned text with URLs and mentions replaced by the tokens URL and USER (TF-IDF input)."""
    return MENTION.sub(" USER ", URL.sub(" URL ", clean(text)))
