"""Google translation request grouping and response validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragebait.translate import TranslationSystem, make_batches, validate_response

NMT = TranslationSystem("nmt", Path("data"), "test-project", "123")
TLLM = TranslationSystem("tllm", Path("data"), "test-project", "123")


def reply(model: str, text: str = "hello") -> dict:
    return {"translations": [{"translatedText": text, "model": model}]}


def test_tllm_is_separate_and_rejects_nmt_responses():
    assert TLLM.destination != NMT.destination and TLLM.prefix == "google_tllm"
    assert TLLM.model.endswith("/models/general/translation-llm")
    assert len(validate_response(TLLM, reply(TLLM.canonical_model), 1)) == 1
    with pytest.raises(ValueError):
        validate_response(TLLM, reply(NMT.canonical_model), 1)


def test_batches_preserve_exact_input_and_order():
    texts = [" 日本語\n#タグ ", "https://\nexample.com", "絵文字👨‍👩‍👧‍👦"]
    batches = make_batches([{"tweet_id": str(i), "original_ja": t} for i, t in enumerate(texts)], 20)
    assert [r["original_ja"] for b in batches for r in b] == texts
    assert all(sum(len(r["original_ja"]) for r in b) <= 20 for b in batches)


@pytest.mark.parametrize("response", [{"translations": []}, reply(TLLM.canonical_model), reply(NMT.model, " ")])
def test_bad_responses_rejected(response):
    with pytest.raises(ValueError):
        validate_response(NMT, response, 1)


def test_project_id_and_number_accepted():
    assert len(validate_response(NMT, reply(NMT.model), 1)) == 1
    assert len(validate_response(NMT, reply(NMT.canonical_model), 1)) == 1
