"""Google translation request grouping and response validation."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from ragebait import translate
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


def test_run_finds_source_after_data_folder_moves(tmp_path, monkeypatch):
    # prepare in one data folder
    old = tmp_path / "old"
    (old / "agg").mkdir(parents=True)
    with (old / "agg/posts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=translate.SNAPSHOT_FIELDS)
        writer.writeheader()
        writer.writerows(
            {
                "tweet_id": str(i),
                "url": "",
                "original_ja": "日本語",
                "grok_translation": "x",
                "status": "extracted",
                "error": "",
            }
            for i in range(3)
        )
    translate.prepare(TranslationSystem("nmt", old, "test-project", ""), old / "agg/posts.csv")

    # move it, then run with no request left to send
    new = tmp_path / "new"
    shutil.move(old, new)
    system = TranslationSystem("nmt", new, "test-project", "")
    state = json.loads((system.destination / "state.json").read_text(encoding="utf-8"))
    assert state["source_path"] == "agg/posts.csv"
    monkeypatch.setattr(translate, "Cloud", lambda: pytest.fail("no request should be sent"))
    translate.run(system, limit=0)
    for batch in state["batches"]:
        response = {"translations": [{"translatedText": "en", "model": system.model}] * len(batch["tweet_ids"])}
        (system.destination / "responses" / batch["name"]).write_text(
            json.dumps({"request_sha256": batch["sha256"], "completed_at": "t", "response": response}),
            encoding="utf-8",
        )
    translate.run(system)
    assert json.loads((system.destination / "translation_audit.json").read_text(encoding="utf-8"))["translated"] == 3


def test_source_outside_data_root_rejected(tmp_path):
    with pytest.raises(ValueError, match="under the data root"):
        translate.prepare(TranslationSystem("nmt", tmp_path / "root", "p", ""), tmp_path / "elsewhere.csv")
