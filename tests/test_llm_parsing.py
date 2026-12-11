"""Response parsing and result merging for GPT and Gemini batches."""

from __future__ import annotations

import csv
import json

import pytest

from ragebait.llm.openai_batch import parse_result
from ragebait.llm.vertex_batch import merge_records, parse_gemini


def gemini_record(key: str, label: str = "YES", finish: str = "STOP") -> dict:
    return {
        "metadata": {"key": key},
        "response": {
            "modelVersion": "test-model",
            "candidates": [
                {
                    "finishReason": finish,
                    "content": {
                        "parts": [
                            {"text": "private reasoning", "thought": True},
                            {"text": json.dumps({"reason": "Test reason", "label": label})},
                        ]
                    },
                }
            ],
        },
    }


def openai_record(content: str, finish: str = "stop") -> dict:
    return {
        "response": {
            "status_code": 200,
            "body": {"model": "m", "choices": [{"finish_reason": finish, "message": {"content": content}}]},
        }
    }


def test_openai_parser():
    assert parse_result(openai_record('{"reason": "r", "label": "NO"}'))["annotation_label"] == "NO"
    for record in (
        openai_record('{"reason": "r", "label": "NO"}', finish="length"),
        openai_record('{"reason": "", "label": "NO"}'),
        openai_record("NO"),
        {"error": {"code": "x"}},
    ):
        assert parse_result(record)["annotation_status"] == "error"


def test_gemini_parser_ignores_thoughts_and_rejects_bad_outputs():
    assert parse_gemini(gemini_record("x"))["annotation_label"] == "YES"
    for record in (
        gemini_record("x", finish="MAX_TOKENS"),
        gemini_record("x", label="MAYBE"),
        {"error": {"code": 429}},
        {"response": {"promptFeedback": {"blockReason": "SAFETY"}}},
    ):
        assert parse_gemini(record)["annotation_status"] == "error"


def test_gemini_fenced_json_accepted_prose_rejected():
    record = gemini_record("x")
    part = record["response"]["candidates"][0]["content"]["parts"][1]
    part["text"] = "```json\n" + part["text"] + "\n```"
    parsed = parse_gemini(record)
    assert parsed["annotation_label"] == "YES" and parsed["annotation_raw"] == part["text"]
    part["text"] = "Here is the answer:\n" + part["text"]
    assert parse_gemini(record)["annotation_status"] == "error"


def test_merge_keeps_ids_skips_and_missing(tmp_path):
    state = {
        "fields": ["id"],
        "rows": [{"id": "1234567890123456789"}, {"id": "2"}],
        "column": "both",
        "skipped": {"row-1-ja": "skipped_empty"},
        "batch_id": "batches/test",
        "prompt_ids": {"a": "row-0-ja", "b": "row-0-grok", "c": "row-1-grok"},
    }
    records = [gemini_record("row-0-grok", "NO"), gemini_record("row-0-ja")]
    merge_records(tmp_path, state, records, "JOB_STATE_SUCCEEDED")

    # ids stay strings; skipped and missing texts are marked
    with (tmp_path / "annotated_posts.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["id"] == "1234567890123456789" and rows[0]["label_changed"] == "YES"
    assert rows[1]["ja_status"] == "skipped_empty" and rows[1]["grok_status"] == "missing_result"

    # duplicate or unknown keys are rejected
    for bad in (records + [records[0]], [gemini_record("unknown")]):
        with pytest.raises(ValueError):
            merge_records(tmp_path, state, bad, "JOB_STATE_SUCCEEDED")
