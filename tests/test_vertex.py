"""Vertex request building and response mapping."""

from __future__ import annotations

import json

import pytest

from ragebait.gcloud import gcs_parts, vertex_endpoint
from ragebait.io_utils import load_json
from ragebait.llm import vertex_batch


def test_gemini_requests_rebuilt_from_gpt_run(data_root):
    run = data_root / "annotation_vertex_gemini_3_8_flash"
    state = load_json(run / "state.json")
    raw, prompt_ids = vertex_batch.build_requests(
        (data_root / "annotation_both/requests.jsonl").read_bytes(), load_json(data_root / "annotation_both/state.json")
    )
    assert raw == (run / "requests.jsonl").read_bytes() and prompt_ids == state["prompt_ids"]

    # shuffled failures must still map back to their request ids
    requests = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    records = [{"request": r["request"], "response": {}, "status": "Test failure"} for r in reversed(requests)]
    normalized = vertex_batch.normalize(records, state)
    keys = [
        state["prompt_ids"][vertex_batch.digest(vertex_batch.prompt_text(r["request"]).encode())]
        for r in reversed(requests)
    ]
    assert [r["metadata"]["key"] for r in normalized] == keys
    assert all(r["error"] == "Test failure" for r in normalized)

    # an unknown prompt is rejected
    with pytest.raises(ValueError):
        vertex_batch.normalize([{"request": {"contents": [{"parts": [{"text": "UNKNOWN"}]}]}}], state)


def test_endpoint_and_storage():
    assert vertex_endpoint("global") == "https://aiplatform.googleapis.com/v1/"
    assert vertex_endpoint("us-central1") == "https://us-central1-aiplatform.googleapis.com/v1/"
    assert gcs_parts("gs://test-bucket/path/") == ("test-bucket", "path/")
    with pytest.raises(ValueError):
        gcs_parts("https://example.com")
