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


def test_recovery_fills_request_missing_from_output(tmp_path):
    def request(text):
        return {"contents": [{"role": "user", "parts": [{"text": text}]}]}

    def response(label):
        reply = json.dumps({"label": label, "reason": "test"})
        return {"candidates": [{"content": {"parts": [{"text": reply}]}, "finishReason": "STOP"}]}

    # two requests; the batch output only answered the first
    requests = {"r0": request("first"), "r1": request("second")}
    state = {
        "batch_id": "job",
        "model": "gemini",
        "prompt_ids": {
            vertex_batch.digest(r["contents"][0]["parts"][0]["text"].encode()): k for k, r in requests.items()
        },
    }
    lines = [json.dumps({"request": r}) for r in requests.values()]
    (tmp_path / "requests.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    converted = [{"metadata": {"key": "r0"}, "response": response("NO")}]

    # an online retry of the missing request is merged in
    (tmp_path / "recovery").mkdir()
    retry = dict(key="r1", original_batch_id="job", model="gemini", request=requests["r1"], response=response("YES"))
    (tmp_path / "recovery" / "r1.json").write_text(json.dumps(retry), encoding="utf-8")
    merged = {r["metadata"]["key"]: r for r in vertex_batch.apply_recoveries(tmp_path, state, converted)}
    assert vertex_batch.parse_gemini(merged["r1"])["annotation_label"] == "YES"
    assert merged["r1"]["recovery_id"].startswith("online-recovery:")

    # a retry may not replace a valid response
    retry.update(key="r0", request=requests["r0"])
    (tmp_path / "recovery" / "r0.json").write_text(json.dumps(retry), encoding="utf-8")
    with pytest.raises(ValueError, match="valid original"):
        vertex_batch.apply_recoveries(tmp_path, state, converted)
