"""Gemini judgments through Vertex AI batch prediction (prepare -> submit -> collect -> recover).

A Gemini run reuses the exact prompts of an existing GPT run: each OpenAI request becomes one
Vertex request with the same user message and temperature. Vertex output lines carry no request
ID, so responses are matched back by the SHA-256 of their prompt text (``state['prompt_ids']``).

Requests that fail inside the batch can be retried once online with the identical request
(:func:`recover`); recovered rows are marked ``online-recovery:<responseId>``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlencode

from ragebait import config
from ragebait.gcloud import Cloud, gcs_parts, vertex_endpoint
from ragebait.io_utils import load_json
from ragebait.llm.openai_batch import parse_result, request_key, save_state, targets, write_annotations

LOGGER = logging.getLogger(__name__)
TERMINAL_STATES = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
    "JOB_STATE_PARTIALLY_SUCCEEDED",
}
RECOVERABLE_STATES = TERMINAL_STATES - {"JOB_STATE_CANCELLED"}

# fields copied from the GPT run's state into the Gemini run's state
COPIED_STATE_FIELDS = (
    "fields",
    "rows",
    "column",
    "skipped",
    "prompt_sha256",
    "prompt_url",
    "prompt_blob_sha",
    "temperature",
)


def digest(data: bytes) -> str:
    """Hex SHA-256."""
    return hashlib.sha256(data).hexdigest()


def prompt_text(request: dict) -> str:
    """The single user message of a Vertex ``generateContent`` request."""
    contents = request["contents"]
    if len(contents) != 1 or contents[0].get("role", "user") != "user":
        raise ValueError("Expected one user message.")
    parts = contents[0]["parts"]
    if len(parts) != 1 or not isinstance(parts[0].get("text"), str):
        raise ValueError("Expected one text part.")
    return parts[0]["text"]


# ----------------------------------------------------------------------------- prepare (offline)


def build_requests(openai_payload: bytes, source_state: dict) -> tuple[bytes, dict[str, str]]:
    """Convert a GPT run's request file into Vertex batch input.

    Args:
        openai_payload: bytes of the GPT run's ``requests.jsonl`` (LF or CRLF line endings).
        source_state: the GPT run's ``state.json``.

    Returns:
        (raw, prompt_ids): the Vertex ``requests.jsonl`` bytes and {sha256(prompt): custom_id}.
    """
    if source_state["requests_sha256"] not in {digest(openai_payload), digest(openai_payload.replace(b"\r\n", b"\n"))}:
        raise ValueError("Source requests hash mismatch.")

    # convert each chat request; prompts must be unique to map responses back
    lines, prompt_ids = [], {}
    for line in openai_payload.decode("utf-8").splitlines():
        record = json.loads(line)
        body = record["body"]
        if len(body["messages"]) != 1 or body["messages"][0]["role"] != "user":
            raise ValueError("Expected one user message per source request.")
        request = {
            "contents": [{"role": "user", "parts": [{"text": body["messages"][0]["content"]}]}],
            "generationConfig": {"temperature": body["temperature"]},
        }
        fingerprint = digest(prompt_text(request).encode("utf-8"))
        if fingerprint in prompt_ids:
            raise ValueError("Duplicate prompts cannot be matched back to rows.")
        prompt_ids[fingerprint] = record["custom_id"]
        lines.append(json.dumps({"request": request}, ensure_ascii=False))

    # every expected request id must be present
    expected = {
        request_key(i, p) for i in range(len(source_state["rows"])) for _, p in targets(source_state["column"])
    } - set(source_state["skipped"])
    if set(prompt_ids.values()) != expected:
        raise ValueError("Source request IDs do not match source rows.")
    return ("\n".join(lines) + "\n").encode("utf-8"), prompt_ids


def prepare(source_run: Path, run_dir: Path, model: str = config.GEMINI_MODEL) -> None:
    """Create a Gemini run from a prepared GPT run. No API calls."""
    if not re.fullmatch(r"[a-zA-Z0-9._-]+", model):
        raise ValueError("Use a bare Gemini model ID.")
    source_state = load_json(source_run / "state.json")
    raw, prompt_ids = build_requests((source_run / "requests.jsonl").read_bytes(), source_state)

    # source run, recorded relative to the new run folder (absolute only across drives)
    try:
        recorded_source = Path(os.path.relpath(source_run.resolve(), run_dir.resolve())).as_posix()
    except ValueError:
        recorded_source = source_run.resolve().as_posix()

    # copy run settings from the gpt run
    state = {key: source_state[key] for key in COPIED_STATE_FIELDS}
    state.update(
        model=model,
        provider="vertex_ai",
        count=len(prompt_ids),
        source_run=recorded_source,
        source_model=source_state["model"],
        thinking=config.GEMINI_THINKING,
        prompt_role="user",
        prepared_at=datetime.now(timezone.utc).isoformat(),
        requests_sha256=digest(raw),
        prompt_ids=prompt_ids,
        experiment_id=uuid.uuid4().hex,
    )

    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "requests.jsonl").write_bytes(raw)
    (run_dir / "prompt.txt").write_bytes((source_run / "prompt.txt").read_bytes())
    save_state(run_dir / "state.json", state)
    LOGGER.info("Prepared %d requests for %s on Vertex AI: %s", state["count"], model, run_dir)


def load(run_dir: Path) -> tuple[dict, bytes]:
    """Load a Gemini run and check its request file is unchanged."""
    state = load_json(run_dir / "state.json")
    raw = (run_dir / "requests.jsonl").read_bytes()
    if state["provider"] != "vertex_ai" or digest(raw) != state["requests_sha256"]:
        raise ValueError("Invalid or modified Vertex experiment.")
    return state, raw


# ----------------------------------------------------------------------------- submit / collect (paid API)


def submit(run_dir: Path, project: str, bucket_uri: str, location: str = "global") -> None:
    """Upload the requests to Cloud Storage and create the batch prediction job, once."""
    state, raw = load(run_dir)
    if state.get("batch_id"):
        LOGGER.info("Already submitted: %s", state["batch_id"])
        return
    if state.get("submission_started"):
        raise ValueError("Previous submission outcome uncertain. Inspect submit_response.json and Vertex jobs first.")
    if not project or not re.fullmatch(r"[a-z][a-z0-9-]{4,61}[a-z0-9]", project):
        raise ValueError("Provide --project (or set RAGEBAIT_GCP_PROJECT) with your Google Cloud project ID.")
    if not bucket_uri:
        raise ValueError("Provide --bucket gs://BUCKET (or set RAGEBAIT_GCS_BUCKET).")

    # project, location and bucket are fixed after the first upload
    bucket, prefix = gcs_parts(bucket_uri)
    if state.get("uploaded"):
        existing_bucket, _ = gcs_parts(state["input_uri"])
        if state["project"] != project or state["location"] != location or existing_bucket != bucket:
            raise ValueError("Project, location and bucket cannot change after upload; prepare a new run.")

    cloud = Cloud()
    save_state(
        run_dir / "bucket_info.json",
        cloud.call("https://storage.googleapis.com/storage/v1/b/" + quote(bucket, safe="")),
    )

    # input and output paths for this experiment
    prefix = "/".join(p for p in (prefix.rstrip("/"), "ragebait", state["experiment_id"]) if p)
    input_name = prefix + "/requests.jsonl"
    output_uri = f"gs://{bucket}/{prefix}/output/"
    if state.get("uploaded") and state["input_uri"] != f"gs://{bucket}/{input_name}":
        raise ValueError("Storage prefix cannot change after upload; prepare a new run.")
    state.update(project=project, location=location, input_uri=f"gs://{bucket}/{input_name}", output_uri=output_uri)
    save_state(run_dir / "state.json", state)

    # upload the requests once
    if not state.get("uploaded"):
        upload_url = (
            "https://storage.googleapis.com/upload/storage/v1/b/"
            + quote(bucket, safe="")
            + "/o?"
            + urlencode({"uploadType": "media", "name": input_name, "ifGenerationMatch": "0"})
        )
        state["uploaded"] = cloud.call(upload_url, data=raw, content_type="application/jsonl")["generation"]
        save_state(run_dir / "state.json", state)

    # create the job; mark the attempt first so it is never sent twice
    body = {
        "displayName": "ragebait-" + state["experiment_id"],
        "model": "publishers/google/models/" + state["model"],
        "inputConfig": {"instancesFormat": "jsonl", "gcsSource": {"uris": [state["input_uri"]]}},
        "outputConfig": {"predictionsFormat": "jsonl", "gcsDestination": {"outputUriPrefix": output_uri}},
    }
    save_state(run_dir / "job_request.json", body)
    state["submission_started"] = datetime.now(timezone.utc).isoformat()
    save_state(run_dir / "state.json", state)
    job = cloud.call(vertex_endpoint(location) + f"projects/{project}/locations/{location}/batchPredictionJobs", body)
    save_state(run_dir / "submit_response.json", job)
    state["batch_id"] = job["name"]
    save_state(run_dir / "state.json", state)
    LOGGER.info("Submitted to Vertex AI project %s: %s", project, job["name"])


def collect(run_dir: Path) -> bool:
    """Download finished predictions and merge them. Returns False while the job is still running."""
    state, _ = load(run_dir)
    if not state.get("batch_id"):
        raise ValueError("No batch submitted yet.")
    if not re.fullmatch(
        r"projects/[a-zA-Z0-9-]+/locations/[a-z0-9-]+/batchPredictionJobs/[a-zA-Z0-9_-]+", state["batch_id"]
    ):
        raise ValueError("Invalid saved batch ID.")

    # check the job status
    cloud = Cloud()
    job = cloud.call(vertex_endpoint(state["location"]) + state["batch_id"])
    save_state(run_dir / "batch_status.json", job)
    LOGGER.info("%s: %s", job["state"], job.get("completionStats", {}))
    if job["state"] not in TERMINAL_STATES:
        return False

    # list every output file (paged)
    bucket, prefix = gcs_parts((job.get("outputInfo") or {}).get("gcsOutputDirectory") or state["output_uri"])
    prefix = prefix.rstrip("/") + "/"
    listing_url = "https://storage.googleapis.com/storage/v1/b/" + quote(bucket, safe="") + "/o"
    objects, page = [], None
    while True:
        query = {"prefix": prefix, **({"pageToken": page} if page else {})}
        listing = cloud.call(listing_url + "?" + urlencode(query))
        objects.extend(listing.get("items", []))
        page = listing.get("nextPageToken")
        if not page:
            break

    # download the prediction records
    records = []
    for obj in objects:
        if obj["name"].endswith(".jsonl"):
            content = cloud.call(listing_url + "/" + quote(obj["name"], safe="") + "?alt=media", raw=True)
            records.extend(json.loads(line) for line in content.decode("utf-8").splitlines() if line.strip())
    (run_dir / "output.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    if job.get("error"):
        LOGGER.warning("Batch error: %s", json.dumps(job["error"]))
    merge_run(run_dir, state, job["state"])
    return True


# ----------------------------------------------------------------------------- parse / merge (offline)


def parse_gemini(record: dict) -> dict[str, str]:
    """Extract the label from one Gemini response with the same rules as :func:`openai_batch.parse_result`.

    Thought parts are dropped. A single fenced ```json block is accepted; prose is not.
    ``annotation_raw`` keeps the response text verbatim.
    """
    # join the text parts, skipping thought parts
    response = record.get("response") or {}
    candidates = response.get("candidates") or []
    candidate = candidates[0] if candidates else {}
    text = "".join(p.get("text", "") for p in candidate.get("content", {}).get("parts", []) if not p.get("thought"))
    error = record.get("error")
    if not candidates and not error:
        error = response.get("promptFeedback") or "No response candidate"

    # reuse the gpt parser on an equivalent response
    fenced = re.fullmatch(r"\s*```(?:json)?\s*\n(.*?)\n```\s*", text, flags=re.DOTALL | re.IGNORECASE)
    result = parse_result(
        {
            "error": error,
            "response": {
                "status_code": 200,
                "body": {
                    "model": response.get("modelVersion", ""),
                    "choices": [
                        {
                            "message": {"content": fenced.group(1) if fenced else text},
                            "finish_reason": "stop"
                            if candidate.get("finishReason") == "STOP"
                            else candidate.get("finishReason"),
                        }
                    ],
                },
            },
        }
    )
    result["annotation_raw"] = text
    return result


def normalize(records: list[dict], state: dict) -> list[dict]:
    """Attach the request ID to each Vertex output line via its prompt hash."""
    converted = []
    for record in records:
        key = state["prompt_ids"].get(digest(prompt_text(record["request"]).encode("utf-8")))
        if not key:
            raise ValueError("Output contains an unknown prompt; refusing merge.")
        converted.append(
            {
                "metadata": {"key": key},
                "response": record.get("response"),
                "error": record.get("status") or record.get("error"),
            }
        )
    return converted


def input_requests(run_dir: Path, state: dict) -> dict[str, dict]:
    """{request ID: Vertex request} from the run's request file."""
    requests = {}
    for line in (run_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines():
        request = json.loads(line)["request"]
        requests[state["prompt_ids"][digest(prompt_text(request).encode("utf-8"))]] = request
    return requests


def apply_recoveries(run_dir: Path, state: dict, converted: list[dict]) -> list[dict]:
    """Replace failed or missing batch records with audited online retries from ``recovery/*.json``."""
    by_key = {r["metadata"]["key"]: r for r in converted}
    if len(by_key) != len(converted):
        raise ValueError("Duplicate original response keys.")
    requests = input_requests(run_dir, state)

    # each recovery must replace a failed response to the same request
    for path in sorted((run_dir / "recovery").glob("*.json")):
        saved = load_json(path)
        key = saved["key"]
        if saved["original_batch_id"] != state["batch_id"] or saved["model"] != state["model"]:
            raise ValueError("Recovery belongs to another experiment.")
        if saved["request"] != requests.get(key):
            raise ValueError("Recovery request does not match original request.")
        if key in by_key and parse_gemini(by_key[key])["annotation_status"] == "ok":
            raise ValueError("Recovery would replace a valid original response.")

        # a retry without a valid label keeps the original failure
        if not saved.get("response"):
            continue
        replacement = {
            "metadata": {"key": key},
            "response": saved["response"],
            "recovery_id": "online-recovery:" + saved["response"].get("responseId", path.stem),
        }
        if parse_gemini(replacement)["annotation_status"] == "ok":
            by_key[key] = replacement
    return list(by_key.values())


def merge_records(run_dir: Path, state: dict, records: list[dict], status: str, output: Path | None = None) -> None:
    """Write ``annotated_posts.csv`` (or ``output``) from records that already carry ``metadata.key``."""
    output = output or run_dir / "annotated_posts.csv"
    expected = set(state["prompt_ids"].values())
    results, origins = {}, {}
    for record in records:
        key = (record.get("metadata") or {}).get("key")
        if key not in expected or key in results:
            raise ValueError(f"Unknown, missing, or duplicate response key: {key!r}; refusing merge.")
        results[key] = parse_gemini(record)
        origins[key] = record.get("recovery_id", state["batch_id"])
    all_keys = [request_key(i, p) for i in range(len(state["rows"])) for _, p in targets(state["column"])]
    origins = {key: origins.get(key, state["batch_id"]) for key in all_keys}
    valid = write_annotations(output, state, results, origins, f"No result; batch status={status}")
    LOGGER.info("Saved %s: %d valid labels; %d unsuccessful requests.", output, valid, len(expected) - valid)


def merge_run(run_dir: Path, state: dict, status: str, output: Path | None = None) -> None:
    """Merge the saved ``output.jsonl`` (plus any recoveries) into ``annotated_posts.csv`` (or ``output``)."""
    records = [
        json.loads(line) for line in (run_dir / "output.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    merge_records(run_dir, state, apply_recoveries(run_dir, state, normalize(records, state)), status, output)


def recover(run_dir: Path, max_failures: int | None = None) -> None:
    """Retry each failed or missing batch request once, online, with the identical request and model.

    At most ``max_failures`` requests are retried (default: 5% of the run); if more failed,
    resubmit them as a new batch instead. A retry that also fails keeps the original failure.
    """
    state, _ = load(run_dir)

    # job must be finished
    cloud = Cloud()
    job = cloud.call(vertex_endpoint(state["location"]) + state["batch_id"])
    if job["state"] not in RECOVERABLE_STATES:
        raise ValueError("Batch must have finished before retrying.")
    records = [
        json.loads(line) for line in (run_dir / "output.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    current = apply_recoveries(run_dir, state, normalize(records, state))

    # requests with no line in the output (e.g. an expired job) count as failed
    answered = {r["metadata"]["key"] for r in current}
    current += [{"metadata": {"key": k}} for k in sorted(set(state["prompt_ids"].values()) - answered)]

    # failed requests not yet retried, up to the cap
    recovery = run_dir / "recovery"
    recovery.mkdir(exist_ok=True)
    pending = []
    for record in current:
        safe_name = digest(record["metadata"]["key"].encode("utf-8"))[:24]
        if parse_gemini(record)["annotation_status"] == "ok" or (recovery / (safe_name + ".json")).exists():
            continue
        if (recovery / (safe_name + ".started")).exists():
            raise ValueError("Earlier retry outcome uncertain; inspect before retrying.")
        pending.append((record, safe_name))
    cap = max_failures if max_failures is not None else max(1, len(state["prompt_ids"]) // 20)
    if len(pending) > cap:
        raise ValueError(f"{len(pending)} failed requests exceed the retry cap of {cap}; resubmit them as a batch.")

    requests = input_requests(run_dir, state)
    url = (
        vertex_endpoint(state["location"]) + f"projects/{state['project']}/locations/{state['location']}"
        f"/publishers/google/models/{state['model']}:generateContent"
    )
    recovered = 0
    for record, safe_name in pending:
        # same request and model, sent online; the started marker records an attempt in progress
        key = record["metadata"]["key"]
        audit = {
            "key": key,
            "original_batch_id": state["batch_id"],
            "model": state["model"],
            "request": requests[key],
            "endpoint": url,
            "mode": "online_recovery",
            "original_error": str(record.get("error", "")) or parse_gemini(record)["annotation_error"],
            "original_output_sha256": digest((run_dir / "output.jsonl").read_bytes()),
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        save_state(recovery / (safe_name + ".started"), audit)
        try:
            audit["response"] = cloud.call(url, requests[key])
        except ValueError as exc:
            audit["response"], audit["error"] = None, str(exc)
        audit["completed_at"] = datetime.now(timezone.utc).isoformat()
        save_state(recovery / (safe_name + ".json"), audit)

        # a retry without a valid label keeps the original failure
        if audit["response"] and parse_gemini({"response": audit["response"]})["annotation_status"] == "ok":
            recovered += 1
        else:
            LOGGER.warning("Retry of %s has no valid label: %s", key, audit.get("error", "invalid response"))
    LOGGER.info("Recovered %d of %d failed requests.", recovered, len(pending))

    merge_records(run_dir, state, apply_recoveries(run_dir, state, normalize(records, state)), job["state"])
