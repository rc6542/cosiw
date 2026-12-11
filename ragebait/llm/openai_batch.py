"""GPT judgments through the OpenAI Batch API (prepare -> submit -> collect -> recover).

A run folder holds ``requests.jsonl`` (the exact bytes uploaded), ``prompt.txt``, ``state.json``
(row snapshot and settings), the raw ``output.jsonl``/``errors.jsonl`` and the merged
``annotated_posts.csv``. ``prepare`` and the merge step are offline; ``submit`` and ``collect``
call the paid API and need ``OPENAI_API_KEY``.

With ``column='both'`` each row yields two requests, one for ``original_ja`` (key suffix ``ja``)
and one for ``grok_translation`` (``grok``); each text is judged on its own.

Requests that fail inside the batch can be retried once online with the identical body
(:func:`recover`, saved in ``recovery/``); recovered rows are marked ``online-recovery:<id>``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ragebait import config
from ragebait.io_utils import load_json, save_json
from ragebait.prompts import JA_PROMPT_BLOB_SHA, JA_PROMPT_URL, fill

LOGGER = logging.getLogger(__name__)
ANNOTATION_FIELDS = [
    "annotation_label",
    "annotation_reason",
    "annotation_status",
    "annotation_error",
    "annotation_raw",
    "annotation_model",
    "annotation_batch_id",
]
MAX_REQUESTS = 50_000  # OpenAI Batch API limit per file
MAX_PAYLOAD_BYTES = 190_000_000  # stay under the 200 MB upload limit
TERMINAL_STATUSES = {"completed", "failed", "expired", "cancelled"}


def targets(column: str) -> list[tuple[str, str]]:
    """(text column, key/column prefix) pairs judged for each row."""
    if column == "both":
        return [("original_ja", "ja"), ("grok_translation", "grok")]
    return [(column, "")]


def request_key(row_index: int, prefix: str) -> str:
    """Batch ``custom_id`` of one text: ``row-<i>`` or ``row-<i>-<prefix>``."""
    return f"row-{row_index}-{prefix}" if prefix else f"row-{row_index}"


def output_name(name: str, prefix: str) -> str:
    """Rename ``annotation_*`` to ``<prefix>_*`` in both-text runs."""
    return name.replace("annotation_", prefix + "_", 1) if prefix else name


def output_fields(column: str) -> list[str]:
    """Columns appended to the source CSV by the merge step."""
    names = [output_name(name, prefix) for _, prefix in targets(column) for name in ANNOTATION_FIELDS]
    return names + (["label_changed"] if column == "both" else [])


def save_state(path: Path, state: dict) -> None:
    """Atomically save a run's state (same format as the saved runs)."""
    save_json(path, state, atomic=True)


# ----------------------------------------------------------------------------- prepare (offline)


def build_requests(
    rows: list[dict],
    column: str,
    prompt: str,
    model: str = config.GPT_MODEL,
    temperature: float = config.TEMPERATURE,
    reasoning_effort: str = config.GPT_REASONING_EFFORT,
) -> tuple[list[dict], dict, bytes]:
    """Chat-completions batch requests for every eligible text.

    Rows with ``status == needs_review`` and empty texts are skipped and recorded.

    Returns:
        (requests, skipped, payload): ``payload`` is the JSONL file content (LF line endings).
    """
    requests, skipped = [], {}
    for i, row in enumerate(rows):
        for text_column, prefix in targets(column):
            key = request_key(i, prefix)

            # skipped texts are recorded, not sent
            if row.get("status", "").strip().lower() == "needs_review":
                skipped[key] = "skipped_needs_review"
                continue
            text = row[text_column]
            if not text.strip():
                skipped[key] = "skipped_empty"
                continue

            # one chat request per text
            requests.append(
                {
                    "custom_id": key,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": model,
                        "messages": [{"role": "user", "content": fill(prompt, text)}],
                        "temperature": temperature,
                        "reasoning_effort": reasoning_effort,
                    },
                }
            )

    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests).encode("utf-8")
    return requests, skipped, payload


def prepare(
    source_csv: Path,
    column: str,
    run_dir: Path,
    prompt: str,
    model: str = config.GPT_MODEL,
    temperature: float = config.TEMPERATURE,
    reasoning_effort: str = config.GPT_REASONING_EFFORT,
) -> None:
    """Write a new run folder with the request file and a snapshot of the source rows. No API calls."""
    with source_csv.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        rows = list(reader)  # tweet IDs stay strings

    # source csv must be well formed and not already annotated
    for text_column, _ in targets(column):
        if text_column not in fields:
            raise ValueError(f"Missing column {text_column!r}. Available: {fields}")
    if len(fields) != len(set(fields)) or set(fields) & set(output_fields(column)):
        raise ValueError("Duplicate headers or existing annotation columns; use the original CSV.")
    if any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError("Malformed CSV: some rows have too many or too few fields.")

    # build requests within the batch api limits
    requests, skipped, payload = build_requests(rows, column, prompt, model, temperature, reasoning_effort)
    if not requests:
        raise ValueError("No eligible posts to annotate.")
    if len(requests) > MAX_REQUESTS or len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError("Request file exceeds Batch API limits: split the CSV into separate runs.")

    # run folder: requests, prompt and state
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "requests.jsonl").write_bytes(payload)  # bytes, so Windows keeps LF line endings
    (run_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    save_state(
        run_dir / "state.json",
        {
            "fields": fields,
            "rows": rows,
            "column": column,
            "skipped": skipped,
            "count": len(requests),
            "model": model,
            "temperature": temperature,
            "reasoning_effort": reasoning_effort,
            "prompt_role": "user",
            "prompt_url": JA_PROMPT_URL,
            "prompt_blob_sha": JA_PROMPT_BLOB_SHA,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "requests_sha256": hashlib.sha256(payload).hexdigest(),
            "prepared_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    LOGGER.info(
        "Prepared %d requests from %d rows; skipped %d texts: %s", len(requests), len(rows), len(skipped), run_dir
    )


# ----------------------------------------------------------------------------- submit / collect (paid API)


def api_client():
    """OpenAI client without automatic retries (a retried upload could double-bill)."""
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY before submit/collect.")
    from openai import OpenAI

    return OpenAI(max_retries=0)


def submit(run_dir: Path) -> None:
    """Upload ``requests.jsonl`` and create the batch, once."""
    state = load_json(run_dir / "state.json")
    if state.get("batch_id"):
        LOGGER.info("Already submitted: %s", state["batch_id"])
        return
    if state.get("submission_started"):
        raise ValueError("A submission was already attempted. Check the Batch dashboard before resubmitting.")

    payload = (run_dir / "requests.jsonl").read_bytes()

    # early runs were written with CRLF on Windows but hashed with LF; accept only that difference
    if state["requests_sha256"] not in {
        hashlib.sha256(payload).hexdigest(),
        hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest(),
    }:
        raise ValueError("requests.jsonl changed after preparation; prepare a new run.")

    # upload, then create the batch; mark the attempt first so it is never sent twice
    client = api_client()
    with (run_dir / "requests.jsonl").open("rb") as stream:
        uploaded = client.files.create(file=stream, purpose="batch")
    state["input_file_id"] = uploaded.id
    state["submission_started"] = datetime.now(timezone.utc).isoformat()
    save_state(run_dir / "state.json", state)
    batch = client.batches.create(input_file_id=uploaded.id, endpoint="/v1/chat/completions", completion_window="24h")
    state["batch_id"] = batch.id
    save_state(run_dir / "state.json", state)
    LOGGER.info("Submitted batch %s", batch.id)


def collect(run_dir: Path) -> bool:
    """Download finished results and merge them. Returns False while the batch is still running."""
    state = load_json(run_dir / "state.json")
    if not state.get("batch_id"):
        raise ValueError("No batch ID saved. Run submit first.")

    # check the batch status
    client = api_client()
    batch = client.batches.retrieve(state["batch_id"])
    save_state(run_dir / "batch_status.json", batch.model_dump(mode="json"))
    LOGGER.info("Batch status: %s; counts: %s", batch.status, batch.request_counts)
    if batch.status not in TERMINAL_STATUSES:
        return False

    # download output and error files, then merge
    for kind, file_id in (("output", batch.output_file_id), ("errors", batch.error_file_id)):
        if file_id:
            (run_dir / f"{kind}.jsonl").write_text(client.files.content(file_id).text, encoding="utf-8")
    merge_run(run_dir, state, batch.id, batch.status)
    if batch.errors:
        LOGGER.warning("Batch errors: %s", batch.errors)
    return True


# ----------------------------------------------------------------------------- merge (offline)


def parse_result(record: dict) -> dict[str, str]:
    """Validate one batch output record and extract the YES/NO label and reason.

    The response must finish with ``stop`` and contain exactly a JSON object with
    ``label`` in {YES, NO} and a nonempty ``reason``; anything else is an error row.
    """
    result = {name: "" for name in ANNOTATION_FIELDS}
    result["annotation_status"] = "error"
    response = record.get("response") or {}
    if record.get("error") or response.get("status_code") != 200:
        result["annotation_error"] = json.dumps(record.get("error") or response, ensure_ascii=False)
        return result

    body = response.get("body") or {}
    result["annotation_model"] = body.get("model", "")

    # the reply must be a complete json object with a label and a reason
    try:
        choice = body["choices"][0]
        message = choice["message"]
        raw = message.get("content") or ""
        result["annotation_raw"] = raw
        if message.get("refusal"):
            raise ValueError("Model refusal: " + message["refusal"])
        if choice.get("finish_reason") != "stop":
            raise ValueError(f"Incomplete response: {choice.get('finish_reason')}")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict) or parsed.get("label") not in config.LABELS:
            raise ValueError("Response did not contain a valid YES/NO label.")
        if not isinstance(parsed.get("reason"), str) or not parsed["reason"].strip():
            raise ValueError("Response did not contain a nonempty reason.")
        result.update(annotation_label=parsed["label"], annotation_reason=parsed["reason"], annotation_status="ok")
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        result["annotation_error"] = str(exc)
    return result


def load_results(run_dir: Path) -> dict[str, dict]:
    """Parse ``output.jsonl`` and ``errors.jsonl`` into {custom_id: parsed result}."""
    results = {}
    for kind in ("output", "errors"):
        path = run_dir / f"{kind}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if record["custom_id"] in results:
                    raise ValueError(f"Duplicate result ID: {record['custom_id']}")
                results[record["custom_id"]] = parse_result(record)
    return results


def write_annotations(
    output: Path, state: dict, results: dict[str, dict], origins: dict[str, str], missing_error: str
) -> int:
    """Write the source rows plus one block of annotation columns per judged text.

    Args:
        output: CSV path (written atomically).
        state: run state (``rows``, ``fields``, ``column``, ``skipped``).
        results: {custom_id: parsed result} (see :func:`parse_result`).
        origins: {custom_id: batch or recovery ID} for the ``*_batch_id`` column.
        missing_error: error text for requests with no result.

    Returns:
        Number of valid labels.
    """
    valid = 0
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=state["fields"] + output_fields(state["column"]))
        writer.writeheader()
        for i, row in enumerate(state["rows"]):
            additions: dict[str, Any] = {}
            for _, prefix in targets(state["column"]):
                key = request_key(i, prefix)

                # skipped, judged or missing
                extra = dict.fromkeys(ANNOTATION_FIELDS, "")
                if key in state["skipped"]:
                    extra["annotation_status"] = state["skipped"][key]
                elif key in results:
                    extra.update(results[key])
                    valid += extra["annotation_status"] == "ok"
                else:
                    extra.update(annotation_status="missing_result", annotation_error=missing_error)
                extra["annotation_batch_id"] = origins[key]
                additions.update({output_name(name, prefix): value for name, value in extra.items()})

            # flag label changes between the japanese and english text
            if state["column"] == "both":
                additions["label_changed"] = ""
                if additions["ja_status"] == additions["grok_status"] == "ok":
                    additions["label_changed"] = "YES" if additions["ja_label"] != additions["grok_label"] else "NO"
            writer.writerow({**row, **additions})
    temporary.replace(output)
    return valid


def merge_run(run_dir: Path, state: dict, batch_id: str, batch_status: str, output: Path | None = None) -> None:
    """Merge saved batch output files into ``annotated_posts.csv`` (or ``output``)."""
    output = output or run_dir / "annotated_posts.csv"
    results = load_results(run_dir)

    # every result id must belong to this run
    expected = {
        request_key(i, prefix) for i in range(len(state["rows"])) for _, prefix in targets(state["column"])
    } - set(state["skipped"])
    if set(results) - expected:
        raise ValueError("Unexpected result IDs; refusing to merge.")
    origins = {
        request_key(i, prefix): batch_id for i in range(len(state["rows"])) for _, prefix in targets(state["column"])
    }
    apply_recoveries(run_dir, state, results, origins)

    valid = write_annotations(
        output, state, results, origins, f"No result; batch status={batch_status}. See batch_status.json."
    )
    LOGGER.info("Saved %s: %d valid labels; %d unsuccessful requests.", output, valid, len(expected) - valid)


# ----------------------------------------------------------------------------- recovery (paid)


def request_bodies(run_dir: Path) -> dict[str, dict]:
    """{custom_id: request body} from the uploaded ``requests.jsonl``."""
    lines = (run_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    return {r["custom_id"]: r["body"] for r in (json.loads(line) for line in lines if line.strip())}


def recovery_name(custom_id: str) -> str:
    return hashlib.sha256(custom_id.encode("utf-8")).hexdigest()[:24]


def apply_recoveries(run_dir: Path, state: dict, results: dict[str, dict], origins: dict[str, str]) -> None:
    """Replace failed results in place with valid online retries from ``recovery/*.json``."""
    if not (run_dir / "recovery").is_dir():
        return
    bodies = request_bodies(run_dir)
    for path in sorted((run_dir / "recovery").glob("*.json")):
        saved = load_json(path)
        key = saved["custom_id"]
        if saved["original_batch_id"] != state["batch_id"] or saved["body"] != bodies.get(key):
            raise ValueError(f"Recovery does not match this run's request: {path}")
        if results.get(key, {}).get("annotation_status") == "ok":
            raise ValueError(f"Recovery would replace a valid result: {path}")

        # a retry without a valid label keeps the original failure
        if not saved.get("response"):
            continue
        parsed = parse_result({"response": {"status_code": 200, "body": saved["response"]}})
        if parsed["annotation_status"] == "ok":
            results[key] = parsed
            origins[key] = "online-recovery:" + saved["response"].get("id", path.stem)


def recover(run_dir: Path, max_failures: int | None = None) -> None:
    """Retry each failed or missing batch request once, online, with the identical body.

    At most ``max_failures`` requests are retried (default: 5% of the run); if more failed,
    resubmit them as a new batch instead. A retry that also fails keeps the original failure.
    """
    state = load_json(run_dir / "state.json")
    status = load_json(run_dir / "batch_status.json") if (run_dir / "batch_status.json").exists() else {}
    if status.get("status") not in TERMINAL_STATUSES:
        raise ValueError("Collect a finished batch before retrying.")

    # failed requests not yet retried, up to the cap
    results = load_results(run_dir)
    origins = dict.fromkeys(results, state["batch_id"])
    apply_recoveries(run_dir, state, results, origins)
    expected = [
        request_key(i, prefix)
        for i in range(len(state["rows"]))
        for _, prefix in targets(state["column"])
        if request_key(i, prefix) not in state["skipped"]
    ]
    recovery = run_dir / "recovery"
    recovery.mkdir(exist_ok=True)
    pending = []
    for key in expected:
        name = recovery_name(key)
        if results.get(key, {}).get("annotation_status") == "ok" or (recovery / (name + ".json")).exists():
            continue
        if (recovery / (name + ".started")).exists():
            raise ValueError("Earlier retry outcome uncertain; inspect before retrying.")
        pending.append(key)
    cap = max_failures if max_failures is not None else max(1, len(expected) // 20)
    if len(pending) > cap:
        raise ValueError(f"{len(pending)} failed requests exceed the retry cap of {cap}; resubmit them as a batch.")

    bodies = request_bodies(run_dir)
    client = api_client()
    recovered = 0
    for key in pending:
        # same body (model, prompt, settings), sent to the regular chat completions api
        audit = {
            "custom_id": key,
            "original_batch_id": state["batch_id"],
            "body": bodies[key],
            "endpoint": "/v1/chat/completions",
            "mode": "online_recovery",
            "original_error": results.get(key, {}).get("annotation_error", "no result in the batch output"),
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        save_state(recovery / (recovery_name(key) + ".started"), audit)
        # any api failure is recorded, not retried again
        try:
            audit["response"] = client.chat.completions.create(**bodies[key]).model_dump(mode="json")
        except Exception as exc:
            audit["response"], audit["error"] = None, str(exc)
        audit["completed_at"] = datetime.now(timezone.utc).isoformat()
        save_state(recovery / (recovery_name(key) + ".json"), audit)
        parsed = parse_result({"response": {"status_code": 200, "body": audit["response"] or {}}})
        if parsed["annotation_status"] == "ok":
            recovered += 1
        else:
            LOGGER.warning("Retry of %s has no valid label: %s", key, audit.get("error", parsed["annotation_error"]))
    LOGGER.info("Recovered %d of %d failed requests.", recovered, len(pending))
    merge_run(run_dir, state, state["batch_id"], status["status"])
