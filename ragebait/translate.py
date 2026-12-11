"""Google Cloud Translation (v3 ``translateText``) of the Japanese posts: prepare -> run -> collect.

``prepare`` (offline) freezes a source snapshot and request files of at most 5,000 characters,
one post per input string. ``run`` sends each request without a saved response. A request
the API rejects (HTTP error, recorded in ``<name>.error``) is retried on the next ``run``, up to
``MAX_ATTEMPTS`` times; after that its posts are marked ``failed``. A ``.started`` marker without
a response means the outcome is unknown (e.g. a timeout); ``run`` refuses to resend it unless
``retry_uncertain`` is set, since the first request may already have been billed.
``collect`` (offline) joins the responses into ``translated_posts.csv``; posts of a failed request
get status ``failed`` and are left out of the later analyses.

Later steps check the snapshot columns of the source, not its file hash, so rewriting the source
with new labels (10_aggregate_judgments.py) keeps the saved translations valid.
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ragebait import config
from ragebait.gcloud import Cloud
from ragebait.io_utils import load_json, read_csv, resolve_recorded_path, save_json, sha256_bytes

LOGGER = logging.getLogger(__name__)
SNAPSHOT_FIELDS = ["tweet_id", "url", "original_ja", "grok_translation", "status", "error"]
MAX_REQUEST_CHARACTERS = 5000
LOCATIONS = {"nmt": "global", "tllm": "us-central1"}  # Translation LLM is regional
MAX_ATTEMPTS = 2  # rejected requests are sent at most twice


class TranslationSystem:
    """Model names, paths and endpoint for one Google system."""

    def __init__(self, system: str, data_root: Path, project: str, project_number: str):
        if system not in config.TRANSLATION_MODELS:
            raise ValueError("Unknown translation system.")
        self.prefix = "google_" + system
        self.data_root = data_root
        self.destination = data_root / ("translation_" + self.prefix)
        self.location = LOCATIONS[system]
        model_path = f"locations/{self.location}/models/{config.TRANSLATION_MODELS[system]}"
        self.project = project
        self.model = f"projects/{project}/{model_path}"

        # responses may name the model by project number instead of project ID
        self.canonical_model = f"projects/{project_number}/{model_path}" if project_number else self.model
        self.endpoint = (
            f"https://translation.googleapis.com/v3/projects/{project}/locations/{self.location}:translateText"
        )


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_batches(rows: list[dict], max_chars: int = MAX_REQUEST_CHARACTERS) -> list[list[dict]]:
    """Greedy, order-preserving grouping of posts into requests of at most ``max_chars`` characters."""
    batches, batch, size = [], [], 0
    for row in rows:
        length = len(row["original_ja"])
        if length > max_chars:
            raise ValueError("Single input exceeds configured request limit.")
        if batch and size + length > max_chars:
            batches.append(batch)
            batch, size = [], 0
        batch.append(row)
        size += length
    if batch:
        batches.append(batch)
    return batches


def request_payload(system: TranslationSystem, batch: list[dict]) -> bytes:
    """``translateText`` body: plain-text Japanese to English, no glossary or context."""
    body = {
        "sourceLanguageCode": "ja",
        "targetLanguageCode": "en",
        "mimeType": "text/plain",
        "model": system.model,
        "contents": [r["original_ja"] for r in batch],
    }
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


def validate_response(system: TranslationSystem, response: dict, n: int) -> list[dict]:
    """Check one response has ``n`` nonempty translations from the requested model."""
    translations = response.get("translations", [])
    if len(translations) != n:
        raise ValueError("Response count differs from request count.")
    for item in translations:
        if not isinstance(item.get("translatedText"), str) or not item["translatedText"].strip():
            raise ValueError("Empty or malformed translation.")
        if item.get("model") not in {system.model, system.canonical_model}:
            raise ValueError("Unexpected translation model in response.")
    return translations


def source_rows(source: Path) -> list[dict]:
    """The snapshot columns of the source rows."""
    return [{k: r[k] for k in SNAPSHOT_FIELDS} for r in read_csv(source)]


def prepare(system: TranslationSystem, source: Path) -> None:
    """Freeze the cohort snapshot and request files (offline).

    The source must lie under the data root; its path is recorded relative to it, so the data
    folder can be moved between steps.
    """
    try:
        recorded_source = source.resolve().relative_to(system.data_root.resolve()).as_posix()
    except ValueError:
        raise ValueError(f"Source must be under the data root: {source}") from None

    # cohort must be complete before any request is built
    raw = source.read_bytes()
    rows = source_rows(source)
    if len({r["tweet_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate post IDs.")
    if any(
        not r["original_ja"].strip() or not r["grok_translation"].strip() or r["status"] != "extracted" for r in rows
    ):
        raise ValueError("Incomplete source pair.")

    # already prepared: only check the source texts and model
    destination = system.destination
    if destination.exists():
        state = load_json(destination / "state.json")
        if rows != read_csv(destination / "source_snapshot.csv") or state["model"] != system.model:
            raise ValueError("Source texts or model changed after preparation.")
        LOGGER.info("Already prepared; source texts verified.")
        return

    # snapshot of the source rows
    (destination / "requests").mkdir(parents=True)
    (destination / "responses").mkdir()
    with (destination / "source_snapshot.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SNAPSHOT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    # one request file per batch
    manifest = []
    for i, batch in enumerate(make_batches(rows)):
        payload = request_payload(system, batch)
        name = f"{i:03d}.json"
        (destination / "requests" / name).write_bytes(payload)
        manifest.append(
            {
                "name": name,
                "tweet_ids": [r["tweet_id"] for r in batch],
                "characters": sum(len(r["original_ja"]) for r in batch),
                "sha256": sha256_bytes(payload),
            }
        )

    # run settings and batch hashes
    save_json(
        destination / "state.json",
        {
            "project": system.project,
            "model": system.model,
            "endpoint": system.endpoint,
            "source_path": recorded_source,
            "source_sha256": sha256_bytes(raw),
            "source_snapshot_sha256": sha256_bytes((destination / "source_snapshot.csv").read_bytes()),
            "n_posts": len(rows),
            "source_characters": sum(len(r["original_ja"]) for r in rows),
            "prepared_at": now(),
            "source_language": "ja",
            "target_language": "en",
            "mime_type": "text/plain",
            "normalization": "none; exact saved Japanese input",
            "context": "none",
            "glossary": "none",
            "batches": manifest,
        },
        atomic=True,
    )
    LOGGER.info("Prepared %d posts in %d requests.", len(rows), len(manifest))


def failed_attempts(destination: Path, name: str) -> list[dict]:
    """Recorded HTTP errors of one request."""
    path = destination / "responses" / (name + ".error")
    return load_json(path)["attempts"] if path.exists() else []


def run(system: TranslationSystem, limit: int | None = None, retry_uncertain: bool = False) -> None:
    """Send every request without a saved response (paid), then collect."""
    # source and snapshot must be unchanged
    destination = system.destination
    state = load_json(destination / "state.json")
    if state["model"] != system.model:
        raise ValueError("Wrong configured model.")
    source = resolve_recorded_path(state["source_path"], system.data_root)
    if source_rows(source) != read_csv(destination / "source_snapshot.csv"):
        raise ValueError("Source texts changed.")
    if sha256_bytes((destination / "source_snapshot.csv").read_bytes()) != state["source_snapshot_sha256"]:
        raise ValueError("Snapshot changed.")

    # skip batches that already have a valid response
    pending = []
    for batch in state["batches"]:
        payload = (destination / "requests" / batch["name"]).read_bytes()
        if sha256_bytes(payload) != batch["sha256"]:
            raise ValueError("Prepared request changed.")
        response_path = destination / "responses" / batch["name"]
        if response_path.exists():
            saved = load_json(response_path)
            if saved["request_sha256"] != batch["sha256"]:
                raise ValueError("Response/request mismatch.")
            validate_response(system, saved["response"], len(batch["tweet_ids"]))
            continue

        # rejected too often: its posts stay untranslated
        if len(failed_attempts(destination, batch["name"])) >= MAX_ATTEMPTS:
            continue

        # a started marker without a response means the outcome is unknown
        if (destination / "responses" / (batch["name"] + ".started")).exists() and not retry_uncertain:
            raise ValueError(
                f"Uncertain earlier request {batch['name']}; check billing, then rerun with --retry-uncertain."
            )
        pending.append((batch, payload))

    # send the pending requests
    pending = pending[:limit] if limit is not None else pending
    cloud = Cloud() if pending else None
    for batch, payload in pending:
        name, started = batch["name"], now()

        # mark as started before sending, so a crash is never retried blindly
        save_json(
            destination / "responses" / (name + ".started"),
            {"request_sha256": batch["sha256"], "started_at": started},
            atomic=True,
        )
        request = Request(
            state["endpoint"],
            data=payload,
            headers={
                "Authorization": "Bearer " + cloud.token,
                "Content-Type": "application/json; charset=utf-8",
                "x-goog-user-project": system.project,
            },
        )

        # http errors are recorded with the token redacted; the outcome is known, so the marker goes
        try:
            with urlopen(request, timeout=180) as response:
                result = json.load(response)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").replace(cloud.token, "[REDACTED]")
            attempts = failed_attempts(destination, name) + [{"http_status": exc.code, "detail": detail, "time": now()}]
            save_json(destination / "responses" / (name + ".error"), {"attempts": attempts}, atomic=True)
            (destination / "responses" / (name + ".started")).unlink()
            LOGGER.warning(
                "Translation HTTP %d for %s (attempt %d of %d).", exc.code, name, len(attempts), MAX_ATTEMPTS
            )
            continue
        except (URLError, TimeoutError) as exc:
            LOGGER.warning("No response for %s (%s); outcome unknown, marker kept.", name, exc)
            continue

        # save and check the response
        save_json(
            destination / "responses" / name,
            {"request_sha256": batch["sha256"], "started_at": started, "completed_at": now(), "response": result},
            atomic=True,
        )
        validate_response(system, result, len(batch["tweet_ids"]))
        LOGGER.info("Translated batch %s: %d posts", name, len(batch["tweet_ids"]))
    collect(system)


def collect(system: TranslationSystem, output_folder: Path | None = None) -> None:
    """Join saved responses to the snapshot as ``translated_posts.csv`` (offline).

    ``output_folder`` (default: the run folder) receives the CSV and ``translation_audit.json``.
    """
    destination, prefix = system.destination, system.prefix
    output_folder = output_folder or destination
    state = load_json(destination / "state.json")

    # translations from every saved response; posts of requests rejected MAX_ATTEMPTS times failed
    results, failed = {}, set()
    for batch in state["batches"]:
        path = destination / "responses" / batch["name"]
        if not path.exists():
            if len(failed_attempts(destination, batch["name"])) >= MAX_ATTEMPTS:
                failed.update(batch["tweet_ids"])
            continue
        saved = load_json(path)
        if saved["request_sha256"] != batch["sha256"]:
            raise ValueError("Response/request mismatch.")
        for ident, item in zip(
            batch["tweet_ids"], validate_response(system, saved["response"], len(batch["tweet_ids"]))
        ):
            if ident in results:
                raise ValueError("Duplicate response ID.")
            results[ident] = {
                prefix + "_translation": item["translatedText"],
                prefix + "_status": "ok",
                prefix + "_model": item["model"],
                prefix + "_translated_at": saved["completed_at"],
            }

    # write the snapshot with translations; missing ones stay pending
    rows = read_csv(destination / "source_snapshot.csv")
    fields = SNAPSHOT_FIELDS + [prefix + "_" + s for s in ("translation", "status", "model", "translated_at")]
    output = output_folder / "translated_posts.csv"
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            status = "failed" if row["tweet_id"] in failed else "pending"
            writer.writerow({**row, **results.get(row["tweet_id"], {prefix + "_status": status})})
    temporary.replace(output)

    # audit record
    save_json(
        output_folder / "translation_audit.json",
        {
            "n_posts": len(rows),
            "translated": len(results),
            "pending": len(rows) - len(results) - len(failed),
            **({"failed": len(failed)} if failed else {}),
            "collected_at": now(),
            "output_sha256": sha256_bytes(output.read_bytes()),
            "source_sha256": state["source_sha256"],
            "model": system.model,
        },
        atomic=True,
    )
    LOGGER.info("Saved %s: %d/%d complete, %d failed.", output, len(results), len(rows), len(failed))
