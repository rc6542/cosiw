"""Online (one request at a time) judgments for the small frozen experiments.

Used by Experiment 2 (16-post and 20-post phrase swaps) and the 24-post prompt pilot. An
experiment folder holds ``manifest.json`` (models, settings, request orders), ``variants.csv``
(``variant_id``, ``text`` and optionally ``instruction`` = ja/en), ``prompt.txt`` and optionally
``prompt_en.txt``. Each response is cached as
``responses/<provider>/run_<repeat>/<variant_id>.json``:

    {provider, repeat, variant_id, model, request, request_sha256, started_at, mode,
     attempts, response, parsed, completed_at}

A valid cached label is never requested again. A ``.started`` guard file without a response
means the outcome of an earlier call is unknown, and the run stops.
"""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from ragebait import config
from ragebait.gcloud import Cloud, vertex_endpoint
from ragebait.io_utils import load_json, read_csv, require, save_json, sha256_bytes, sha256_file
from ragebait.llm.openai_batch import parse_result
from ragebait.llm.vertex_batch import parse_gemini

LOGGER = logging.getLogger(__name__)
PROVIDERS = ("gpt", "gemini")
ATTEMPTS = 2  # API failures are retried once; a valid label is never retried
RETRY_DELAY_SECONDS = 2


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_request(provider: str, model: str, text: str, temperature: float, reasoning_effort: str) -> dict:
    """Request body for one filled prompt (OpenAI chat completions or Vertex generateContent)."""
    if provider == "gpt":
        return {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "temperature": temperature,
            "reasoning_effort": reasoning_effort,
        }
    return {"contents": [{"role": "user", "parts": [{"text": text}]}], "generationConfig": {"temperature": temperature}}


def request_sha256(request: dict) -> str:
    """Fingerprint stored with each cached response."""
    return sha256_bytes(json.dumps(request, ensure_ascii=False, sort_keys=True).encode())


def parse_saved(provider: str, response: dict) -> dict[str, str]:
    """Re-parse a cached raw response with the batch parsers."""
    if provider == "gpt":
        return parse_result({"response": {"status_code": 200, "body": response}})
    return parse_gemini({"response": response})


def load_experiment(root: Path) -> tuple[dict, dict[str, dict], dict[str, str]]:
    """Load and hash-check a frozen experiment folder.

    Returns:
        (manifest, {variant_id: variant row}, {instruction language: prompt text})
    """
    manifest = load_json(root / "manifest.json")
    require(sha256_file(root / "variants.csv") == manifest["variants_sha256"], "variants.csv changed")
    prompts = {"ja": (root / "prompt.txt").read_text(encoding="utf-8")}
    require(sha256_bytes(prompts["ja"].encode()) == manifest["prompt_sha256"], "prompt.txt changed")
    if "english_prompt_sha256" in manifest:
        prompts["en"] = (root / "prompt_en.txt").read_text(encoding="utf-8")
        require(sha256_bytes(prompts["en"].encode()) == manifest["english_prompt_sha256"], "prompt_en.txt changed")

    # variant table and call count must match the manifest
    variants = {r["variant_id"]: r for r in read_csv(root / "variants.csv")}
    require(len(variants) == manifest["variants"], "Variant count differs from manifest")
    require(
        len(variants) * manifest["repeats_per_provider"] == manifest["planned_calls_per_provider"],
        "Planned call count differs from manifest",
    )
    return manifest, variants, prompts


def variant_request(provider: str, manifest: dict, variant: dict, prompts: dict[str, str]) -> dict:
    """The exact request for one variant under the manifest's settings."""
    text = prompts[variant.get("instruction", "ja")].replace("{{POST_TEXT}}", variant["text"])
    return build_request(
        provider,
        manifest["models"][provider],
        text,
        manifest["temperature"],
        manifest.get("gpt_reasoning_effort", config.GPT_REASONING_EFFORT),
    )


class Caller:
    """Sends one request to the provider; secrets are redacted from saved errors."""

    def __init__(self, provider: str, project: str) -> None:
        self.provider = provider
        self.secret = os.environ.get("OPENAI_API_KEY", "")
        if provider == "gpt":
            if not self.secret:
                raise ValueError("OPENAI_API_KEY must be set in the environment.")
            from openai import OpenAI

            self.client = OpenAI(api_key=self.secret, max_retries=0, timeout=120)
        else:
            if not project:
                raise ValueError("Set RAGEBAIT_GCP_PROJECT or pass --project.")
            self.cloud = Cloud()
            self.project = project

    def __call__(self, request: dict, model: str) -> tuple[dict, dict[str, str]]:
        if self.provider == "gpt":
            body = self.client.chat.completions.create(**request).model_dump(mode="json")
            return body, parse_result({"response": {"status_code": 200, "body": body}})
        url = (
            vertex_endpoint("global")
            + f"projects/{self.project}/locations/global/publishers/google/models/{model}:generateContent"
        )
        body = self.cloud.call(url, request)
        return body, parse_gemini({"response": body})

    def redact(self, text: str) -> str:
        if self.secret:
            text = text.replace(self.secret, "[REDACTED]")
        if self.provider == "gemini":
            text = text.replace(self.cloud.token, "[REDACTED]")
        return text


def evaluate_one(
    caller: Caller,
    folder: Path,
    provider: str,
    repeat: int,
    variant_id: str,
    request: dict,
    model: str,
    retry_errors: bool,
) -> str:
    """Return the annotation status for one (variant, repeat), calling the API only if needed."""
    folder.mkdir(parents=True, exist_ok=True)
    destination, guard = folder / f"{variant_id}.json", folder / f"{variant_id}.started"
    fingerprint = request_sha256(request)
    retrying, prior_attempts = False, 0

    # a saved response is reused unless it is an error being retried
    if destination.exists():
        saved = load_json(destination)
        require(saved["request_sha256"] == fingerprint, f"Cached response/request mismatch: {variant_id}")
        if not (retry_errors and saved["parsed"]["annotation_status"] == "error" and saved["response"] == {}):
            return saved["parsed"]["annotation_status"]
        retrying, prior_attempts = True, saved["attempts"]
        (folder / "errors").mkdir(exist_ok=True)
        archive = folder / "errors" / f"{variant_id}.failed_response_{prior_attempts}.json"
        if not archive.exists():
            save_json(archive, saved, atomic=True)

    # a guard without a response means an earlier call has an unknown outcome
    if guard.exists() and not retrying:
        raise ValueError(f"An earlier request has an unknown outcome: {variant_id}")

    # write the guard before calling the api
    audit = {
        "provider": provider,
        "repeat": repeat,
        "variant_id": variant_id,
        "model": model,
        "request": request,
        "request_sha256": fingerprint,
        "started_at": now(),
        "mode": "online",
        "attempts": 0,
    }
    save_json(guard, audit, atomic=True)

    # call, retrying once after a failure
    for attempt in range(1, ATTEMPTS + 1):
        audit["attempts"] = prior_attempts + attempt
        try:
            body, parsed = caller(request, model)
        except Exception as exc:  # noqa: BLE001 - any API failure is recorded and retried once
            (folder / "errors").mkdir(exist_ok=True)
            save_json(
                folder / "errors" / f"{variant_id}.attempt_{prior_attempts + attempt}.json",
                {"time": now(), "error": caller.redact(str(exc))},
            )
            if attempt < ATTEMPTS:
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            body = {}
            parsed = {
                "annotation_status": "error",
                "annotation_label": "",
                "annotation_error": "API call failed twice; see saved errors.",
            }

        audit.update(response=body, parsed=parsed, completed_at=now())
        save_json(destination, audit, atomic=True)
        return parsed["annotation_status"]
    raise AssertionError("unreachable")


def run(
    root: Path, provider: str, workers: int = 4, retry_errors: bool = False, project: str = config.GCP_PROJECT
) -> None:
    """Judge every variant ``repeats_per_provider`` times in the manifest's frozen order.

    Raises:
        ValueError: if any label is invalid after the run.
    """
    require(1 <= workers <= 8, "workers must be between 1 and 8")
    manifest, variants, prompts = load_experiment(root)
    repeats = manifest["repeats_per_provider"]

    # each frozen order must cover every variant once
    for repeat in range(1, repeats + 1):
        order = manifest["orders"][f"{provider}_{repeat}"]
        require(len(order) == len(variants) and set(order) == set(variants), "Invalid frozen request order")

    caller = Caller(provider, project)
    model = manifest["models"][provider]
    expected = manifest["planned_calls_per_provider"]
    total = valid = 0
    LOGGER.info("%s: %d texts x %d repeats = %d planned labels", provider, len(variants), repeats, expected)

    # one pass per repeat, in the frozen order
    for repeat in range(1, repeats + 1):
        folder = root / "responses" / provider / f"run_{repeat}"
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    evaluate_one,
                    caller,
                    folder,
                    provider,
                    repeat,
                    vid,
                    variant_request(provider, manifest, variants[vid], prompts),
                    model,
                    retry_errors,
                )
                for vid in manifest["orders"][f"{provider}_{repeat}"]
            ]
            for future in as_completed(futures):
                total += 1
                valid += future.result() == "ok"
                if total % 10 == 0 or total == expected:
                    LOGGER.info("%s: %d/%d saved, %d valid", provider, total, expected, valid)

    if valid != expected:
        raise ValueError(f"{expected - valid} labels are invalid; inspect the saved responses.")
