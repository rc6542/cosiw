"""Experiment 3: Japanese vs English instructions on every post (prepare / run / status).

Each post contributes its Japanese text and one English translation; the translator is assigned
so that each contributes 519 posts. The 24 prompt-pilot posts keep their pilot translator; the
rest are sorted, shuffled with ``random.Random(seed)`` and assigned round-robin. Every
(text, instruction language) is judged 3 times by each provider.

Judgments already collected are reused instead of re-requested:
  * pilot posts: all 3 runs of every condition (analysis/week_final/condition_votes.csv);
  * other posts, Japanese instructions: the 3 historical GPT runs and the 1 historical Gemini run.
New batches (8): gpt_en_{1,2,3}, gemini_ja_{2,3}, gemini_en_{1,2,3}. Each shuffles the fresh
texts with ``random.Random(f"{seed}-{batch name}")``.

Output folder: analysis/instruction_language_full/ (assignment.csv, reused_votes.csv,
manifest.json, one folder per batch, status.json, <provider>_paired_results.csv).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ragebait import cli, config
from ragebait.io_utils import csv_bytes, freeze, load_json, read_csv, require, save_json, sha256_bytes, sha256_file
from ragebait.llm import openai_batch, vertex_batch
from ragebait.prompts import english_prompt, japanese_prompt
from ragebait.stats import exact_mcnemar_p_comb

LOGGER = logging.getLogger("prompt_language")
FOLDER = "analysis/instruction_language_full"
PILOT = "analysis/week_final"
COHORT = "analysis/three_translators"
SYSTEMS = config.TRANSLATORS
PROVIDERS = ("gpt", "gemini")
RUNS = 3
POLL_SECONDS = 45


def table_bytes(rows: list[dict]) -> bytes:
    """CSV format of this study: UTF-8 without BOM, LF line endings."""
    return csv_bytes(rows, list(rows[0]), bom=False, lineterminator="\n")


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


@contextmanager
def exclusive(folder: Path, name: str) -> Iterator[None]:
    """OS-level lock, released automatically if the process dies (two providers may run at once)."""
    with (folder / f".{name}.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def batches() -> Iterator[tuple[str, str, int]]:
    """(provider, instruction language, repeat) of every batch that needs new judgments."""
    for provider in PROVIDERS:
        for instruction in ("ja", "en"):
            for repeat in range(1, RUNS + 1):
                if instruction == "en" or (provider == "gemini" and repeat > 1):
                    yield provider, instruction, repeat


def batch_name(provider: str, instruction: str, repeat: int) -> str:
    return f"{provider}_{instruction}_{repeat}"


# ============================================================================ prepare


def assign_translators(posts: dict[str, dict], kept: dict[str, str], seed: int) -> dict[str, str]:
    """Pilot posts keep their translator; the rest are shuffled and assigned round-robin."""
    remaining = sorted(posts.keys() - kept.keys())
    random.Random(seed).shuffle(remaining)
    return kept | {tid: SYSTEMS[i % 3] for i, tid in enumerate(remaining)}


def reused_and_fresh(
    data_root: Path, assignment: dict[str, str], kept: dict[str, str]
) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (units, reused votes, fresh texts needing new judgments)."""
    # cohort, archived votes and pilot votes
    posts = {r["tweet_id"]: r for r in read_csv(data_root / COHORT / "paired_posts.csv")}
    historic = {
        (r["tweet_id"], r["translator"]): r for r in read_csv(data_root / COHORT / "robustness/paired_votes.csv")
    }
    variants = [r for r in read_csv(data_root / PILOT / "variants.csv") if r["condition"] == "prompt"]
    pilot_ids = {(r["tweet_id"], r["system"], r["instruction"]): r for r in variants}
    pilot_votes = {(r["provider"], r["variant"]): r for r in read_csv(data_root / PILOT / "condition_votes.csv")}

    # reuse archived (and pilot) votes; everything else needs new judgments
    units, reuse, fresh = [], [], []
    for tid, system in sorted(assignment.items()):
        post, baseline = posts[tid], historic[tid, system]
        units.append(dict(tweet_id=tid, system=system, pilot=int(tid in kept)))
        for lang, version, text in (("ja", "ja", post["original_ja"]), ("en", system, post[f"{system}_translation"])):
            for provider in PROVIDERS:
                # archived votes must reproduce the saved majority
                archive = (
                    [baseline[f"{lang}_gpt_run_{i}_label"] for i in (1, 2, 3)]
                    if provider == "gpt"
                    else [baseline[f"{lang}_gemini_label"]]
                )
                require(all(v in config.LABELS for v in archive), f"Invalid historical label: {tid}")
                require(
                    ("YES" if archive.count("YES") > len(archive) / 2 else "NO") == post[f"{provider}_{version}"],
                    f"Historical majority mismatch: {tid}",
                )

                # pilot posts reuse the pilot votes for both instructions
                for instruction in ("ja", "en") if tid in kept else ("ja",):
                    labels = archive
                    if tid in kept:
                        variant = pilot_ids[tid, version, instruction]
                        require(variant["text"] == text, f"Pilot text differs: {tid}")
                        labels = pilot_votes[provider, variant["variant_id"]]["votes"].split("/")
                        require(
                            len(labels) == RUNS and all(v in config.LABELS for v in labels),
                            f"Incomplete pilot votes: {tid}",
                        )
                    for repeat, label in enumerate(labels, 1):
                        reuse.append(
                            dict(
                                tweet_id=tid,
                                system=system,
                                text_language=lang,
                                provider=provider,
                                instruction=instruction,
                                repeat=repeat,
                                label=label,
                                origin="pilot" if tid in kept else "historical",
                            )
                        )

            # other posts need new judgments
            if tid not in kept:
                fresh.append(dict(tweet_id=tid, system=system, text_language=lang, text=text))
    return units, reuse, fresh


def prepare_batch(
    folder: Path,
    provider: str,
    instruction: str,
    repeat: int,
    items: list[dict],
    template: str,
    seed: int,
    model: str,
    temperature: float,
    reasoning_effort: str,
) -> None:
    """Write one batch folder (requests.jsonl, state.json, prompt.txt); an existing one must match."""
    # request order is shuffled per batch
    name = batch_name(provider, instruction, repeat)
    items = sorted(items, key=lambda r: (r["tweet_id"], r["text_language"]))
    random.Random(f"{seed}-{name}").shuffle(items)
    _, skipped, raw = openai_batch.build_requests(items, "text", template, model, temperature, reasoning_effort)
    require(not skipped, f"Empty texts in {name}")
    order = [{k: row[k] for k in ("tweet_id", "system", "text_language")} for row in items]

    # gemini batches convert the same requests
    prompt_ids = {}
    if provider == "gemini":
        raw, prompt_ids = vertex_batch.build_requests(
            raw, {"requests_sha256": sha256_bytes(raw), "rows": order, "column": "text", "skipped": {}}
        )

    # an existing batch must match exactly
    run = folder / name
    if run.is_dir():
        state = load_json(run / "state.json")
        require(
            state["requests_sha256"] == sha256_bytes(raw)
            and (run / "requests.jsonl").read_bytes() == raw
            and state["rows"] == order,
            f"Prepared batch differs: {name}",
        )
        return

    # write into a staging folder, then rename
    stage = folder / f"{name}.preparing-{uuid.uuid4().hex}"
    stage.mkdir()
    state = dict(
        model=model,
        rows=order,
        fields=list(order[0]),
        column="text",
        skipped={},
        count=len(order),
        requests_sha256=sha256_bytes(raw),
        temperature=temperature,
        prompt_sha256=sha256_bytes(template.encode()),
        instruction=instruction,
        repeat=repeat,
    )
    if provider == "gemini":
        state.update(provider="vertex_ai", prompt_ids=prompt_ids, experiment_id=uuid.uuid4().hex)
    (stage / "requests.jsonl").write_bytes(raw)
    (stage / "state.json").write_bytes(json_bytes(state))
    (stage / "prompt.txt").write_bytes(template.encode())
    stage.rename(run)


def prepare(args: argparse.Namespace, folder: Path) -> None:
    # pilot posts and prompts must match the pilot experiment
    posts = {r["tweet_id"]: r for r in read_csv(args.data_root / COHORT / "paired_posts.csv")}
    variants = [r for r in read_csv(args.data_root / PILOT / "variants.csv") if r["condition"] == "prompt"]
    kept = {r["tweet_id"]: r["system"] for r in variants if r["system"] != "ja"}
    templates = {"ja": japanese_prompt(), "en": english_prompt()}
    for language, file in (("ja", "prompt.txt"), ("en", "prompt_en.txt")):
        require(
            (args.data_root / PILOT / file).read_text(encoding="utf-8") == templates[language],
            f"Pilot prompt differs: {file}",
        )

    # balanced translator assignment (sizes differ by at most one post)
    require(len(set(Counter(kept.values()).values())) == 1, "Unbalanced pilot")
    assignment = assign_translators(posts, kept, args.seed)
    sizes = Counter(assignment.values()).values()
    require(max(sizes) - min(sizes) <= 1, "Unbalanced translator assignment")

    # freeze the assignment and reused votes
    units, reuse, fresh = reused_and_fresh(args.data_root, assignment, kept)
    folder.mkdir(parents=True, exist_ok=True)
    freeze(folder / "assignment.csv", table_bytes(units))
    freeze(folder / "reused_votes.csv", table_bytes(reuse))
    models = {"gpt": args.gpt_model, "gemini": args.gemini_model}

    # one batch per provider, instruction and repeat
    for provider, instruction, repeat in batches():
        prepare_batch(
            folder,
            provider,
            instruction,
            repeat,
            fresh,
            templates[instruction],
            args.seed,
            models[provider],
            args.temperature,
            args.reasoning_effort,
        )

    # manifest with the hash of every batch
    planned = len(units) * 2 * 2 * len(PROVIDERS) * RUNS  # text language x instruction x provider x runs
    freeze(
        folder / "manifest.json",
        json_bytes(
            dict(
                seed=args.seed,
                posts=len(units),
                per_translator=dict(Counter(assignment.values())),
                pilot_posts=len(kept),
                planned_votes=planned,
                reused_votes=len(reuse),
                source_sha256=sha256_file(args.data_root / COHORT / "paired_posts.csv"),
                assignment_sha256=sha256_bytes(table_bytes(units)),
                reused_sha256=sha256_bytes(table_bytes(reuse)),
                batches={batch_name(*b): sha256_file(folder / batch_name(*b) / "requests.jsonl") for b in batches()},
            )
        ),
    )
    LOGGER.info("Prepared %d posts: %d reused votes, %d fresh texts per batch", len(units), len(reuse), len(fresh))


# ============================================================================ status


def batch_state(state: dict, collected: bool) -> str:
    if collected:
        return "collected"
    if state.get("batch_id"):
        return "submitted"
    return "check_provider" if state.get("submission_started") else "prepared"


def summarize(folder: Path, destination: Path) -> dict:
    """Count valid votes, write status.json and, once a provider is complete, its paired results."""
    # frozen files must be unchanged
    manifest = load_json(folder / "manifest.json")
    require(sha256_file(folder / "reused_votes.csv") == manifest["reused_sha256"], "reused_votes.csv changed")
    require(sha256_file(folder / "assignment.csv") == manifest["assignment_sha256"], "assignment.csv changed")
    assigned = {r["tweet_id"]: r["system"] for r in read_csv(folder / "assignment.csv")}
    votes: dict[tuple, str] = {}

    # record one vote; duplicates and unexpected labels are errors
    def add(row: dict) -> None:
        key = (row["provider"], row["tweet_id"], row["text_language"], row["instruction"], int(row["repeat"]))
        require(
            key not in votes and row["label"] in config.LABELS and row["system"] == assigned[row["tweet_id"]],
            f"Invalid or duplicate vote: {key}",
        )
        votes[key] = row["label"]

    # reused votes, then every collected batch
    for row in read_csv(folder / "reused_votes.csv"):
        add(row)
    status = {}
    for provider, instruction, repeat in batches():
        name = batch_name(provider, instruction, repeat)
        state = load_json(folder / name / "state.json")
        require(manifest["batches"][name] == state["requests_sha256"], f"Batch changed: {name}")
        result = folder / name / "annotated_posts.csv"
        valid = 0
        if result.is_file():
            output = read_csv(result)
            require(len(output) == len(state["rows"]), f"Row count differs: {name}")
            for row, expected in zip(output, state["rows"]):
                require(all(row[k] == v for k, v in expected.items()), f"Row order differs: {name}")
                if row["annotation_status"] == "ok":
                    add(
                        dict(
                            row,
                            provider=provider,
                            instruction=instruction,
                            repeat=repeat,
                            label=row["annotation_label"],
                        )
                    )
                    valid += 1
        status[name] = dict(valid=valid, expected=state["count"], state=batch_state(state, result.exists()))

    # paired results for each provider whose batches are all collected; posts missing a vote are left out
    comparisons = {}
    destination.mkdir(parents=True, exist_ok=True)
    for provider in PROVIDERS:
        collected = all(status[batch_name(p, i, r)]["state"] == "collected" for p, i, r in batches() if p == provider)
        post_rows = []
        for tid, system in assigned.items():
            labels = {}
            for lang in ("ja", "en"):
                for instruction in ("ja", "en"):
                    values = [votes.get((provider, tid, lang, instruction, i)) for i in range(1, RUNS + 1)]
                    if None not in values:
                        labels[f"{lang}_{instruction}"] = "YES" if values.count("YES") >= 2 else "NO"

            # flip = label differs between japanese and english text
            if len(labels) == 4:
                flip_ja = labels["ja_ja"] != labels["en_ja"]
                flip_en = labels["ja_en"] != labels["en_en"]
                post_rows.append(
                    dict(
                        tweet_id=tid, system=system, **labels, flip_ja_prompt=int(flip_ja), flip_en_prompt=int(flip_en)
                    )
                )

        if collected and post_rows:
            # rewritten on each run: a later recovery of failed labels may add posts
            target = destination / f"{provider}_paired_results.tmp"
            target.write_bytes(table_bytes(post_rows))
            target.replace(destination / f"{provider}_paired_results.csv")
            removed = sum(r["flip_ja_prompt"] and not r["flip_en_prompt"] for r in post_rows)
            introduced = sum(r["flip_en_prompt"] and not r["flip_ja_prompt"] for r in post_rows)
            comparisons[provider] = dict(
                posts=len(post_rows),
                japanese_prompt_flips=sum(r["flip_ja_prompt"] for r in post_rows),
                english_prompt_flips=sum(r["flip_en_prompt"] for r in post_rows),
                removed=removed,
                introduced=introduced,
                paired_exact_p=exact_mcnemar_p_comb(removed, introduced),
            )
            if len(post_rows) < len(assigned):
                comparisons[provider]["excluded_missing_labels"] = len(assigned) - len(post_rows)

    # status summary
    planned = manifest["planned_votes"]
    summary = dict(
        expected=planned,
        valid=len(votes),
        pending=planned - len(votes),
        batches=status,
        complete_comparisons=comparisons,
    )
    save_json(destination / "status.json", summary, atomic=True)
    LOGGER.info("Valid votes %d/%d; complete comparisons: %s", len(votes), planned, sorted(comparisons))
    return status


# ============================================================================ run (paid API)


def run_provider(folder: Path, provider: str, wait: bool, project: str, bucket: str, location: str) -> None:
    """Submit every batch of one provider once, then collect until all are finished."""
    names = [batch_name(*b) for b in batches() if b[0] == provider]
    manifest = load_json(folder / "manifest.json")

    # submit each batch once
    for name in names:
        run_dir = folder / name
        state = load_json(run_dir / "state.json")
        require(
            sha256_file(run_dir / "requests.jsonl") == state["requests_sha256"] == manifest["batches"][name],
            f"Batch changed: {name}",
        )
        if not state.get("batch_id"):
            if provider == "gpt":
                openai_batch.submit(run_dir)
            else:
                vertex_batch.submit(run_dir, project, bucket, location)

    # collect until every batch is done
    while True:
        for name in names:
            if not (folder / name / "annotated_posts.csv").exists():
                (openai_batch if provider == "gpt" else vertex_batch).collect(folder / name)
        with exclusive(folder, "status"):
            status = summarize(folder, folder)
        if all(status[n]["state"] == "collected" for n in names):
            if any(status[n]["valid"] != status[n]["expected"] for n in names):
                raise RuntimeError("Some requests lack valid labels; check the batch outputs.")
            return
        if not wait:
            return
        time.sleep(POLL_SECONDS)


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("command", choices=("prepare", "status", "run"))
    parser.add_argument("--provider", choices=PROVIDERS, help="required for run")
    parser.add_argument("--wait", action="store_true", help="poll until the provider's batches finish")
    parser.add_argument("--seed", type=int, default=config.SEED_FOLLOWUP)
    parser.add_argument("--gpt-model", default=config.GPT_MODEL)
    parser.add_argument("--gemini-model", default=config.GEMINI_MODEL)
    parser.add_argument("--temperature", type=float, default=config.TEMPERATURE)
    parser.add_argument("--reasoning-effort", default=config.GPT_REASONING_EFFORT)
    parser.add_argument("--project", default=config.GCP_PROJECT, help="GCP project for Gemini")
    parser.add_argument("--bucket", default=config.GCS_BUCKET, help="gs://bucket for Gemini batch files")
    parser.add_argument("--location", default="global")
    args = parser.parse_args()
    cli.setup_logging()
    output_root = cli.resolve_output_root(
        args,
        {
            "seed": config.SEED_FOLLOWUP,
        },
    )

    # dispatch the command
    folder = output_root / FOLDER
    if args.command == "prepare":
        prepare(args, folder)
        with exclusive(folder, "status"):
            summarize(folder, folder)
    elif args.command == "status":
        source = args.data_root / FOLDER
        (output_root / FOLDER).mkdir(parents=True, exist_ok=True)
        with exclusive(source, "status"):
            summarize(source, output_root / FOLDER)
    else:
        if not args.provider:
            parser.error("run requires --provider")
        with exclusive(folder, args.provider):
            run_provider(folder, args.provider, args.wait, args.project, args.bucket, args.location)


if __name__ == "__main__":
    main()
