"""Experiment 2, step 4: freeze the reciprocal phrase-swap texts (16 posts) and request orders.

For each post, one span of translation A is replaced by the corresponding span of translation B
(and vice versa); all other characters stay identical. Each post yields four texts: A, A+B-span,
B, B+A-span (64 texts). Request order is shuffled per provider and repeat with
``random.Random(f"{seed}:{provider}:{repeat}")``.

A swap is skipped, with a warning, when its post is not among the selected cases (or is in
another sample group) or a span is not found; the skipped swaps are recorded in manifest.json.
Experiment IDs follow the row order of the swap file (p01-p16), so a skipped swap leaves a gap.

The swaps are read from ``--swaps`` (default: the paper's data/inputs/phrase_swaps.csv), one row
per post: tweet_id, group (blank: take it from the case selection), category, system_a, system_b,
span_a, span_b, occurrence_a, occurrence_b (zero-based occurrence of each span in its
translation) and rationale. A file other than the default is recorded in manifest.json.

Input:  analysis/extended_case_review/selected_cases.csv, the swap file
Output: analysis/translation_phrase_experiment/ contexts.csv, variants.csv, prompt.txt,
        manifest.json (all frozen: an existing file must match), PROTOCOL.md
"""

from __future__ import annotations

import logging
import random
from datetime import datetime, timezone
from pathlib import Path

from ragebait import cli, config
from ragebait.io_utils import csv_bytes, freeze, load_json, read_csv, require, save_json, sha256_bytes, sha256_file
from ragebait.prompts import japanese_prompt

LOGGER = logging.getLogger("prepare_phrase_swaps")
SOURCE = "analysis/extended_case_review/selected_cases.csv"
FOLDER = "analysis/translation_phrase_experiment"
PROVIDERS = ("gpt", "gemini")

# one phrase pair per post, chosen by the author from the case review and fixed before any new judgments
SWAPS = config.PROJECT_ROOT / "data/inputs/phrase_swaps.csv"
SWAP_FIELDS = (
    "tweet_id",
    "group",
    "category",
    "system_a",
    "system_b",
    "span_a",
    "span_b",
    "occurrence_a",
    "occurrence_b",
    "rationale",
)


def load_swaps(path: Path) -> list[tuple]:
    """Swap specs from a CSV with SWAP_FIELDS, as tuples in file order."""
    rows = read_csv(path)
    require(bool(rows) and set(SWAP_FIELDS) <= set(rows[0]), f"{path} needs the columns {', '.join(SWAP_FIELDS)}")
    specs = []
    for r in rows:
        require({r["system_a"], r["system_b"]} <= set(config.TRANSLATORS), f"Unknown translator: {r['tweet_id']}")
        specs.append(tuple(int(r[k]) if k.startswith("occurrence") else r[k] for k in SWAP_FIELDS))
    return specs


def locate(text: str, span: str, occurrence: int) -> int:
    """Start index of the ``occurrence``-th non-overlapping match of ``span`` in ``text``."""
    starts, position = [], 0
    while (position := text.find(span, position)) >= 0:
        starts.append(position)
        position += len(span)
    require(len(starts) > occurrence, f"Span {span!r} occurrence {occurrence} not found")
    return starts[occurrence]


def swap_problem(case: dict[str, str] | None, spec: tuple) -> str:
    """Why a swap cannot be built from these texts ("" if it can)."""
    tid, group, _, system_a, system_b, span_a, span_b, occ_a, occ_b, _ = spec
    if case is None:
        return "post not among the selected cases"
    if group and case["group"] != group:
        return f"post is in sample group {case['group']}, not {group}"
    for system, span, occurrence, donor, donor_span in (
        (system_a, span_a, occ_a, system_b, span_b),
        (system_b, span_b, occ_b, system_a, span_a),
    ):
        if case[f"{system}_translation"].count(span) <= occurrence:
            return f"span {span!r} not found in the {system} translation"
        if donor_span not in case[f"{donor}_translation"]:
            return f"span {donor_span!r} not found in the {donor} translation"
    return ""


def build_swaps(cases: dict[str, dict[str, str]], specs: list[tuple]) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (contexts: 4 texts per post, variants, skipped swaps); the paper has 16 and 64, none skipped."""
    contexts, variants, skipped = [], [], []
    for index, spec in enumerate(specs, 1):
        tid, group, category, system_a, system_b, span_a, span_b, occ_a, occ_b, rationale = spec
        require(span_a != span_b, f"Spec swaps identical spans: {tid}")
        experiment_id = f"p{index:02}"

        # skip a swap whose texts do not match (e.g. a different translation or case sample)
        problem = swap_problem(cases.get(tid), spec)
        if problem:
            LOGGER.warning("Skipping swap %s (%s): %s", experiment_id, tid, problem)
            skipped.append({"experiment_id": experiment_id, "tweet_id": tid, "reason": problem})
            continue
        case = cases[tid]
        group = group or case["group"]
        context = {
            "experiment_id": experiment_id,
            "tweet_id": tid,
            "group": group,
            "category": category,
            "system_a": system_a,
            "system_b": system_b,
            "span_a": span_a,
            "span_b": span_b,
            "occurrence_a_zero_based": occ_a,
            "occurrence_b_zero_based": occ_b,
            "rationale": rationale,
        }

        # each frame takes the span from the other system
        for frame, system, donor, before, after, occurrence in [
            ("a", system_a, system_b, span_a, span_b, occ_a),
            ("b", system_b, system_a, span_b, span_a, occ_b),
        ]:
            text = case[f"{system}_translation"]
            start = locate(text, before, occurrence)
            end = start + len(before)
            edited = text[:start] + after + text[end:]
            context.update(
                {
                    f"{frame}_start": start,
                    f"{frame}_end": end,
                    f"historical_gpt_{frame}": case[f"gpt_{system}"],
                    f"historical_gpt_{frame}_votes": case[f"gpt_{system}_votes"],
                    f"historical_gemini_{frame}": case[f"gemini_{system}"],
                }
            )

            # original and swapped text for this frame
            for condition, value in (("original", text), ("swap", edited)):
                variants.append(
                    {
                        "variant_id": f"{experiment_id}_{frame}_{condition}",
                        "experiment_id": experiment_id,
                        "tweet_id": tid,
                        "group": group,
                        "category": category,
                        "frame": frame,
                        "frame_system": system,
                        "donor_system": donor,
                        "condition": condition,
                        "original_span": before,
                        "replacement_span": after,
                        "span_start": start,
                        "span_end": end,
                        "text": value,
                        "text_sha256": sha256_bytes(value.encode("utf-8")),
                    }
                )
        contexts.append(context)

    # at least one swap; no post or text may repeat
    require(bool(contexts), "No phrase swap matches the selected cases")
    require(len({r["tweet_id"] for r in contexts}) == len(contexts), "Duplicate post")
    require(len({r["text_sha256"] for r in variants}) == 4 * len(contexts), "Duplicate text")
    return contexts, variants, skipped


def request_orders(variant_ids: list[str], seed: int, repeats: int) -> dict[str, list[str]]:
    """``{f"{provider}_{repeat}": shuffled variant IDs}``."""
    orders = {}
    for provider in PROVIDERS:
        for repeat in range(1, repeats + 1):
            order = list(variant_ids)
            random.Random(f"{seed}:{provider}:{repeat}").shuffle(order)
            orders[f"{provider}_{repeat}"] = order
    return orders


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=config.SEED_CASE_REVIEW, help="request-order seed")
    parser.add_argument("--repeats", type=int, default=3, help="judgments per text and provider")
    parser.add_argument("--gpt-model", default=config.GPT_MODEL)
    parser.add_argument("--gemini-model", default=config.GEMINI_MODEL)
    parser.add_argument("--temperature", type=float, default=config.TEMPERATURE)
    parser.add_argument("--reasoning-effort", default=config.GPT_REASONING_EFFORT, help="GPT reasoning effort")
    parser.add_argument("--swaps", type=Path, default=SWAPS, help="swap file (default: the paper's swaps)")
    args = parser.parse_args()
    cli.setup_logging()
    output_root = cli.resolve_output_root(
        args,
        {
            "seed": config.SEED_CASE_REVIEW,
            "repeats": 3,
        },
    )

    # build the contexts and variants (16 and 64 in the paper)
    source = args.data_root / SOURCE
    cases = {r["tweet_id"]: r for r in read_csv(source)}
    contexts, variants, skipped = build_swaps(cases, load_swaps(args.swaps))
    prompt = japanese_prompt().encode("utf-8")

    # freeze inputs and the request plan
    destination = output_root / FOLDER
    destination.mkdir(parents=True, exist_ok=True)
    freeze(destination / "contexts.csv", csv_bytes(contexts, list(contexts[0])))
    freeze(destination / "variants.csv", csv_bytes(variants, list(variants[0])))
    freeze(destination / "prompt.txt", prompt)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "source": SOURCE,
        "source_sha256": sha256_file(source),
        "variants_sha256": sha256_file(destination / "variants.csv"),
        "contexts_sha256": sha256_file(destination / "contexts.csv"),
        "prompt_sha256": sha256_bytes(prompt),
        "models": {"gpt": args.gpt_model, "gemini": args.gemini_model},
        "temperature": args.temperature,
        "gpt_reasoning_effort": args.reasoning_effort,
        "gemini_thinking": config.GEMINI_THINKING,
        "contexts": len(contexts),
        "variants": len(variants),
        "repeats_per_provider": args.repeats,
        "planned_calls_per_provider": len(variants) * args.repeats,
        "orders": request_orders([r["variant_id"] for r in variants], args.seed, args.repeats),
    }
    if args.swaps.resolve() != SWAPS.resolve():
        manifest["swaps_file"] = args.swaps.name
        manifest["swaps_sha256"] = sha256_file(args.swaps)
    if skipped:
        manifest["skipped_swaps"] = skipped

    # an existing manifest must match (except created_at and source)
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        existing = load_json(manifest_path)
        for key in manifest.keys() - {"created_at", "source"}:
            require(existing.get(key) == manifest[key], f"Frozen manifest differs: {key}")
    else:
        save_json(manifest_path, manifest, trailing_newline=True)

    # design notes
    (destination / "PROTOCOL.md").write_text(
        "# Phrase-swap experiment: design\n\n"
        f"- {len(contexts)} posts x 4 texts (A, A + B span, B, B + A span) = {len(variants)} texts.\n"
        f"- {args.repeats} judgments per text and provider ({args.gpt_model}, reasoning effort "
        f"{args.reasoning_effort}; {args.gemini_model}, thinking {config.GEMINI_THINKING}); "
        f"temperature {args.temperature}; Japanese prompt.\n"
        f'- Request order per provider and repeat: `random.Random("{args.seed}:<provider>:<repeat>")`.\n'
        "- Majority needs all runs valid. Only failed API calls are retried.\n",
        encoding="utf-8",
    )
    LOGGER.info(
        "%d contexts, %d variants, %d planned calls per provider",
        len(contexts),
        len(variants),
        manifest["planned_calls_per_provider"],
    )


if __name__ == "__main__":
    main()
