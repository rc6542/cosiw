"""Experiment 2, step 6: label changes under phrase swaps (paper's phrase-swap table) and the prompt pilot.

phrase16 (analysis/translation_phrase_experiment):
    re-parses every cached response, checks requests against the frozen manifest, and computes
    per-condition majorities (all 3 runs valid), per-post frame changes and the reproduction of
    historical translator disagreements. An independent decoder then recomputes the counts from
    the raw responses (final_audit.json).
followup20 (analysis/week_final):
    the 20-post word swaps and the 24-post Japanese/English prompt pilot.

Labels: majority = YES if >= 2 of 3 runs say YES. A frame "changes" if the swapped text's
majority differs from the fresh original's. A change is unanimous if all 3 runs agree on both.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

from ragebait import cli, config
from ragebait.io_utils import (
    load_json,
    markdown_table,
    read_csv,
    require,
    resolve_recorded_path,
    save_json,
    sha256_bytes,
    sha256_file,
    write_csv,
    write_markdown,
)
from ragebait.llm.online import PROVIDERS, parse_saved, request_sha256, variant_request
from ragebait.stats import exact_mcnemar_p_comb

LOGGER = logging.getLogger("analyze_phrase_swaps")
PHRASE16 = "analysis/translation_phrase_experiment"
FOLLOWUP20 = "analysis/week_final"
GROUPS = ("prior_disagreement", "shared_consistent_flip", "unchanged_yes", "unchanged_no")
KEYS = ("a_original", "a_swap", "b_original", "b_swap")
PAIR_FLAGS = (
    "fresh_disagreement",
    "historical_disagreement_reproduced",
    "a_changed",
    "b_changed",
    "any_change",
    "a_unanimous_change",
    "b_unanimous_change",
    "any_unanimous_change",
    "forward_reproduces",
    "reverse_reproduces",
    "either_reproduces",
    "bidirectional_reproduction",
    "unanimous_bidirectional_reproduction",
    "any_split_vote",
)


def majority(labels: list[str]) -> str:
    return "YES" if labels.count("YES") >= 2 else "NO"


# ============================================================================ phrase16


def check_swaps(variants: list[dict], contexts: list[dict]) -> None:
    """Each swap equals its original with exactly the recorded span replaced by the donor span."""
    by_id = {v["variant_id"]: v for v in variants}
    for context in contexts:
        for frame, other in (("a", "b"), ("b", "a")):
            original = by_id[f"{context['experiment_id']}_{frame}_original"]
            swap = by_id[f"{context['experiment_id']}_{frame}_swap"]
            donor = by_id[f"{context['experiment_id']}_{other}_original"]
            start, end = int(swap["span_start"]), int(swap["span_end"])
            require(original["text"][start:end] == swap["original_span"], f"Span mismatch: {swap['variant_id']}")
            require(swap["replacement_span"] in donor["text"], f"Donor span missing: {swap['variant_id']}")
            require(
                swap["text"] == original["text"][:start] + swap["replacement_span"] + original["text"][end:],
                f"Swap text mismatch: {swap['variant_id']}",
            )


def condition_labels(
    folder: Path, manifest: dict, variants: list[dict], prompt: str
) -> tuple[list[dict], list[dict], dict, dict]:
    """Per-run labels and per-condition votes for both providers.

    Returns:
        (conditions, run_rows, status per provider, response model versions per provider)
    """
    prompts = {"ja": prompt}
    conditions, run_rows, status, models = [], [], {}, {}
    repeats = manifest["repeats_per_provider"]
    for provider in PROVIDERS:
        versions, counts = Counter(), Counter()
        for variant in variants:
            require(sha256_bytes(variant["text"].encode()) == variant["text_sha256"], "Variant text changed")
            request = variant_request(provider, manifest, variant, prompts)

            # one saved response per repeat
            labels = []
            for repeat in range(1, repeats + 1):
                path = folder / "responses" / provider / f"run_{repeat}" / f"{variant['variant_id']}.json"
                saved, parsed = {}, {}

                # the response must match its file name and the frozen request
                if path.exists():
                    saved = load_json(path)
                    require(
                        saved["provider"] == provider
                        and saved["variant_id"] == variant["variant_id"]
                        and saved["repeat"] == repeat,
                        f"Misfiled response: {path}",
                    )
                    require(
                        saved["model"] == manifest["models"][provider] and saved["request"] == request,
                        f"Request differs from manifest: {path}",
                    )
                    require(saved["request_sha256"] == request_sha256(request), f"Request hash mismatch: {path}")
                    parsed = saved["parsed"]

                    # re-parse the raw response and record the model version
                    if saved["response"]:
                        fresh = parse_saved(provider, saved["response"])
                        require(
                            fresh["annotation_status"] == parsed["annotation_status"]
                            and fresh.get("annotation_label", "") == parsed.get("annotation_label", ""),
                            f"Re-parse differs: {path}",
                        )
                        versions[
                            saved["response"].get("model", saved["response"].get("modelVersion", "unspecified"))
                        ] += 1
                    counts["additional_api_attempts"] += max(0, saved.get("attempts", 1) - 1)

                # count ok / invalid / pending runs
                label = parsed.get("annotation_label", "")
                valid = parsed.get("annotation_status") == "ok" and label in config.LABELS
                state = "ok" if valid else ("invalid" if saved else "pending")
                counts[state] += 1
                if valid:
                    labels.append(label)
                run_rows.append(
                    {
                        "provider": provider,
                        "variant_id": variant["variant_id"],
                        "repeat": repeat,
                        "label": label if valid else "",
                        "status": state,
                        "reason": parsed.get("annotation_reason", ""),
                        "model": parsed.get("annotation_model", ""),
                        "completed_at": saved.get("completed_at", ""),
                    }
                )

            # votes and majority of this condition (all runs valid)
            complete = len(labels) == repeats
            conditions.append(
                {
                    **variant,
                    "provider": provider,
                    "valid_runs": len(labels),
                    "votes": "/".join(labels),
                    "majority": majority(labels) if complete else "",
                    "unanimous": len(set(labels)) == 1 if complete else "",
                    "yes_votes": labels.count("YES"),
                    "complete": complete,
                }
            )

        # completion counts per judge
        status[provider] = {
            "valid_labels": counts["ok"],
            "expected_labels": manifest["planned_calls_per_provider"],
            "pending_labels": counts["pending"],
            "invalid_labels": counts["invalid"],
            "complete": counts["ok"] == manifest["planned_calls_per_provider"],
            "additional_api_attempts": counts["additional_api_attempts"],
        }
        models[provider] = dict(versions)
    return conditions, run_rows, status, models


def pair_results(conditions: list[dict], contexts: list[dict]) -> list[dict]:
    """One row per (provider, post) with the four conditions and the change/reproduction flags."""
    by = {(r["provider"], r["variant_id"]): r for r in conditions}
    pairs = []
    for provider in PROVIDERS:
        for context in contexts:
            four = {k: by[provider, f"{context['experiment_id']}_{k}"] for k in KEYS}
            complete = all(r["complete"] for r in four.values())
            row = {**context, "provider": provider, "complete": complete}

            # votes and majority of each of the four conditions
            for key, r in four.items():
                row.update(
                    {f"{key}_votes": r["votes"], f"{key}_majority": r["majority"], f"{key}_unanimous": r["unanimous"]}
                )

            # historical labels of the two unedited translations
            hist_a, hist_b = context[f"historical_{provider}_a"], context[f"historical_{provider}_b"]
            row["historical_disagreement"] = hist_a != hist_b
            row.update({flag: "" for flag in PAIR_FLAGS})

            # change and reproduction flags, only when all four conditions are complete
            if complete:
                a, sa, b, sb = [four[k]["majority"] for k in KEYS]
                row.update(
                    fresh_disagreement=a != b,
                    historical_disagreement_reproduced=hist_a != hist_b and a == hist_a and b == hist_b,
                    a_changed=a != sa,
                    b_changed=b != sb,
                    any_change=a != sa or b != sb,
                    a_unanimous_change=a != sa and four["a_original"]["unanimous"] and four["a_swap"]["unanimous"],
                    b_unanimous_change=b != sb and four["b_original"]["unanimous"] and four["b_swap"]["unanimous"],
                    forward_reproduces=a != b and sa == b,
                    reverse_reproduces=a != b and sb == a,
                    any_split_vote=any(not r["unanimous"] for r in four.values()),
                )
                row["any_unanimous_change"] = row["a_unanimous_change"] or row["b_unanimous_change"]
                row["either_reproduces"] = row["forward_reproduces"] or row["reverse_reproduces"]
                row["bidirectional_reproduction"] = row["forward_reproduces"] and row["reverse_reproduces"]
                row["unanimous_bidirectional_reproduction"] = row["bidirectional_reproduction"] and all(
                    r["unanimous"] for r in four.values()
                )
            pairs.append(row)
    return pairs


def summarize_pairs(pairs: list[dict], n_posts: int) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (per-provider comparisons, per-group results, cross-evaluator changed frames)."""
    summaries = []
    for provider in PROVIDERS:
        rows = [r for r in pairs if r["provider"] == provider]
        good = [r for r in rows if r["complete"]]
        historical = [r for r in good if r["historical_disagreement"]]
        reproduced = [r for r in historical if r["historical_disagreement_reproduced"]]
        summaries.append(
            {
                "provider": provider,
                "complete_posts": len(good),
                "planned_posts": n_posts,
                "posts_with_any_majority_change": sum(r["any_change"] for r in good),
                "posts_with_any_unanimous_change": sum(r["any_unanimous_change"] for r in good),
                "changed_frames": sum(r["a_changed"] + r["b_changed"] for r in good),
                "frames": len(good) * 2,
                "posts_with_split_votes": sum(r["any_split_vote"] for r in good),
                "historical_disagreement_posts_planned": sum(r["historical_disagreement"] for r in rows),
                "historical_disagreement_posts_complete": len(historical),
                "historical_disagreements_reproduced": len(reproduced),
                "reproduced_historical_posts_with_one_or_both_directions": sum(
                    r["either_reproduces"] for r in reproduced
                ),
                "reproduced_historical_posts_with_both_directions": sum(
                    r["bidirectional_reproduction"] for r in reproduced
                ),
                "reproduced_historical_posts_with_unanimous_both_directions": sum(
                    r["unanimous_bidirectional_reproduction"] for r in reproduced
                ),
                "fresh_disagreement_posts": sum(r["fresh_disagreement"] for r in good),
                "historical_agreement_posts_with_change": sum(
                    r["any_change"] for r in good if not r["historical_disagreement"]
                ),
                "historical_agreement_posts_complete": sum(not r["historical_disagreement"] for r in good),
            }
        )

    # per judge and sample group
    groups = []
    for provider in PROVIDERS:
        for group in GROUPS:
            selected = [r for r in pairs if r["provider"] == provider and r["group"] == group]
            completed = [r for r in selected if r["complete"]]
            groups.append(
                {
                    "provider": provider,
                    "group": group,
                    "complete_posts": len(completed),
                    "planned_posts": len(selected),
                    "posts_with_any_majority_change": sum(r["any_change"] for r in completed),
                    "posts_with_any_unanimous_change": sum(r["any_unanimous_change"] for r in completed),
                    "changed_frames": sum(r["a_changed"] + r["b_changed"] for r in completed),
                }
            )

    # frames changed under both judges
    cross = []
    by_post = {(r["provider"], r["experiment_id"]): r for r in pairs}
    for experiment_id in dict.fromkeys(r["experiment_id"] for r in pairs):
        gpt, gemini = by_post["gpt", experiment_id], by_post["gemini", experiment_id]
        if gpt["complete"] and gemini["complete"]:
            for frame in ("a", "b"):
                if gpt[f"{frame}_changed"] and gemini[f"{frame}_changed"]:
                    cross.append(
                        {
                            "experiment_id": experiment_id,
                            "tweet_id": gpt["tweet_id"],
                            "frame": frame,
                            "same_direction": gpt[f"{frame}_original_majority"] == gemini[f"{frame}_original_majority"],
                            "both_evaluators_unanimous_change": gpt[f"{frame}_unanimous_change"]
                            and gemini[f"{frame}_unanimous_change"],
                        }
                    )
    return summaries, groups, cross


def decode_raw(provider: str, response: dict) -> str:
    """Independent decoder: the label from a raw response, without the shared parser."""
    if provider == "gpt":
        choice = response["choices"][0]
        require(choice["finish_reason"] == "stop" and not choice["message"].get("refusal"), "Incomplete GPT output")
        raw = choice["message"]["content"]
    else:
        choice = response["candidates"][0]
        require(choice["finishReason"] == "STOP", "Incomplete Gemini output")
        raw = "".join(p.get("text", "") for p in choice["content"]["parts"] if not p.get("thought"))
        fenced = re.fullmatch(r"\s*```(?:json)?\s*\n(.*?)\n```\s*", raw, re.S | re.I)
        if fenced:
            raw = fenced.group(1)
    parsed = json.loads(raw)
    require(parsed["label"] in config.LABELS and parsed["reason"].strip(), "Invalid decoded label")
    return parsed["label"]


def independent_check(
    folder: Path, results: Path, manifest: dict, contexts: list[dict], variant_ids: set[str]
) -> tuple[dict, int]:
    """Recompute the headline counts directly from the raw responses and compare.

    Returns:
        ({provider: recomputed counts and frames}, number of decoded responses)
    """
    summary = load_json(results / "summary.json")
    reported = {(r["provider"], r["variant_id"]): r for r in read_csv(results / "condition_results.csv")}

    # decode every valid raw response without the shared parser (retried calls count too);
    # requests not yet answered have no file
    repeats = manifest["repeats_per_provider"]
    votes: dict[tuple[str, str], list[str]] = {(p, vid): [] for p in PROVIDERS for vid in variant_ids}
    for provider in PROVIDERS:
        for repeat in range(1, repeats + 1):
            run_dir = folder / "responses" / provider / f"run_{repeat}"
            answered = {p.stem for p in run_dir.glob("*.json")}
            require(answered <= variant_ids, f"Unknown response files: {run_dir}")
            for vid in sorted(answered):
                saved = load_json(run_dir / f"{vid}.json")
                if saved["parsed"].get("annotation_status") != "ok":
                    continue
                label = decode_raw(provider, saved["response"])
                require(label == saved["parsed"]["annotation_label"], f"Decoded label differs: {vid}")
                votes[provider, vid].append(label)

    # majorities must match the reported condition table; incomplete conditions have none
    final, unanimous = {}, {}
    for key, labels in votes.items():
        row = reported[key]
        complete = len(labels) == repeats
        require(
            row["votes"] == "/".join(labels) and row["complete"] == str(complete), f"Reported condition differs: {key}"
        )
        if complete:
            final[key], unanimous[key] = majority(labels), len(set(labels)) == 1
            require(
                row["majority"] == final[key] and row["unanimous"] == str(unanimous[key]),
                f"Reported condition differs: {key}",
            )

    # recompute the summary counts per judge
    recomputed = {}
    for provider in PROVIDERS:
        changes, strong = [], []
        historical = reproduced = one = both = 0
        for context in contexts:
            eid = context["experiment_id"]
            if any((provider, f"{eid}_{k}") not in final for k in KEYS):
                continue  # left out, as in the main analysis
            a, sa, b, sb = [final[provider, f"{eid}_{k}"] for k in KEYS]
            for frame, original, swapped in (("a", a, sa), ("b", b, sb)):
                if original != swapped:
                    changes.append((eid, frame))
                    if unanimous[provider, f"{eid}_{frame}_original"] and unanimous[provider, f"{eid}_{frame}_swap"]:
                        strong.append((eid, frame))

            # reproduction of the historical translator disagreement
            hist_a, hist_b = context[f"historical_{provider}_a"], context[f"historical_{provider}_b"]
            historical += hist_a != hist_b
            if hist_a != hist_b and a == hist_a and b == hist_b:
                reproduced += 1
                one += sa == b or sb == a
                both += sa == b and sb == a
        counts = {
            "posts_with_any_majority_change": len({e for e, _ in changes}),
            "posts_with_any_unanimous_change": len({e for e, _ in strong}),
            "changed_frames": len(changes),
            "historical_disagreement_posts_complete": historical,
            "historical_disagreements_reproduced": reproduced,
            "reproduced_historical_posts_with_one_or_both_directions": one,
            "reproduced_historical_posts_with_both_directions": both,
        }

        # compare with summary.json
        actual = next(r for r in summary["comparisons"] if r["provider"] == provider)
        require(all(actual[k] == v for k, v in counts.items()), f"Summary differs from recomputation: {provider}")
        recomputed[provider] = {"counts": counts, "changed_frames": changes, "unanimous_changed_frames": strong}
    return recomputed, sum(len(v) for v in votes.values())


def phrase16_report(status: dict, summaries: list[dict], groups: list[dict], pairs: list[dict]) -> list[str]:
    lines = [
        f"# Phrase-swap experiment ({summaries[0]['planned_posts']} posts)",
        "",
        markdown_table(
            ["Judge", "Valid", "Expected", "Pending", "Invalid"],
            [
                [p, s["valid_labels"], s["expected_labels"], s["pending_labels"], s["invalid_labels"]]
                for p, s in status.items()
            ],
        ),
        "",
        markdown_table(
            [
                "Judge",
                "Complete posts",
                "Posts with majority change",
                "Posts with unanimous change",
                "Changed frames",
                "Posts with split votes",
            ],
            [
                [
                    s["provider"],
                    f"{s['complete_posts']}/{s['planned_posts']}",
                    s["posts_with_any_majority_change"],
                    s["posts_with_any_unanimous_change"],
                    f"{s['changed_frames']}/{s['frames']}",
                    s["posts_with_split_votes"],
                ]
                for s in summaries
            ],
        ),
        "",
        markdown_table(
            ["Judge", "Group", "Complete/planned", "Majority change", "Unanimous change"],
            [
                [
                    g["provider"],
                    g["group"],
                    f"{g['complete_posts']}/{g['planned_posts']}",
                    g["posts_with_any_majority_change"],
                    g["posts_with_any_unanimous_change"],
                ]
                for g in groups
            ],
        ),
        "",
        markdown_table(
            [
                "Judge",
                "Historical A/B differ",
                "Reproduced fresh",
                ">= 1 direction",
                "Both directions",
                "Both directions, unanimous",
            ],
            [
                [
                    s["provider"],
                    s["historical_disagreement_posts_complete"],
                    s["historical_disagreements_reproduced"],
                    s["reproduced_historical_posts_with_one_or_both_directions"],
                    s["reproduced_historical_posts_with_both_directions"],
                    s["reproduced_historical_posts_with_unanimous_both_directions"],
                ]
                for s in summaries
            ],
        ),
    ]

    # per-post vote table for each judge
    for provider in PROVIDERS:
        lines += [
            "",
            f"## {provider}",
            "",
            markdown_table(
                ["Pair", "Group", "Historical A/B", "A", "A + B span", "B", "B + A span", "Changed"],
                [
                    [
                        r["experiment_id"],
                        r["group"],
                        f"{r[f'historical_{provider}_a']}/{r[f'historical_{provider}_b']}",
                        r["a_original_votes"] or "pending",
                        r["a_swap_votes"] or "pending",
                        r["b_original_votes"] or "pending",
                        r["b_swap_votes"] or "pending",
                        (("A " if r["a_changed"] is True else "") + ("B" if r["b_changed"] is True else "")).strip()
                        if r["complete"]
                        else "incomplete",
                    ]
                    for r in pairs
                    if r["provider"] == provider
                ],
            ),
        ]
    return lines


def analyze_phrase16(data_root: Path, output_root: Path) -> None:
    folder, destination = data_root / PHRASE16, output_root / PHRASE16

    # frozen inputs must be unchanged
    manifest = load_json(folder / "manifest.json")
    for name in ("variants", "contexts"):
        require(sha256_file(folder / f"{name}.csv") == manifest[f"{name}_sha256"], f"{name}.csv changed")
    require(
        sha256_file(resolve_recorded_path(manifest["source"], data_root)) == manifest["source_sha256"],
        "Source cases changed",
    )
    prompt = (folder / "prompt.txt").read_text(encoding="utf-8")
    require(sha256_bytes(prompt.encode()) == manifest["prompt_sha256"], "prompt.txt changed")
    variants, contexts = read_csv(folder / "variants.csv"), read_csv(folder / "contexts.csv")
    check_swaps(variants, contexts)

    # labels, per-post flags and summaries
    conditions, run_rows, status, models = condition_labels(folder, manifest, variants, prompt)
    pairs = pair_results(conditions, contexts)
    summaries, groups, cross = summarize_pairs(pairs, len(contexts))

    # write tables, summary and report
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "run_labels.csv", run_rows, atomic=True)
    write_csv(destination / "condition_results.csv", conditions, atomic=True)
    write_csv(destination / "paired_phrase_results.csv", pairs, atomic=True)
    write_csv(destination / "group_results.csv", groups, atomic=True)
    save_json(
        destination / "summary.json",
        {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "response_models": models,
            "comparisons": summaries,
            "group_results": groups,
            "cross_evaluator_changed_frames": cross,
        },
        atomic=True,
    )
    write_markdown(destination / "REPORT.md", phrase16_report(status, summaries, groups, pairs))

    # independent check from the raw responses, then the audit record
    recomputed, n_decoded = independent_check(
        folder, destination, manifest, contexts, {v["variant_id"] for v in variants}
    )
    artifacts = {
        **{name: folder / name for name in ("manifest.json", "variants.csv", "contexts.csv", "prompt.txt")},
        **{
            name: destination / name
            for name in ("summary.json", "run_labels.csv", "condition_results.csv", "paired_phrase_results.csv")
        },
    }
    save_json(
        destination / "final_audit.json",
        {
            "verified_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PASS",
            "raw_outputs_independently_decoded": n_decoded,
            "complete_conditions": sum(c["complete"] for c in conditions),
            "source_posts": len(contexts),
            "raw_labels_match_saved_and_reported": True,
            "summary_counts_match_independent_recomputation": True,
            "additional_api_attempts": sum(s["additional_api_attempts"] for s in status.values()),
            "recomputed": recomputed,
            "artifact_sha256": {name: sha256_file(path) for name, path in artifacts.items()},
        },
        ensure_ascii=True,
        trailing_newline=True,
    )
    LOGGER.info("phrase16: %s", {s["provider"]: s["posts_with_any_majority_change"] for s in summaries})


# ============================================================================ followup20


def check_word_swaps(pairs: list[dict], variants: dict[str, dict], corpus: dict[str, dict]) -> None:
    """Originals equal the saved translations; swaps replace exactly the recorded word."""
    for pair in pairs:
        for frame in ("a", "b"):
            prefix = pair["pair"] + frame
            full, offset = variants[prefix + "0"]["text"], pair[f"start_{frame}"]
            old, new = (pair["left"], pair["right"]) if frame == "a" else (pair["right"], pair["left"])
            require(
                full == corpus[pair["tweet_id"]][f"{pair[frame]}_translation"]
                and full[offset : offset + len(old)] == old,
                f"Original mismatch: {prefix}",
            )
            require(
                variants[prefix + "1"]["text"] == full[:offset] + new + full[offset + len(old) :],
                f"Swap mismatch: {prefix}",
            )


def followup_votes(
    folder: Path, manifest: dict, variants: dict[str, dict], prompts: dict[str, str], provider: str
) -> tuple[dict[str, int], list[dict], dict]:
    """Majority (1 = YES) per complete variant, condition rows and completion counts for one provider."""
    valid = missing = invalid = 0
    votes, conditions = {}, []
    for vid, variant in variants.items():
        labels = []
        prompt = prompts[variant["instruction"]].replace("{{POST_TEXT}}", variant["text"])
        for run in range(1, manifest["repeats_per_provider"] + 1):
            path = folder / "responses" / provider / f"run_{run}" / f"{vid}.json"
            if not path.exists():
                missing += 1
                continue

            # the response must match its file name, model and prompt
            saved = load_json(path)
            request = saved["request"]
            require(
                saved["variant_id"] == vid
                and saved["repeat"] == run
                and saved["provider"] == provider
                and saved["model"] == manifest["models"][provider],
                f"Misfiled response: {path}",
            )
            require(saved["request_sha256"] == request_sha256(request), f"Request hash mismatch: {path}")
            text = (
                request["messages"][0]["content"] if provider == "gpt" else request["contents"][0]["parts"][0]["text"]
            )
            require(text == prompt, f"Prompt differs: {path}")

            # re-parse the raw response
            parsed = parse_saved(provider, saved["response"])
            if parsed["annotation_status"] != "ok":
                invalid += 1
                continue
            require(parsed["annotation_label"] == saved["parsed"]["annotation_label"], f"Re-parse differs: {path}")
            valid += 1
            labels.append(parsed["annotation_label"])

        # majority only when all runs are valid
        if len(labels) == manifest["repeats_per_provider"]:
            votes[vid] = int(labels.count("YES") >= 2)
        conditions.append(
            dict(
                provider=provider,
                variant=vid,
                tweet_id=variant["tweet_id"],
                votes="/".join(labels),
                majority=("YES" if votes[vid] else "NO") if vid in votes else "",
            )
        )
    status = dict(valid=valid, expected=manifest["planned_calls_per_provider"], missing=missing, invalid=invalid)
    return votes, conditions, status


def word_swap_rows(
    provider: str, pairs: list[dict], votes: dict[str, int], conditions: list[dict], corpus: dict[str, dict]
) -> list[dict]:
    unanimous = {c["variant"]: len(set(c["votes"].split("/"))) == 1 for c in conditions}
    rows = []
    for pair in pairs:
        keys = [pair["pair"] + k for k in ("a0", "a1", "b0", "b1")]
        a, sa, b, sb = [votes[k] for k in keys]

        # historical labels of the two translations
        hist = [int(corpus[pair["tweet_id"]][f"{provider}_{pair[k]}"] == "YES") for k in ("a", "b")]
        rows.append(
            dict(
                provider=provider,
                **pair,
                a0=a,
                a1=sa,
                b0=b,
                b1=sb,
                changed=int(a != sa) + int(b != sb),
                fresh_disagreement=a != b,
                donor_one_or_both=a != b and (sa == b or sb == a),
                donor_both=a != b and sa == b and sb == a,
                historical_diff=hist[0] != hist[1],
                historical_repeats=a != b and hist == [a, b],
                unanimous_change=(a != sa and all(unanimous[k] for k in keys[:2]))
                or (b != sb and all(unanimous[k] for k in keys[2:])),
            )
        )
    return rows


def prompt_pilot_rows(provider: str, variants: dict[str, dict], votes: dict[str, int], n_posts: int) -> list[dict]:
    rows = []
    for i in range(n_posts):
        system, prefix = config.TRANSLATORS[i % 3], f"p{i:02}_"
        vals = {f"{t}_{lang}": votes[f"{prefix}{t}_{lang}"] for t, lang in product(["ja", system], ["ja", "en"])}
        rows.append(
            dict(
                provider=provider,
                tweet_id=variants[prefix + "ja_ja"]["tweet_id"],
                system=system,
                ja_post_ja_prompt=vals["ja_ja"],
                ja_post_en_prompt=vals["ja_en"],
                en_post_ja_prompt=vals[f"{system}_ja"],
                en_post_en_prompt=vals[f"{system}_en"],
                ja_prompt_flip=vals["ja_ja"] != vals[f"{system}_ja"],
                en_prompt_flip=vals["ja_en"] != vals[f"{system}_en"],
                ja_post_sensitive=vals["ja_ja"] != vals["ja_en"],
                en_post_sensitive=vals[f"{system}_ja"] != vals[f"{system}_en"],
            )
        )
    return rows


def followup_report(results: dict, swaps: list[dict]) -> list[str]:
    lines = ["# Follow-ups: 20-post word swaps and 24-post prompt pilot", ""]
    complete = [p for p in PROVIDERS if "phrase" in results[p]]
    lines += [
        markdown_table(
            ["Judge", "Valid", "Expected", "Missing", "Invalid"],
            [[p, *(results[p]["status"][k] for k in ("valid", "expected", "missing", "invalid"))] for p in PROVIDERS],
        ),
        "",
    ]

    # only the status table until a judge is complete
    if not complete:
        return lines

    # word-swap and prompt-pilot columns
    phrase_keys = (
        "changed_posts",
        "changed_frames",
        "unanimous_changed_posts",
        "fresh_disagreements",
        "donor_at_least_one",
        "donor_both",
        "historical_diff",
        "historical_repeats",
    )
    prompt_keys = (
        "flip_ja_prompt",
        "flip_en_prompt",
        "ja_only",
        "en_only",
        "paired_exact_p",
        "ja_text_label_changes",
        "en_text_label_changes",
    )

    # word-swap table
    lines += [
        markdown_table(
            ["Judge", *phrase_keys], [[p, *(results[p]["phrase"][k] for k in phrase_keys)] for p in complete]
        ),
        "",
    ]

    # edits and posts changed under both judges
    if len(complete) == len(PROVIDERS):
        changed = {
            p: {(r["tweet_id"], f) for r in swaps if r["provider"] == p for f in ("a", "b") if r[f"{f}0"] != r[f"{f}1"]}
            for p in PROVIDERS
        }
        shared_edits = set.intersection(*changed.values())
        shared_posts = set.intersection(*({tid for tid, _ in edits} for edits in changed.values()))
        lines += [
            f"Edits changed under both judges: {len(shared_edits)}. Posts changed under both judges: "
            f"{len(shared_posts)}.",
            "",
        ]

    # prompt-pilot table
    lines += [
        markdown_table(
            ["Judge", *prompt_keys],
            [
                [
                    p,
                    *(
                        f"{v:.3f}" if k == "paired_exact_p" else v
                        for k, v in ((k, results[p]["prompt"][k]) for k in prompt_keys)
                    ),
                ]
                for p in complete
            ],
        )
    ]
    return lines


def analyze_followup20(data_root: Path, output_root: Path) -> None:
    folder, destination = data_root / FOLLOWUP20, output_root / FOLLOWUP20

    # frozen inputs must be unchanged
    manifest = load_json(folder / "manifest.json")
    require(manifest["variants_sha256"] == sha256_file(folder / "variants.csv"), "variants.csv changed")
    source = data_root / "analysis/three_translators/paired_posts.csv"
    require(sha256_file(source) == manifest["source_sha256"], "paired_posts.csv changed")
    corpus = {r["tweet_id"]: r for r in read_csv(source)}
    variants = {r["variant_id"]: r for r in read_csv(folder / "variants.csv")}
    pairs = json.loads((folder / "pairs.json").read_text(encoding="utf-8"))
    prompts = {
        k: (folder / name).read_text(encoding="utf-8") for k, name in (("ja", "prompt.txt"), ("en", "prompt_en.txt"))
    }
    require(
        sha256_bytes(prompts["ja"].encode()) == manifest["prompt_sha256"]
        and sha256_bytes(prompts["en"].encode()) == manifest["english_prompt_sha256"],
        "Prompt file changed",
    )
    check_word_swaps(pairs, variants, corpus)
    n_prompt_posts = len({v["tweet_id"] for v in variants.values() if v["condition"] == "prompt"})

    # per judge: votes, word-swap results and prompt-pilot results
    results, conditions, swaps, language = {}, [], [], []
    for provider in PROVIDERS:
        votes, provider_conditions, status = followup_votes(folder, manifest, variants, prompts, provider)
        conditions += provider_conditions
        results[provider] = dict(status=status)
        if status["valid"] != status["expected"]:
            continue

        # word swaps (20 posts)
        rows = word_swap_rows(provider, pairs, votes, provider_conditions, corpus)
        swaps += rows
        results[provider]["phrase"] = dict(
            posts=len(pairs),
            changed_posts=sum(r["changed"] > 0 for r in rows),
            changed_frames=sum(r["changed"] for r in rows),
            unanimous_changed_posts=sum(r["unanimous_change"] for r in rows),
            fresh_disagreements=sum(r["fresh_disagreement"] for r in rows),
            donor_at_least_one=sum(r["donor_one_or_both"] for r in rows),
            donor_both=sum(r["donor_both"] for r in rows),
            historical_diff=sum(r["historical_diff"] for r in rows),
            historical_repeats=sum(r["historical_repeats"] for r in rows),
        )

        # prompt pilot (24 posts)
        prompt_rows = prompt_pilot_rows(provider, variants, votes, n_prompt_posts)
        language += prompt_rows
        ja_only = sum(r["ja_prompt_flip"] and not r["en_prompt_flip"] for r in prompt_rows)
        en_only = sum(r["en_prompt_flip"] and not r["ja_prompt_flip"] for r in prompt_rows)
        results[provider]["prompt"] = dict(
            posts=n_prompt_posts,
            flip_ja_prompt=sum(r["ja_prompt_flip"] for r in prompt_rows),
            flip_en_prompt=sum(r["en_prompt_flip"] for r in prompt_rows),
            ja_only=ja_only,
            en_only=en_only,
            paired_exact_p=exact_mcnemar_p_comb(ja_only, en_only),
            ja_text_label_changes=sum(r["ja_post_sensitive"] for r in prompt_rows),
            en_text_label_changes=sum(r["en_post_sensitive"] for r in prompt_rows),
        )

    # write tables, judgments and report
    destination.mkdir(parents=True, exist_ok=True)
    for name, rows in (("condition_votes", conditions), ("phrase_results", swaps), ("prompt_results", language)):
        if rows:
            write_csv(destination / f"{name}.csv", rows, atomic=True)
    (destination / "judgments.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_markdown(destination / "followups_report.md", followup_report(results, swaps))
    LOGGER.info("followup20: %s", {p: results[p].get("phrase", results[p]["status"]) for p in PROVIDERS})


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("--experiment", choices=["phrase16", "followup20", "all"], default="all")
    args = parser.parse_args()
    cli.setup_logging()
    output_root = cli.resolve_output_root(args, {})
    if args.experiment in ("phrase16", "all"):
        analyze_phrase16(args.data_root, output_root)
    if args.experiment in ("followup20", "all"):
        analyze_followup20(args.data_root, output_root)


if __name__ == "__main__":
    main()
