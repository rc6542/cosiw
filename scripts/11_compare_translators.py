"""Experiment 1, step 2: paired comparison of label flips across the three translators.

For each Google system (NMT, TLLM) the GPT and Gemini labels of the Google translation are
joined to the saved Japanese and Grok labels (``translation_google_<system>/comparison/``).
The two joins are then combined into one table of all three translators with all six
paired tests (``analysis/three_translators/``; paper's translator table).

A flip is disagreement with the same judge's Japanese label. Paired tests compare per-post
flip indicators: exact McNemar on discordant posts, a percentile bootstrap over posts for the
difference in flip rates, and Benjamini-Hochberg adjustment.
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from ragebait import cli, config, tables
from ragebait.io_utils import load_json, markdown_table, read_csv, save_json, sha256_file, write_csv, write_markdown
from ragebait.stats import benjamini_hochberg, flip_statistics, paired_flip_test

LOGGER = logging.getLogger("compare_translators")
RUN_FIELDS = ("label", "reason", "status", "error", "model", "batch_id")
JUDGE_RUNS = ("gpt_run_1", "gpt_run_2", "gpt_run_3", "gemini_vertex")
GEMINI_RUN = "annotation_vertex_gemini_3_8_flash"  # experiment 1 gemini run

# (judge, Japanese label column, Grok label column, Google label column) in paired_results.csv
JUDGE_COLUMNS = (
    ("gpt", "ja_majority_label", "grok_majority_label", "google_gpt_majority_label"),
    ("gemini", "ja_gemini_label", "grok_gemini_label", "google_gemini_label"),
)
JUDGE_NAMES = {"gpt": "GPT majority", "gemini": "Gemini"}


class GoogleSystem:
    """Names and paths for one Google translation system ('nmt' or 'tllm')."""

    def __init__(self, system: str, data_root: Path, output_root: Path):
        self.key = "google_" + system  # e.g. google_nmt
        self.column = self.key + "_translation"  # translated text column
        self.title = config.TRANSLATOR_TITLES[system]
        self.model_id = config.TRANSLATION_MODELS[system]
        self.run = data_root / ("translation_" + self.key)
        self.destination = output_root / ("translation_" + self.key) / "comparison"


# ----------------------------------------------------------------------------- Grok vs one Google system


def check_judge_run(path: Path, source: dict, system: GoogleSystem, data_root: Path) -> tuple[dict, dict]:
    """Load one judge run on a Google translation and check it used the baseline settings."""
    rows = read_csv(path / "annotated_posts.csv")
    state = load_json(path / "state.json")

    # same cohort and settings as the baseline run
    if len(rows) != len(source) or {r["tweet_id"] for r in rows} != set(source):
        raise ValueError("Wrong evaluator cohort.")
    baseline = load_json(data_root / "annotation_both/state.json")
    if state["prompt_sha256"] != baseline["prompt_sha256"] or state["temperature"] != baseline["temperature"]:
        raise ValueError("Evaluator settings mismatch.")
    if state["column"] != system.column:
        raise ValueError("Wrong evaluated text column.")

    # same judge model and settings as the experiment 1 run of that judge
    if path.name == "gemini_vertex":
        reference, keys = load_json(data_root / GEMINI_RUN / "state.json"), ("model", "thinking")
    else:
        reference, keys = baseline, ("model", "reasoning_effort")
    for key in keys:
        if state[key] != reference[key]:
            raise ValueError(f"Evaluator {key} differs from the Experiment 1 run.")

    # judged text must match the translation source
    for row in rows:
        for key in ("original_ja", "grok_translation", system.column):
            if row[key] != source[row["tweet_id"]][key]:
                raise ValueError("Evaluator source text changed.")
    return {r["tweet_id"]: r for r in rows}, state


def compare_two_systems(system: GoogleSystem, data_root: Path, seed: int, n_resamples: int) -> None:
    """Join Google-translation judgments to the Japanese/Grok baseline and test Google vs Grok."""
    system.destination.mkdir(parents=True, exist_ok=True)

    # translation run must match the frozen baseline
    baseline_path = data_root / "annotation_all_aggregate/aggregated_posts.csv"
    baseline = read_csv(baseline_path)
    translated = read_csv(system.run / "translated_posts.csv")
    source = {r["tweet_id"]: r for r in translated}
    manifest = load_json(system.run / "state.json")
    if not manifest["model"].endswith("/models/" + system.model_id):
        raise ValueError("Wrong translation model.")
    if len(source) != len(baseline):
        raise ValueError("Wrong source cohort.")
    if [r["tweet_id"] for r in baseline] != [r["tweet_id"] for r in translated]:
        raise ValueError("Source order mismatch.")
    if any(
        (b["original_ja"], b["grok_translation"]) != (t["original_ja"], t["grok_translation"])
        for b, t in zip(baseline, translated)
    ):
        raise ValueError("Baseline texts differ from the translated snapshot.")
    # posts whose translation failed are left out; unsent requests must be run first
    translation_status = Counter(r[system.key + "_status"] for r in translated)
    if set(translation_status) - {"ok", "failed"}:
        raise ValueError(f"Translations incomplete ({dict(translation_status)}); run 02_translate.py run first.")

    # judge runs: load finished ones, record status for the rest
    available, statuses = {}, {}
    for name in JUDGE_RUNS:
        path = system.run / name
        if (path / "annotated_posts.csv").exists():
            available[name], state = check_judge_run(path, source, system, data_root)
            valid = sum(
                r["annotation_status"] == "ok" and r["annotation_label"] in config.LABELS
                for r in available[name].values()
            )
            statuses[name] = {
                "status": "complete" if valid == len(source) else "incomplete",
                "valid_labels": valid,
                "batch_id": state.get("batch_id", ""),
                "online_recovered_labels": sum(
                    r.get("annotation_batch_id", "").startswith("online-recovery:") for r in available[name].values()
                ),
            }
        else:
            state = load_json(path / "state.json")
            statuses[name] = {
                "status": "submitted" if state.get("batch_id") else "prepared_not_submitted",
                "valid_labels": 0,
                "batch_id": state.get("batch_id", ""),
            }

    # one row per post: baseline labels plus google judgments
    combined = []
    for old in baseline:
        ident = old["tweet_id"]
        row = {k: source[ident][k] for k in ("tweet_id", "url", "original_ja", "grok_translation", system.column)}
        for key in (
            "ja_majority_label",
            "grok_majority_label",
            "ja_agreement",
            "grok_agreement",
            "ja_gemini_label",
            "grok_gemini_label",
        ):
            row[key] = old[key]

        # gpt majority over three runs on the google text
        labels = []
        for i in range(1, 4):
            judged = available.get(f"gpt_run_{i}", {}).get(ident, {})
            if judged.get("annotation_status") == "ok" and judged.get("annotation_label") in config.LABELS:
                labels.append(judged["annotation_label"])
            for field in RUN_FIELDS:
                row[f"google_gpt_run_{i}_{field}"] = judged.get("annotation_" + field, "")
        row["google_gpt_majority_label"] = ("YES" if labels.count("YES") >= 2 else "NO") if len(labels) == 3 else ""
        row["google_gpt_agreement"] = ("3/3" if len(set(labels)) == 1 else "2/3") if len(labels) == 3 else ""

        # single gemini run
        judged = available.get("gemini_vertex", {}).get(ident, {})
        for field in RUN_FIELDS:
            row[f"google_gemini_{field}"] = judged.get("annotation_" + field, "")
        if judged.get("annotation_status") != "ok":
            row["google_gemini_label"] = ""

        # flip flags per judge
        for judge, ja, grok, google in JUDGE_COLUMNS:
            row[judge + "_grok_flip"] = ("YES" if row[ja] != row[grok] else "NO") if row[ja] and row[grok] else ""
            row[judge + "_google_flip"] = ("YES" if row[ja] != row[google] else "NO") if row[ja] and row[google] else ""
            row[judge + "_translator_label_disagreement"] = (
                ("YES" if row[grok] != row[google] else "NO") if row[grok] and row[google] else ""
            )
        combined.append(row)
    write_csv(system.destination / "paired_results.csv", combined, atomic=True)

    # summary and limitations
    result = {
        "posts": len(source),
        "translation_model": manifest["model"],
        "source_characters": manifest["source_characters"],
        **({"untranslated_posts": translation_status["failed"]} if translation_status["failed"] else {}),
        "classification_status": statuses,
        "evaluators": {},
        "seed": seed,
        "bootstrap_replicates": n_resamples,
        "baseline_sha256": sha256_file(baseline_path),
        "translations_sha256": sha256_file(system.run / "translated_posts.csv"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "limitations": [
            "Model labels are not human ground truth. "
            "Lower flip rate is classification preservation, not translation accuracy.",
            "Japanese/Grok evaluations are reused from earlier runs; "
            "identical aliases/settings do not rule out model drift.",
            "Grok was collected through the X interface; Google receives exact saved text with no added context.",
            "Paired uncertainty treats posts as independent; author IDs are unavailable.",
            "Recovered posts are selected; results do not estimate prevalence on X.",
        ],
    }
    if system.key == "google_tllm":
        result["limitations"].extend(
            [
                "Translation LLM uses a model alias, not a pinned dated version; "
                "raw response identifiers and timestamps are retained.",
                "Translation LLM is Gemini-powered; "
                "Gemini evaluation is not an independent model-family check of the translator.",
            ]
        )

    # paired flip test per judge
    for judge, ja, grok, google in JUDGE_COLUMNS:
        eligible = [r for r in combined if all(r[k] in config.LABELS for k in (ja, grok, google))]
        if not eligible:
            continue
        reference, grok_labels, google_labels = ([r[k] for r in eligible] for k in (ja, grok, google))
        test = paired_flip_test(reference, grok_labels, google_labels, seed, n_resamples)
        result["evaluators"][JUDGE_NAMES[judge]] = {
            "n": len(eligible),
            "grok": flip_statistics(reference, grok_labels),
            system.key: flip_statistics(reference, google_labels),
            "both_flip": test["both"],
            "neither_flip": test["neither"],
            "only_grok_flips": test["only_a"],
            "only_" + system.key + "_flips": test["only_b"],
            "flip_rate_difference_google_minus_grok": float(test["difference"]),
            "paired_bootstrap95": list(test["interval"]),
            "paired_mcnemar_exact_p": test["p"],
            "translation_labels_disagree": test["label_disagreements"],
            "excluded_missing_or_invalid": len(combined) - len(eligible),
        }

    # bh correction over the two judges
    if len(result["evaluators"]) == 2:
        names = list(result["evaluators"])
        q_values = benjamini_hochberg([result["evaluators"][n]["paired_mcnemar_exact_p"] for n in names])
        for name, q in zip(names, q_values):
            result["evaluators"][name]["bh_q_two_primary_comparisons"] = float(q)
    save_json(system.destination / "summary.json", result)

    # flat flip-rate table
    flat = []
    for evaluator, data in result["evaluators"].items():
        for key in ("grok", system.key):
            stats = data[key]
            flat.append(
                {
                    "evaluator": evaluator,
                    "system": key,
                    **{k: v for k, v in stats.items() if not isinstance(v, list)},
                    "flip_ci_low": stats["flip_rate_wilson95"][0],
                    "flip_ci_high": stats["flip_rate_wilson95"][1],
                }
            )
    if flat:
        write_csv(system.destination / "flip_rates.csv", flat, atomic=True)

    # posts where the two translations got different labels
    review = [
        r
        for r in combined
        if r["gpt_translator_label_disagreement"] == "YES" or r["gemini_translator_label_disagreement"] == "YES"
    ]
    if review:
        write_csv(system.destination / "translator_disagreement_review.csv", review, atomic=True)
    write_two_system_report(system, result, statuses)


def write_two_system_report(system: GoogleSystem, result: dict, statuses: dict) -> None:
    """Barebones REPORT.md: run status, flip counts and the paired test per judge."""
    # flip-rate rows and paired-test rows per judge
    rates, tests = [], []
    for evaluator, data in result["evaluators"].items():
        for key, title in (("grok", "Grok"), (system.key, system.title)):
            s = data[key]
            low, high = s["flip_rate_wilson95"]
            rates.append(
                [
                    evaluator,
                    title,
                    s["n"],
                    s["translated_yes"],
                    s["flips"],
                    f"{100 * s['flip_rate']:.2f}%",
                    s["YES_to_NO"],
                    s["NO_to_YES"],
                    f"{100 * low:.2f}–{100 * high:.2f}%",
                ]
            )
        low, high = data["paired_bootstrap95"]
        tests.append(
            [
                evaluator,
                data["only_grok_flips"],
                data["only_" + system.key + "_flips"],
                data["both_flip"],
                data["neither_flip"],
                f"{100 * data['flip_rate_difference_google_minus_grok']:+.2f}",
                f"{100 * low:+.2f} to {100 * high:+.2f}",
                f"{data['paired_mcnemar_exact_p']:.4g}",
                f"{data['bh_q_two_primary_comparisons']:.4g}" if "bh_q_two_primary_comparisons" in data else "",
            ]
        )

    # assemble the report
    write_markdown(
        system.destination / "REPORT.md",
        [
            f"# Grok vs {system.title} (`{system.model_id}`)",
            "",
            f"n = {result['posts']} posts. GPT: 3-run majority. Gemini: 1 run. "
            f"Bootstrap: {result['bootstrap_replicates']} resamples, seed {result['seed']}.",
            "",
            markdown_table(
                ["Run", "Status", "Valid labels"], [[n, s["status"], s["valid_labels"]] for n, s in statuses.items()]
            ),
            "",
            markdown_table(
                ["Judge", "Translator", "n", "English YES", "Flips", "Flip rate", "YES→NO", "NO→YES", "Wilson 95%"],
                rates,
            ),
            "",
            markdown_table(
                [
                    "Judge",
                    "Grok only",
                    "Google only",
                    "Both",
                    "Neither",
                    "Google − Grok (pp)",
                    "Bootstrap 95% (pp)",
                    "McNemar p",
                    "BH q",
                ],
                tests,
            ),
        ],
    )


# ----------------------------------------------------------------------------- all three translators


def compare_three_translators(data_root: Path, output_root: Path, seed: int, n_resamples: int) -> None:
    """Combine both two-system joins into one table and run all six paired tests (paper's translator table)."""
    destination = output_root / "analysis/three_translators"
    destination.mkdir(parents=True, exist_ok=True)

    # both two-system joins must cover the same posts in the same order
    paths = [output_root / f"translation_google_{s}/comparison/paired_results.csv" for s in ("nmt", "tllm")]
    nmt, tllm = map(read_csv, paths)
    assert len(nmt) == len(tllm)
    assert [r["tweet_id"] for r in nmt] == [r["tweet_id"] for r in tllm]
    assert len({r["tweet_id"] for r in nmt}) == len(nmt)

    # merge into one row per post; shared columns must match. posts missing any label are left out
    rows, missing = [], 0
    for a, b in zip(nmt, tllm):
        for key in (
            "original_ja",
            "grok_translation",
            "ja_majority_label",
            "grok_majority_label",
            "ja_gemini_label",
            "grok_gemini_label",
        ):
            assert a[key] == b[key], key
        row = {k: a[k] for k in ("tweet_id", "url", "original_ja", "grok_translation")}
        row.update(nmt_translation=a["google_nmt_translation"], tllm_translation=b["google_tllm_translation"])
        for judge, ja, grok, google in JUDGE_COLUMNS:
            row[judge + "_ja"], row[judge + "_grok"] = a[ja], a[grok]
            row[judge + "_nmt"], row[judge + "_tllm"] = a[google], b[google]
            row[judge + "_translator_disagreement"] = len({row[judge + "_" + s] for s in config.TRANSLATORS}) > 1
        if not all(row[j + "_" + s] in config.LABELS for j, *_ in JUDGE_COLUMNS for s in ("ja",) + config.TRANSLATORS):
            missing += 1
            continue
        rows.append(row)
    write_csv(destination / "paired_posts.csv", rows, atomic=True)

    # rates and the six paired tests
    rates, tests = tables.three_translator_tables(rows, seed, n_resamples)
    write_csv(destination / "paired_tests.csv", tests, atomic=True)
    write_csv(
        destination / "flip_rates.csv",
        [{k: v for k, v in r.items() if not isinstance(v, list)} for r in rates],
        atomic=True,
    )

    # judge labels recovered online, as recorded by the two-system comparisons
    recovered = {
        f"{s} {name}": status["online_recovered_labels"]
        for s in ("nmt", "tllm")
        for name, status in load_json(output_root / f"translation_google_{s}/comparison/summary.json")[
            "classification_status"
        ].items()
        if status.get("online_recovered_labels")
    }

    # json summary and report
    summary = {
        "n_posts": len(rows),
        **({"excluded_missing_labels": missing} if missing else {}),
        "rates": rates,
        "tests": tests,
        "bootstrap_replicates": n_resamples,
        "seed": seed,
        # relative posix paths keep the summary portable
        "source_sha256": {p.relative_to(output_root).as_posix(): sha256_file(p) for p in paths},
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "limitations": [
            "Labels are model judgments, not human truth.",
            "Post bootstrap does not account for unavailable Japanese author clustering.",
            "Grok and Japanese judgments were collected earlier; model drift cannot be separated from "
            "translation effects.",
        ],
    }
    if recovered:
        summary["limitations"].append(
            "Failed batch judge requests retried online with the identical request and model "
            f"({', '.join(f'{k}: {n}' for k, n in recovered.items())}); "
            "original output and retry provenance are retained."
        )
    save_json(destination / "summary.json", summary, ensure_ascii=True)
    titles = config.TRANSLATOR_TITLES
    write_markdown(
        destination / "REPORT.md",
        [
            "# Three-translator paired comparison",
            "",
            f"n = {len(rows)} posts. GPT: 3-run majority. Gemini: 1 run. "
            f"Bootstrap: {n_resamples} resamples, seed {seed}. BH over 6 tests.",
            "",
            markdown_table(
                ["Judge", "Translator", "NO→YES", "YES→NO", "Flips", "Flip rate"],
                [
                    [
                        r["evaluator"],
                        titles[r["translator"]],
                        r["NO_to_YES"],
                        r["YES_to_NO"],
                        r["flips"],
                        f"{100 * r['flip_rate']:.2f}%",
                    ]
                    for r in rates
                ],
            ),
            "",
            markdown_table(
                ["Judge", "A", "B", "A only", "B only", "B − A (pp)", "Bootstrap 95% (pp)", "McNemar p", "BH q"],
                [
                    [
                        t["evaluator"],
                        titles[t["a"]],
                        titles[t["b"]],
                        t["a_only_flips"],
                        t["b_only_flips"],
                        f"{100 * t['difference_b_minus_a']:+.2f}",
                        f"{100 * t['bootstrap95_low']:+.2f} to {100 * t['bootstrap95_high']:+.2f}",
                        f"{t['exact_mcnemar_p']:.4f}",
                        f"{t['bh_q_six_comparisons']:.4f}",
                    ]
                    for t in tests
                ],
            ),
        ],
    )
    LOGGER.info("Wrote %s", destination)


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument(
        "--seed", type=int, default=config.SEED_TRANSLATOR_BOOTSTRAP, help="bootstrap seed for the three-way comparison"
    )
    parser.add_argument(
        "--two-system-seed",
        type=int,
        default=config.SEED_TWO_SYSTEM_BOOTSTRAP,
        help="bootstrap seed for each Grok-vs-Google comparison",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=config.BOOTSTRAP_RESAMPLES,
        help="bootstrap resamples (multiple of 100)",
    )
    args = parser.parse_args()
    cli.setup_logging()
    output_root = cli.resolve_output_root(
        args,
        {
            "seed": config.SEED_TRANSLATOR_BOOTSTRAP,
            "two_system_seed": config.SEED_TWO_SYSTEM_BOOTSTRAP,
            "bootstrap_resamples": config.BOOTSTRAP_RESAMPLES,
        },
    )

    # grok vs each google system, then the three-way comparison
    for system in ("nmt", "tllm"):
        compare_two_systems(
            GoogleSystem(system, args.data_root, output_root),
            args.data_root,
            args.two_system_seed,
            args.bootstrap_resamples,
        )
    compare_three_translators(args.data_root, output_root, args.seed, args.bootstrap_resamples)
    cli.write_run_config(output_root / "analysis/three_translators", args)


if __name__ == "__main__":
    main()
