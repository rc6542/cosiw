"""Experiment 2, step 5: freeze the 20-post word-swap follow-up and the 24-post prompt pilot.

Word swaps: for each word pair (left, right) in ``--word-pairs`` (default: the paper's
data/inputs/word_pairs.csv, columns left,right, in order), find the post (not yet used or excluded)
and the ordered translator pair (A, B) where ``left`` occurs exactly once in A, ``right`` exactly
once in B, and neither occurs in the other text. Among candidates, take the one whose
``--context-words`` words on each side of the two occurrences are most similar (mean difflib
ratio of the left and right contexts); skip the pair if that similarity is below
``--min-alignment``. Stop after ``--n-pairs`` pairs. The selection reads texts only, no labels.

Prompt pilot: from the remaining posts (sorted, shuffled with ``random.Random(seed)``) take
``--n-prompt-posts``; post i is paired with translator ``TRANSLATORS[i % 3]``. Its Japanese text
and that translation are each judged under the Japanese and the English prompt.

Excluded posts: those already examined before this step, a fixed list (the case reviews, and
earlier pilots and notes whose code is not part of this repository). ``--excluded-ids`` if given,
else the frozen manifest.json if present, else data/public/exp2_followup_excluded_ids.csv; plus
the posts of the case selections (scripts 19 and 20).

Output: analysis/week_final/ variants.csv, pairs.json, prompt.txt, prompt_en.txt, manifest.json
(all frozen: an existing file must match).
"""

from __future__ import annotations

import itertools
import json
import logging
import random
import re
from difflib import SequenceMatcher
from pathlib import Path

from ragebait import cli, config
from ragebait.io_utils import csv_bytes, freeze, load_json, read_csv, require, sha256_bytes, sha256_file
from ragebait.prompts import english_prompt, japanese_prompt

LOGGER = logging.getLogger("prepare_followups")
SOURCE = "analysis/three_translators/paired_posts.csv"
RELEASED_EXCLUDED = config.PROJECT_ROOT / "data/public/exp2_followup_excluded_ids.csv"
FOLDER = "analysis/week_final"
SYSTEMS = list(config.TRANSLATORS)

# word pairs picked by the author before looking at any labels; the 0.34 alignment cutoff was set by hand.
WORD_PAIRS = config.PROJECT_ROOT / "data/inputs/word_pairs.csv"


def local_context(text: str, match: re.Match, n_words: int) -> tuple[list[str], list[str]]:
    """Lower-cased words before and after a match (at most ``n_words`` each)."""
    return text[: match.start()].lower().split()[-n_words:], text[match.end() :].lower().split()[:n_words]


def best_candidate(
    rows: dict[str, dict[str, str]], used: set[str], left: str, right: str, n_words: int
) -> tuple[float, str, str, str, int, int] | None:
    """Highest-similarity (similarity, tweet_id, system_a, system_b, start_a, start_b), or None.

    Ties are broken by the tuple order, as ``max`` over the candidate tuples.
    """
    options = []
    for tid, versions in rows.items():
        if tid in used:
            continue
        for system_a, system_b in itertools.permutations(SYSTEMS, 2):
            text_a, text_b = versions[system_a], versions[system_b]
            match_a = list(re.finditer(r"\b" + left + r"\b", text_a))
            match_b = list(re.finditer(r"\b" + right + r"\b", text_b))

            # each word must occur once, and the other word not at all
            if (
                len(match_a) != 1
                or len(match_b) != 1
                or re.search(r"\b" + right + r"\b", text_a)
                or re.search(r"\b" + left + r"\b", text_b)
            ):
                continue

            # score by similarity of the surrounding words
            context_a = local_context(text_a, match_a[0], n_words)
            context_b = local_context(text_b, match_b[0], n_words)
            similarity = (
                sum(SequenceMatcher(None, i, j, autojunk=False).ratio() for i, j in zip(context_a, context_b)) / 2
            )
            options.append((similarity, tid, system_a, system_b, match_a[0].start(), match_b[0].start()))
    return max(options) if options else None


def select_word_swaps(
    rows: dict[str, dict[str, str]],
    words: list[tuple[str, str]],
    n_pairs: int,
    min_alignment: float,
    n_words: int,
    items: list[dict],
) -> tuple[list[dict], set[str]]:
    """Choose the word-swap posts; append their 4 variants each to ``items``.

    Returns:
        (plan rows for pairs.json, IDs used)
    """
    used: set[str] = set()
    plan = []
    for left, right in words:
        best = best_candidate(rows, used, left, right, n_words)
        if best is None or best[0] < min_alignment:
            continue

        # record the pair
        similarity, tid, system_a, system_b, start_a, start_b = best
        prefix = f"s{len(plan) + 1:02}"
        plan.append(
            dict(
                pair=prefix,
                tweet_id=tid,
                a=system_a,
                b=system_b,
                left=left,
                right=right,
                start_a=start_a,
                start_b=start_b,
                alignment=round(similarity, 3),
            )
        )

        # original and swapped text in both directions
        for suffix, system, at, old, new in [
            ("a", system_a, start_a, left, right),
            ("b", system_b, start_b, right, left),
        ]:
            text = rows[tid][system]
            require(text[at : at + len(old)] == old, f"Span offset mismatch: {tid}")
            items.append(
                dict(
                    variant_id=f"{prefix}{suffix}0",
                    tweet_id=tid,
                    system=system,
                    condition="original",
                    instruction="ja",
                    text=text,
                )
            )
            items.append(
                dict(
                    variant_id=f"{prefix}{suffix}1",
                    tweet_id=tid,
                    system=system,
                    condition="swap",
                    instruction="ja",
                    text=text[:at] + new + text[at + len(old) :],
                )
            )

        used.add(tid)
        if len(plan) == n_pairs:
            break
    require(bool(plan), "No word pair met the criteria")
    if len(plan) < n_pairs:
        LOGGER.warning("Only %d of %d word pairs met the criteria; continuing with those", len(plan), n_pairs)
    return plan, used


def select_prompt_pilot(
    rows: dict[str, dict[str, str]], used: set[str], seed: int, n_posts: int, items: list[dict]
) -> None:
    """Append 4 variants (Japanese / English text x Japanese / English prompt) per pilot post."""
    # random unused posts; translators assigned in turn
    pool = sorted(set(rows) - used)
    random.Random(seed).shuffle(pool)
    for i, tid in enumerate(pool[:n_posts]):
        system = SYSTEMS[i % 3]
        for source in ("ja", system):
            for language in ("ja", "en"):
                items.append(
                    dict(
                        variant_id=f"p{i:02}_{source}_{language}",
                        tweet_id=tid,
                        system=source,
                        condition="prompt",
                        instruction=language,
                        text=rows[tid][source],
                    )
                )


def read_excluded_ids(path: Path) -> set[str]:
    """Tweet IDs from a CSV (``tweet_id`` column) or a JSON file (key ``excluded_ids``)."""
    if path.suffix == ".csv":
        return {r["tweet_id"] for r in read_csv(path)}
    return set(load_json(path)["excluded_ids"])


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=config.SEED_FOLLOWUP)
    parser.add_argument("--n-pairs", type=int, default=20)
    parser.add_argument("--n-prompt-posts", type=int, default=24)
    parser.add_argument("--min-alignment", type=float, default=0.34)
    parser.add_argument("--context-words", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--gpt-model", default=config.GPT_MODEL)
    parser.add_argument("--gemini-model", default=config.GEMINI_MODEL)
    parser.add_argument("--temperature", type=float, default=config.TEMPERATURE)
    parser.add_argument("--reasoning-effort", default=config.GPT_REASONING_EFFORT)
    parser.add_argument(
        "--excluded-ids",
        type=Path,
        default=None,
        help="CSV with a tweet_id column, or JSON with key excluded_ids (posts already examined); "
        "default: the frozen analysis/week_final/manifest.json, else the released list",
    )
    parser.add_argument(
        "--word-pairs", type=Path, default=WORD_PAIRS, help="CSV with columns left,right (default: the paper's)"
    )
    args = parser.parse_args()
    cli.setup_logging()
    output_root = cli.resolve_output_root(
        args,
        {
            "seed": config.SEED_FOLLOWUP,
            "n_pairs": 20,
            "n_prompt_posts": 24,
            "min_alignment": 0.34,
            "context_words": 7,
            "repeats": 3,
            "excluded_ids": None,
        },
    )

    # excluded ids: the given file, the frozen manifest, or the released list
    excluded_path = args.excluded_ids or args.data_root / FOLDER / "manifest.json"
    if args.excluded_ids is None and not excluded_path.exists():
        LOGGER.info("No frozen manifest; using the released list %s", RELEASED_EXCLUDED)
        excluded_path = RELEASED_EXCLUDED
    blocked = read_excluded_ids(excluded_path)

    # also exclude the posts of the case selections
    for relative in (
        "analysis/extended_case_review/selected_cases.csv",
        "analysis/three_translators/review_cases.csv",
    ):
        blocked.update(r["tweet_id"] for r in read_csv(args.data_root / relative))

    # candidate texts: three translations plus the japanese original
    source = args.data_root / SOURCE
    rows = {
        r["tweet_id"]: {s: r[f"{s}_translation"] for s in SYSTEMS} | {"ja": r["original_ja"]}
        for r in read_csv(source)
        if r["tweet_id"] not in blocked
    }

    # word swaps, then the prompt-language pilot
    items: list[dict] = []
    words = [(r["left"], r["right"]) for r in read_csv(args.word_pairs)]
    plan, used = select_word_swaps(rows, words, args.n_pairs, args.min_alignment, args.context_words, items)
    select_prompt_pilot(rows, used, args.seed, args.n_prompt_posts, items)

    # freeze the variants, plan and prompts
    ja_prompt, en_prompt = japanese_prompt().encode(), english_prompt().encode()
    destination = output_root / FOLDER
    destination.mkdir(parents=True, exist_ok=True)
    freeze(destination / "variants.csv", csv_bytes(items, list(items[0])))
    freeze(destination / "pairs.json", json.dumps(plan, indent=2).encode())
    freeze(destination / "prompt.txt", ja_prompt)
    freeze(destination / "prompt_en.txt", en_prompt)

    # request order per provider and repeat
    orders = {}
    for provider in ("gpt", "gemini"):
        for repeat in range(1, args.repeats + 1):
            order = [v["variant_id"] for v in items]
            random.Random(f"{args.seed}-{provider}-{repeat}").shuffle(order)
            orders[f"{provider}_{repeat}"] = order

    # run settings and hashes
    manifest = dict(
        variants=len(items),
        variants_sha256=sha256_file(destination / "variants.csv"),
        models={"gpt": args.gpt_model, "gemini": args.gemini_model},
        temperature=args.temperature,
        gpt_reasoning_effort=args.reasoning_effort,
        repeats_per_provider=args.repeats,
        planned_calls_per_provider=len(items) * args.repeats,
        prompt_sha256=sha256_bytes(ja_prompt),
        english_prompt_sha256=sha256_bytes(en_prompt),
        orders=orders,
        source_sha256=sha256_file(source),
        excluded_ids=sorted(blocked),
    )
    if args.word_pairs.resolve() != WORD_PAIRS.resolve():
        manifest.update(word_pairs_file=args.word_pairs.name, word_pairs_sha256=sha256_file(args.word_pairs))
    freeze(destination / "manifest.json", json.dumps(manifest, indent=2).encode())
    LOGGER.info("%d word-swap posts, %d variants", len(plan), len(items))


if __name__ == "__main__":
    main()
