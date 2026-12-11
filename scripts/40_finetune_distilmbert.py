"""Experiment 4: fine-tune multilingual DistilBERT on Japanese GPT labels (CPU) and score the holdout.

fetch: download the pinned public checkpoint and check file sizes and LFS SHA-256 hashes.
train: freeze everything except the last transformer block and the classification head
       (pre_classifier + classifier); train on folds != holdout with class-weighted cross-entropy
       on the Japanese text and the GPT 3-run majority; then predict P(YES) for the holdout posts
       in Japanese and in each English translation. Label = YES if P(YES) >= 0.5.

Training batches: posts shuffled each epoch with ``random.Random(seed + epoch)``; tokenizer
padding to the longest text in the batch, truncation at ``--max-length`` tokens.
Inputs: analysis/three_translators/paired_posts.csv, analysis/ml_flip_prediction/splits.csv
(run 50_flip_prediction.py prepare first).
Output: analysis/week_final/ encoder_holdout.csv, encoder_run.json, encoder_benchmark.json,
fine_tuned_layers.pt.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np

from ragebait import cli, config
from ragebait.io_utils import load_json, read_csv, require, save_json, sha256_file

LOGGER = logging.getLogger("finetune_distilmbert")
FOLDER = "analysis/week_final"
MODEL_ID = "distilbert/distilbert-base-multilingual-cased"
REVISION = "45c032ab32cc946ad88a166f7cb282f58c753c2e"
MODEL_FILES = ("config.json", "vocab.txt", "model.safetensors", "tokenizer_config.json", "tokenizer.json")
BENCHMARK_STEP = 10  # write a projected training time after this many steps (first 2 are warm-up)


# ============================================================================ fetch


def fetch(checkpoint: Path, revision: str) -> None:
    """Download the pinned files and write ``revision.json``."""
    checkpoint.mkdir(parents=True, exist_ok=True)

    # file list for the pinned revision
    url = f"https://huggingface.co/api/models/{MODEL_ID}/revision/{revision}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as stream:
        metadata = json.load(stream)
    require(metadata["sha"] == revision, "Hugging Face returned a different revision")
    files = {v["rfilename"]: v for v in metadata["siblings"]}
    selected = [name for name in MODEL_FILES if name in files]

    # download missing files; check size and hash
    for name in selected:
        destination, info = checkpoint / name, files[name]
        if not destination.exists():
            partial = destination.with_suffix(".part")
            with (
                urllib.request.urlopen(
                    f"https://huggingface.co/{MODEL_ID}/resolve/{revision}/{name}?download=true", timeout=180
                ) as stream,
                partial.open("wb") as out,
            ):
                shutil.copyfileobj(stream, out, 1024 * 1024)
            partial.replace(destination)
        require(destination.stat().st_size == info["size"], f"Size mismatch: {name}")
        if "lfs" in info:
            require(sha256_file(destination) == info["lfs"]["sha256"], f"SHA-256 mismatch: {name}")
        LOGGER.info("%s: %d bytes", name, destination.stat().st_size)

    (checkpoint / "revision.json").write_text(
        json.dumps({"model": MODEL_ID, "revision": revision, "files": selected}, indent=2), encoding="utf8"
    )


# ============================================================================ train


def train(args: argparse.Namespace, destination: Path) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    # fold split
    started = time.perf_counter()
    torch.manual_seed(args.seed)  # also seeds the randomly initialized classification head
    torch.set_num_threads(args.threads)
    data = read_csv(args.data_root / "analysis/three_translators/paired_posts.csv")
    folds = {r["tweet_id"]: int(r["fold"]) for r in read_csv(args.data_root / "analysis/ml_flip_prediction/splits.csv")}
    train_rows = [r for r in data if folds[r["tweet_id"]] != args.holdout_fold]
    test_rows = [r for r in data if folds[r["tweet_id"]] == args.holdout_fold]

    # only the last transformer block and the head are trained
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint, local_files_only=True, num_labels=2)
    for parameter in model.distilbert.parameters():
        parameter.requires_grad = False
    for parameter in model.distilbert.transformer.layer[-1].parameters():
        parameter.requires_grad = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)

    # class-balanced loss
    n_yes = sum(r["gpt_ja"] == "YES" for r in train_rows)
    n = len(train_rows)
    loss_function = torch.nn.CrossEntropyLoss(weight=torch.tensor([n / (2 * (n - n_yes)), n / (2 * n_yes)]))

    def tokenize(texts: list[str]):
        return tokenizer(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")

    # dropout is active only in the trained block and the head
    model.train()
    model.distilbert.embeddings.eval()
    for layer in model.distilbert.transformer.layer[:-1]:
        layer.eval()

    # training loop
    step_seconds: list[float] = []
    for epoch in range(args.epochs):
        order = list(train_rows)
        random.Random(args.seed + epoch).shuffle(order)
        for start in range(0, n, args.batch_size):
            batch = order[start : start + args.batch_size]
            tick = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            logits = model(**tokenize([r["original_ja"] for r in batch])).logits  # (batch, 2)
            targets = torch.tensor([int(r["gpt_ja"] == "YES") for r in batch])
            loss = loss_function(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            step_seconds.append(time.perf_counter() - tick)

            # save a timing estimate once
            if len(step_seconds) == BENCHMARK_STEP:
                estimate = np.mean(step_seconds[2:]) * args.epochs * ((n + args.batch_size - 1) // args.batch_size)
                (destination / "encoder_benchmark.json").write_text(
                    json.dumps(
                        {
                            "batch_size": args.batch_size,
                            "token_cap": args.max_length,
                            "threads": args.threads,
                            "steps": BENCHMARK_STEP,
                            "median_step_s": float(np.median(step_seconds[2:])),
                            "two_epoch_fit_estimate_s": estimate,
                        },
                        indent=2,
                    ),
                    encoding="utf8",
                )
            if len(step_seconds) % 50 == 0:
                LOGGER.info("trained batches: %d", len(step_seconds))

    # save the trained weights
    torch.save(
        {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad},
        destination / "fine_tuned_layers.pt",
    )

    # held-out predictions for japanese and each translation
    model.eval()
    predictions = []
    with torch.inference_mode():
        for version, column in [("ja", "original_ja")] + [(s, f"{s}_translation") for s in config.TRANSLATORS]:
            for start in range(0, len(test_rows), args.eval_batch_size):
                batch = test_rows[start : start + args.eval_batch_size]
                p_yes = model(**tokenize([r[column] for r in batch])).logits.softmax(-1)[:, 1].tolist()
                predictions += [
                    {
                        "tweet_id": r["tweet_id"],
                        "language_or_system": version,
                        "p_yes": p,
                        "label": "YES" if p >= 0.5 else "NO",
                    }
                    for r, p in zip(batch, p_yes)
                ]

    # predictions and run record
    with (destination / "encoder_holdout.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    save_json(
        destination / "encoder_run.json",
        dict(
            model=load_json(args.checkpoint / "revision.json"),
            training_posts=n,
            test_posts=len(test_rows),
            total_parameters=sum(p.numel() for p in model.parameters()),
            trained_parameters=sum(p.numel() for p in trainable),
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            max_tokens=args.max_length,
            learning_rate=args.learning_rate,
            holdout_fold=args.holdout_fold,
            threads=args.threads,
            fit_seconds=sum(step_seconds),
            total_seconds=time.perf_counter() - started,
            torch=torch.__version__,
            state_sha256=sha256_file(destination / "fine_tuned_layers.pt"),
        ),
        ensure_ascii=True,
    )
    LOGGER.info("Trained in %.0f s; wrote %s", sum(step_seconds), destination)


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("command", choices=("fetch", "train"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="local model folder (default: <data-root>/analysis/week_final/distilmbert)",
    )
    parser.add_argument("--revision", default=REVISION, help="Hugging Face revision to fetch")
    parser.add_argument("--seed", type=int, default=config.SEED_FOLLOWUP)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=12)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--holdout-fold", type=int, default=1)
    args = parser.parse_args()
    cli.setup_logging()
    args.checkpoint = args.checkpoint or args.data_root / FOLDER / "distilmbert"
    output_root = cli.resolve_output_root(
        args,
        {
            "seed": config.SEED_FOLLOWUP,
            "epochs": 2,
            "batch_size": 8,
            "eval_batch_size": 12,
            "max_length": 128,
            "learning_rate": 5e-5,
            "weight_decay": 0.01,
            "holdout_fold": 1,
            "revision": REVISION,
        },
    )

    if args.command == "fetch":
        fetch(args.checkpoint, args.revision)
        return
    destination = output_root / FOLDER
    destination.mkdir(parents=True, exist_ok=True)
    train(args, destination)


if __name__ == "__main__":
    main()
