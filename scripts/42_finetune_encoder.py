"""Experiment 4: fine-tune XLM-R or XLM-T (last 4 blocks + head) on Japanese GPT labels (GPU).

The training posts are split 80/20 per label (encoder_data.development_split). Each epoch
shuffles the fit rows with ``random.Random(seed + epoch - 1)``; after each epoch the YES cutoff
maximizing validation macro-F1 over 0.20, 0.25, ..., 0.80 is found (ties: closest to 0.5), and
the epoch with the best validation macro-F1 is kept. Its weights and cutoff then label the
held-out posts in Japanese and every translation.

Loss: class-weighted cross-entropy, weight_k = n_fit / (2 n_k). AdamW, gradient norm clipped at 1.
GPU runs are not bitwise reproducible.
Output: a zip with development_split.csv, holdout_predictions.csv, japanese_comparison.csv,
translation_flips.csv, run.json, trained_layers.safetensors.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from ragebait import config
from ragebait.encoder_data import (
    REFERENCES,
    SPLIT_SHA256,
    THRESHOLD_GRID,
    VERSIONS,
    development_split,
    flip_counts,
    label_metrics,
    read_inputs,
    split_rows,
    split_sha256,
    threshold_macro_f1,
    write_rows,
)

LOGGER = logging.getLogger("finetune_encoder")
CHECKPOINTS = {
    "xlmr": dict(
        name="FacebookAI/xlm-roberta-base", revision="e73636d4f797dec63c3081bb6ed5c7b0bb3f2089", use_safetensors=True
    ),
    # the pinned CardiffNLP release only provides pytorch_model.bin
    "xlmt": dict(
        name="cardiffnlp/twitter-xlm-roberta-base",
        revision="4c365f1490cb329b52150ad72f922ea467b5f4e6",
        use_safetensors=False,
        weights_only=True,
    ),
}
COMPARED = ("tohoku", "rinna", "line", "ensemble", "distilmbert")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", choices=sorted(CHECKPOINTS), required=True)
    parser.add_argument("--inputs", type=Path, required=True, help="private_inputs.zip from script 44")
    parser.add_argument(
        "--output", type=Path, default=None, help="result zip (default: <model>_four_block_results.zip)"
    )
    parser.add_argument("--seed", type=int, default=config.SEED_FOLLOWUP)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=12)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--trainable-blocks", type=int, default=4, help="top encoder blocks to fine-tune")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import torch
    import transformers
    from safetensors.torch import save_file
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    # inputs and seeds
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train, test = read_inputs(args.inputs)
    held = {r["id"] for r in test}
    checkpoint = CHECKPOINTS[args.model]
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # model; only the top blocks and the head are trained
    tokenizer = AutoTokenizer.from_pretrained(checkpoint["name"], revision=checkpoint["revision"])
    loading = {k: v for k, v in checkpoint.items() if k not in ("name", "revision")}
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint["name"],
        revision=checkpoint["revision"],
        num_labels=2,
        id2label={0: "NO", 1: "YES"},
        label2id={"NO": 0, "YES": 1},
        **loading,
    ).to(device)
    model.roberta.requires_grad_(False)
    upper_blocks = model.roberta.encoder.layer[-args.trainable_blocks :]
    upper_blocks.requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]

    def tokenize(rows: list[dict]):
        return tokenizer(
            [r["text"] for r in rows], truncation=True, max_length=args.max_length, padding=True, return_tensors="pt"
        ).to(device)

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # fixed development split
    fit, validation = development_split(train, args.seed)
    split_hash = split_sha256(fit, validation)
    if split_hash != SPLIT_SHA256:
        LOGGER.warning("Development split differs from the paper's runs; results will not match the paper.")

    @torch.inference_mode()
    def p_yes(rows: list[dict]) -> list[float]:
        model.eval()
        scores = []
        for start in range(0, len(rows), args.eval_batch_size):
            scores += (
                model(**tokenize(rows[start : start + args.eval_batch_size])).logits.softmax(-1)[:, 1].cpu().tolist()
            )
        if not all(math.isfinite(s) for s in scores):
            raise ValueError("Non-finite score")
        return scores

    # class-balanced loss
    counts = Counter(r["label"] for r in fit)
    loss_function = torch.nn.CrossEntropyLoss(
        weight=torch.tensor([len(fit) / (2 * counts[k]) for k in ("NO", "YES")], device=device)
    )
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)
    validation_labels = [r["label"] == "YES" for r in validation]

    # train; keep the epoch with the best validation macro-f1
    best_score, history = -1.0, []
    sync()
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.roberta.eval()  # dropout only in the trained blocks and the head
        upper_blocks.train()
        order = list(fit)
        random.Random(args.seed + epoch - 1).shuffle(order)
        for start in range(0, len(order), args.batch_size):
            batch = order[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            targets = torch.tensor([int(r["label"] == "YES") for r in batch], device=device)
            loss = loss_function(model(**tokenize(batch)).logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
        scores = p_yes(validation)
        threshold = max(THRESHOLD_GRID, key=lambda t: (threshold_macro_f1(validation_labels, scores, t), -abs(t - 0.5)))
        score = threshold_macro_f1(validation_labels, scores, threshold)
        history.append(dict(epoch=epoch, threshold=threshold, validation_macro_f1=score))
        if score > best_score:
            best_score, best_epoch, selected_threshold = score, epoch, threshold
            best_weights = {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}
        LOGGER.info("epoch %d: validation macro-F1 %.3f at cutoff %.2f", epoch, score, threshold)

    # restore the best epoch
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                parameter.copy_(best_weights[name])
    sync()
    fit_seconds = time.perf_counter() - started

    # held-out predictions per version
    predictions = []
    for version in VERSIONS:
        subset = [r for r in test if r["version"] == version]
        for row, score in zip(subset, p_yes(subset)):
            predictions.append(
                {k: v for k, v in row.items() if k != "text"}
                | {args.model: "YES" if score >= selected_threshold else "NO", f"{args.model}_p_yes": score}
            )

    # metrics against the reference judges
    by_post: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in predictions:
        by_post[row["id"]][row["version"]] = row
    japanese = [v["ja"] for v in by_post.values()]
    comparison = []
    for name in COMPARED + (args.model,):
        for reference in REFERENCES:
            macro, agreement = label_metrics(japanese, name, reference)
            comparison.append(
                dict(model=name, reference=reference, n=len(japanese), macro_f1=macro, agreement=agreement)
            )

    # label flips between japanese and each translation
    flips = [
        dict(
            model=method,
            version=version,
            reference=reference,
            n=len(by_post),
            **flip_counts(by_post, method, version, reference),
        )
        for method in (args.model, "distilmbert")
        for version in VERSIONS[1:]
        for reference in REFERENCES
    ]

    # run record
    run = dict(
        checkpoint=checkpoint["name"],
        revision=checkpoint["revision"],
        seed=args.seed,
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        fit_seconds=fit_seconds,
        train_posts=len(fit),
        validation_posts=len(validation),
        heldout_posts=len(held),
        epochs=args.epochs,
        batch=args.batch_size,
        max_tokens=args.max_length,
        learning_rate=args.learning_rate,
        trainable_parameters=sum(p.numel() for p in trainable),
        trained_components=[f"final {args.trainable_blocks} encoder blocks", "classification head"],
        selected_epoch=best_epoch,
        decision_threshold=selected_threshold,
        validation_history=history,
        decision_threshold_grid=THRESHOLD_GRID,
        development_split_sha256=split_hash,
    )

    # write everything into one zip
    output = args.output or Path(f"{args.model}_four_block_results.zip")
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        write_rows(folder / "development_split.csv", split_rows(fit, validation))
        write_rows(folder / "holdout_predictions.csv", predictions)
        write_rows(folder / "japanese_comparison.csv", comparison)
        write_rows(folder / "translation_flips.csv", flips)
        (folder / "run.json").write_text(json.dumps(run, indent=2), encoding="utf8")
        save_file(
            {k: p.detach().cpu().contiguous() for k, p in model.named_parameters() if p.requires_grad},
            str(folder / "trained_layers.safetensors"),
        )
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for path in sorted(folder.iterdir()):
                archive.write(path, path.name)
    LOGGER.info("Epoch %d, cutoff %.2f; wrote %s", best_epoch, selected_threshold, output)


if __name__ == "__main__":
    main()
