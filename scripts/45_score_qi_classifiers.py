"""Experiment 4: score the Japanese posts with Qi et al.'s three released ragebait classifiers.

For each pinned checkpoint: slow tokenizer, truncation at ``--max-length`` tokens, label =
argmax of the logits (NO=0, YES=1; ties go to NO), P(YES) = softmax in float32. The ensemble
label is YES when at least 2 of the 3 classifiers say YES. ``<model>_ja_truncated`` marks posts
longer than ``--max-length`` tokens. Posts with empty text or status needs_review are skipped.

The LINE tokenizer runs code from its Hugging Face repository (trust_remote_code=True).
Output: posts_with_three_classifiers.csv (input columns + scores) and its run metadata JSON.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path

import pandas as pd

from ragebait import config

LOGGER = logging.getLogger("score_qi_classifiers")
MODELS = {
    "tohoku": dict(
        repo="ZhiyangQi97/japanese-x-ragebait-tohoku-bert-base-v3",
        revision="9d85d4a4713453cbc3a2df9c091424e79cbbdb19",
        custom_tokenizer=False,
    ),
    "rinna": dict(
        repo="ZhiyangQi97/japanese-x-ragebait-rinna-roberta-base",
        revision="5728fb1b1c1111bf520b8b43c78f42e7bb1ef2b0",
        custom_tokenizer=False,
    ),
    "line": dict(
        repo="ZhiyangQi97/japanese-x-ragebait-line-distilbert-base",
        revision="e010d07ec303d813503aca98bcf2e24b8e4999a8",
        custom_tokenizer=True,
    ),
}


def score_model(
    df: pd.DataFrame, indices: list[int], spec: dict, max_length: int, batch_size: int, device: str
) -> tuple[list[str], list[str], list[str]]:
    """(labels, P(YES) as str, truncated YES/NO) for the rows ``indices``."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    # load the pinned model and check its label mapping
    tokenizer = AutoTokenizer.from_pretrained(
        spec["repo"], revision=spec["revision"], use_fast=False, trust_remote_code=spec["custom_tokenizer"]
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        spec["repo"], revision=spec["revision"], use_safetensors=True, trust_remote_code=False
    ).to(device)
    model.eval()
    id2label = {int(k): str(v).upper() for k, v in model.config.id2label.items()}
    if id2label != {0: "NO", 1: "YES"}:
        raise ValueError(f"Unexpected label mapping for {spec['repo']}: {id2label}")

    # score in batches and record truncation
    labels, p_yes, truncated = [], [], []
    try:
        for start in range(0, len(indices), batch_size):
            texts = df.loc[indices[start : start + batch_size], "original_ja"].tolist()
            lengths = [len(tokenizer.encode(t, add_special_tokens=True, truncation=False)) for t in texts]
            inputs = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.inference_mode():
                logits = model(**inputs).logits  # (batch, 2)
                probabilities = torch.softmax(logits.float(), dim=-1)
            labels += [id2label[i] for i in logits.argmax(dim=-1).cpu().tolist()]
            p_yes += [str(p) for p in probabilities[:, 1].cpu().tolist()]
            truncated += ["YES" if n > max_length else "NO" for n in lengths]
    finally:
        del model, tokenizer
        gc.collect()
    return labels, p_yes, truncated


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=config.DATA_ROOT / "annotation_both/annotated_posts.csv",
        help="CSV with tweet_id and original_ja",
    )
    parser.add_argument("--output", type=Path, default=config.DATA_ROOT / "posts_with_three_classifiers.csv")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    import torch

    # input posts; needs_review and empty texts are not scored
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    raw = args.input.read_bytes()
    df = pd.read_csv(args.input, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if not {"tweet_id", "original_ja"} <= set(df.columns) or df.tweet_id.duplicated().any():
        raise ValueError("Input needs unique tweet_id values and an original_ja column.")
    valid = df["original_ja"].str.strip().ne("")
    if "status" in df.columns:
        valid &= df["status"].str.strip().str.lower().ne("needs_review")
    indices = df.index[valid].tolist()

    # score with each classifier
    for short, spec in MODELS.items():
        LOGGER.info("Scoring %d posts with %s", len(indices), short)
        labels, p_yes, truncated = score_model(df, indices, spec, args.max_length, args.batch_size, device)
        for suffix, values in (("label", labels), ("p_yes", p_yes), ("truncated", truncated)):
            df[f"{short}_ja_{suffix}"] = ""
            df.loc[indices, f"{short}_ja_{suffix}"] = values

    # majority of the three classifiers
    label_columns = [f"{m}_ja_label" for m in MODELS]
    complete = df[label_columns].isin(["YES", "NO"]).all(axis=1)
    yes_votes = df[label_columns].eq("YES").sum(axis=1)
    for column in ("ensemble_ja_label", "ensemble_ja_yes_votes", "ensemble_ja_unanimous"):
        df[column] = ""
    df.loc[complete, "ensemble_ja_label"] = yes_votes[complete].map(lambda n: "YES" if n >= 2 else "NO")
    df.loc[complete, "ensemble_ja_yes_votes"] = yes_votes[complete].astype(str)
    df.loc[complete, "ensemble_ja_unanimous"] = yes_votes[complete].isin([0, 3]).map({True: "YES", False: "NO"})

    # write the table and a run record
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    args.output.with_suffix(".run.json").write_text(
        json.dumps(
            {
                "input_sha256": hashlib.sha256(raw).hexdigest(),
                "models": MODELS,
                "text_column": "original_ja",
                "max_length": args.max_length,
                "batch_size": args.batch_size,
                "device": device,
                "decision": "argmax; ensemble YES if at least 2 YES votes",
                "versions": {
                    p: importlib.metadata.version(p)
                    for p in ("torch", "transformers", "sentencepiece", "fugashi", "unidic-lite")
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    LOGGER.info("Ensemble: %s", df.loc[complete, "ensemble_ja_label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
