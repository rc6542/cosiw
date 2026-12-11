"""Experiment 4: frozen multilingual E5 embeddings + logistic regression on Japanese GPT labels.

Embedding: "query: " + text, tokens truncated at ``--max-length``, attention-mask mean pooling of
the last hidden state, L2-normalized (shape (n, 768)). Classifier: class-balanced L2 logistic
regression (C=1, lbfgs) fit on the 80% split; the YES cutoff in 0.20, ..., 0.80 maximizing
Japanese validation macro-F1 (ties: closest to 0.5, then lower) labels the held-out posts.

Output: a zip with holdout_predictions.csv, model_comparison.csv (E5 only), translation_flips.csv,
development_split.csv, run.json, logistic_head.npz.
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from ragebait import config
from ragebait.encoder_data import (
    REFERENCES,
    SPLIT_SHA256,
    THRESHOLD_GRID,
    VERSIONS,
    development_split,
    read_inputs,
    split_sha256,
    write_rows,
)

LOGGER = logging.getLogger("e5_logistic")
MODEL = "intfloat/multilingual-e5-base"
REVISION = "d13f1b27baf31030b7fd040960d60d909913633f"
NAME = "E5 + logistic regression"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--inputs", type=Path, required=True, help="private_inputs.zip from script 44")
    parser.add_argument("--output", type=Path, default=Path("e5_logistic_results.zip"))
    parser.add_argument("--seed", type=int, default=config.SEED_FOLLOWUP, help="development split seed")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--C", type=float, default=1.0, help="inverse L2 strength")
    parser.add_argument("--batch-size", type=int, default=None, help="default: 32 on GPU, 8 on CPU")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    # ml libraries are only needed for the run itself
    import sklearn
    import torch
    import transformers
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from transformers import AutoModel, AutoTokenizer

    # inputs and the fixed development split
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    development, test = read_inputs(args.inputs)
    train, validation = development_split(development, args.seed)
    split_hash = split_sha256(train, validation)
    if split_hash != SPLIT_SHA256:
        LOGGER.warning("Development split differs from the paper's runs; results will not match the paper.")
    held = {r["id"] for r in test}

    # frozen encoder
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    encoder = AutoModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True).to(device)
    encoder.requires_grad_(False)
    encoder.eval()
    batch_size = args.batch_size or (32 if device.type == "cuda" else 8)

    @torch.inference_mode()
    def embed(rows: list[dict]) -> np.ndarray:
        """Unit-length sentence vectors, shape (len(rows), hidden size)."""
        # mean-pool over real tokens, then l2-normalize
        vectors = []
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            inputs = tokenizer(
                ["query: " + r["text"] for r in batch],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)
            hidden = encoder(**inputs).last_hidden_state  # (batch, tokens, hidden)
            mask = inputs["attention_mask"].unsqueeze(-1)  # (batch, tokens, 1)
            means = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            vectors.append(torch.nn.functional.normalize(means, dim=1).cpu().numpy())
        vectors = np.concatenate(vectors)
        if vectors.shape != (len(rows), encoder.config.hidden_size) or not np.isfinite(vectors).all():
            raise ValueError("Bad embeddings")
        return vectors

    def macro(truth, predicted) -> float:
        return float(f1_score(truth, predicted, labels=[False, True], average="macro", zero_division=0))

    # fit the logistic head; pick the yes cutoff on validation
    started = time.perf_counter()
    classifier = LogisticRegression(C=args.C, solver="lbfgs", class_weight="balanced", max_iter=1000)
    classifier.fit(embed(train), [r["label"] == "YES" for r in train])
    if max(classifier.n_iter_) >= classifier.max_iter:
        raise ValueError("Logistic regression did not converge")
    validation_scores = classifier.predict_proba(embed(validation))[:, 1]
    validation_labels = [r["label"] == "YES" for r in validation]
    curve = [(cut, macro(validation_labels, validation_scores >= cut)) for cut in THRESHOLD_GRID]
    cutoff, validation_f1 = max(curve, key=lambda pair: (pair[1], -round(abs(pair[0] - 0.5), 6), -pair[0]))
    LOGGER.info("YES cutoff %.2f (validation macro-F1 %.3f)", cutoff, validation_f1)

    # held-out predictions per version
    scores = classifier.predict_proba(embed(test))[:, 1]
    predictions = [
        {k: row[k] for k in ("id", "version", "gpt", "gemini")}
        | {"e5": "YES" if score >= cutoff else "NO", "e5_p_yes": float(score)}
        for row, score in zip(test, scores)
    ]
    by_id = {(r["id"], r["version"]): r for r in predictions}

    # macro-f1 against each reference judge
    summary = []
    for version in VERSIONS:
        part = [r for r in predictions if r["version"] == version]
        predicted = np.array([r["e5"] == "YES" for r in part])
        summary.append(
            dict(
                model=NAME,
                version=version,
                n=len(part),
                yes=int(predicted.sum()),
                **{ref: macro([r[ref] == "YES" for r in part], predicted) for ref in REFERENCES},
            )
        )
    for row in summary:
        row["yes_change_from_ja"] = row["yes"] - summary[0]["yes"]

    # flips between japanese and each translation
    flips = []
    for version in VERSIONS[1:]:
        for reference in REFERENCES:
            counts: Counter = Counter()
            for tid in held:
                ja, en = by_id[tid, "ja"], by_id[tid, version]
                changed, other_changed = ja["e5"] != en["e5"], ja[reference] != en[reference]
                counts["yes_to_no"] += changed and ja["e5"] == "YES"
                counts["no_to_yes"] += changed and ja["e5"] == "NO"
                counts["e5_flips"] += changed
                counts["reference_flips"] += other_changed
                counts["same_direction"] += changed and other_changed and ja["e5"] == ja[reference]
            flips.append(dict(version=version, reference=reference, n=len(held), **counts))

    # run record
    run = dict(
        checkpoint=MODEL,
        revision=REVISION,
        development_split_sha256=split_hash,
        encoder_trainable_parameters=0,
        prefix="query: ",
        pooling="attention-mask mean then L2 normalization",
        max_tokens=args.max_length,
        classifier=classifier.get_params(),
        seed=args.seed,
        trained_on="Japanese GPT majority",
        train=len(train),
        validation=len(validation),
        test_posts=len(held),
        threshold=cutoff,
        validation_macro_f1=validation_f1,
        validation_curve=curve,
        sklearn_version=sklearn.__version__,
        transformers_version=transformers.__version__,
        torch_version=torch.__version__,
        device=str(device),
        elapsed_seconds=time.perf_counter() - started,
    )

    # write everything into one zip
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        write_rows(folder / "holdout_predictions.csv", predictions)
        write_rows(folder / "model_comparison.csv", summary)
        write_rows(folder / "translation_flips.csv", flips)
        manifest = sorted(
            (r["id"], name) for name, part in (("train", train), ("validation", validation)) for r in part
        )
        write_rows(folder / "development_split.csv", [dict(id=tid, split=name) for tid, name in manifest])
        (folder / "run.json").write_text(json.dumps(run, indent=2, allow_nan=False), encoding="utf8")
        np.savez(
            folder / "logistic_head.npz",
            coef=classifier.coef_,
            intercept=classifier.intercept_,
            classes=classifier.classes_,
        )
        with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(folder.iterdir()):
                archive.write(path, path.name)
    LOGGER.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
