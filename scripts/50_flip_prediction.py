"""Experiment 5: predict which Japanese/English pairs flip label, with grouped 5-fold CV (CPU).

prepare: one row per (post, translator), 4,671 pairs in the paper. Features: the nine style features of the
         Japanese text, their English-minus-Japanese differences, log((en_chars+1)/(ja_chars+1)),
         translator, and TF-IDF text (Japanese char 2-4-grams, English word 1-2-grams). Targets:
         gpt_flip / gemini_flip (Japanese and English majority labels differ). Posts sharing any
         identical cleaned text are grouped (union-find) and folds are assigned with
         StratifiedGroupKFold(5, shuffle, seed) stratified on gpt_flip.
train:   4 models x 2 targets x 5 folds; out-of-fold scores, metrics at threshold 0.5.
audit:   reload every fitted pipeline, re-predict, recompute metrics, plot precision-recall.

Output: analysis/ml_flip_prediction/
"""

from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "2")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.metadata  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from ragebait import cli, config  # noqa: E402
from ragebait.io_utils import load_json, markdown_table, require, save_json, sha256_file, write_markdown  # noqa: E402
from ragebait.text_features import FEATURES, clean, lexical_text, style_features  # noqa: E402

LOGGER = logging.getLogger("flip_prediction")
FOLDER = "analysis/ml_flip_prediction"
SOURCE = "analysis/three_translators/paired_posts.csv"
PROVIDERS = ("gpt", "gemini")
MODELS = ("always_no_flip", "style_logreg", "text_logreg", "combined_logreg")
NUMERIC = [f"ja_{f}" for f in FEATURES] + [f"delta_{f}" for f in FEATURES] + ["log_length_ratio"]
MODEL_INPUTS = NUMERIC + ["ja_text", "en_text", "translator"]
N_FOLDS = 5
THRESHOLD = 0.5
THREADS = 2
ID_TYPES = {"pair_id": str, "tweet_id": str, "group_id": str}


# ============================================================================ prepare


def duplicate_groups(source: pd.DataFrame) -> dict[str, str]:
    """Map each post to the smallest post ID it shares any identical cleaned text with (transitively)."""
    parent = {tid: tid for tid in source.tweet_id}

    def find(tid: str) -> str:
        while parent[tid] != tid:
            parent[tid] = parent[parent[tid]]
            tid = parent[tid]
        return tid

    first: dict[str, str] = {}
    for row in source.itertuples(index=False):
        for column in ("original_ja", "grok_translation", "nmt_translation", "tllm_translation"):
            text = clean(getattr(row, column))
            require(bool(text), f"Empty text: {row.tweet_id}")
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in first:
                a, b = find(row.tweet_id), find(first[digest])
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                first[digest] = row.tweet_id
    return {tid: find(tid) for tid in source.tweet_id}


def build_dataset(source: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Feature table with targets, duplicate groups and CV folds (3 rows per post)."""
    groups = duplicate_groups(source)

    # one row per (post, translator) pair
    rows = []
    for row in source.itertuples(index=False):
        ja = style_features(row.original_ja)
        for translator in config.TRANSLATORS:
            en_text = getattr(row, f"{translator}_translation")
            en = style_features(en_text)
            entry = {
                "pair_id": f"{row.tweet_id}_{translator}",
                "tweet_id": row.tweet_id,
                "group_id": groups[row.tweet_id],
                "translator": translator,
                "ja_text": lexical_text(row.original_ja),
                "en_text": lexical_text(en_text),
            }

            # flip targets: japanese vs english majority label
            for provider in PROVIDERS:
                a, b = getattr(row, f"{provider}_ja"), getattr(row, f"{provider}_{translator}")
                require(a in config.LABELS and b in config.LABELS, f"Invalid label: {row.tweet_id}")
                entry[f"{provider}_flip"] = int(a != b)

            # style features of the japanese text and the english - japanese deltas
            for feature in FEATURES:
                entry[f"ja_{feature}"] = ja[feature]
                entry[f"delta_{feature}"] = en[feature] - ja[feature]
            entry["log_length_ratio"] = float(np.log((en["chars"] + 1) / (ja["chars"] + 1)))
            rows.append(entry)

    # sanity checks on the pair table
    data = pd.DataFrame(rows)
    require(data.pair_id.is_unique and data.groupby("tweet_id").size().eq(3).all(), "Bad pair table")
    require(bool(np.isfinite(data[NUMERIC].to_numpy()).all()), "Non-finite feature")

    # grouped, stratified folds (duplicate posts share a fold)
    data["fold"] = -1
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for fold, (_, test) in enumerate(splitter.split(data, data.gpt_flip, groups=data.group_id), 1):
        data.loc[test, "fold"] = fold
    require(bool(data.groupby("group_id").fold.nunique().eq(1).all()), "A duplicate group spans folds")
    return data


def verify_inputs(folder: Path, data_root: Path) -> dict:
    """Check the frozen source, dataset and splits against manifest.json."""
    manifest = load_json(folder / "manifest.json")
    for path, key in (
        (data_root / SOURCE, "source_sha256"),
        (folder / "dataset.csv", "dataset_sha256"),
        (folder / "splits.csv", "splits_sha256"),
    ):
        require(sha256_file(path) == manifest[key], f"Frozen input changed: {path}")
    return manifest


def prepare(folder: Path, data_root: Path, seed: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "manifest.json").exists():
        require(verify_inputs(folder, data_root)["seed"] == seed, "--seed differs from the frozen manifest")
        LOGGER.info("Using the existing frozen dataset and splits.")
        return

    # build the pair table from the cohort
    source = pd.read_csv(data_root / SOURCE, dtype=str, keep_default_na=False)
    require(source.tweet_id.is_unique, "Duplicate source posts")
    data = build_dataset(source, seed)

    # freeze the dataset, the splits and a manifest
    data.to_csv(folder / "dataset.csv", index=False, encoding="utf-8-sig")
    data[["pair_id", "tweet_id", "group_id", "translator", "fold", "gpt_flip", "gemini_flip"]].to_csv(
        folder / "splits.csv", index=False, encoding="utf-8-sig"
    )
    save_json(
        folder / "manifest.json",
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "source_path": SOURCE,
            "source_sha256": sha256_file(data_root / SOURCE),
            "dataset_sha256": sha256_file(folder / "dataset.csv"),
            "splits_sha256": sha256_file(folder / "splits.csv"),
            "posts": len(source),
            "pairs": len(data),
            "duplicate_groups": int(data.group_id.nunique()),
            "numeric_features": NUMERIC,
            "model_inputs": MODEL_INPUTS,
            "models": list(MODELS),
            "targets": {
                p: {"flips": int(data[f"{p}_flip"].sum()), "prevalence": float(data[f"{p}_flip"].mean())}
                for p in PROVIDERS
            },
            "model_settings": {
                "C": 1.0,
                "penalty": "L2",
                "class_weight": "balanced",
                "solver": "liblinear",
                "max_iter": 3000,
                "threshold": THRESHOLD,
            },
            "packages": {
                k: importlib.metadata.version(k)
                for k in ("scikit-learn", "numpy", "pandas", "scipy", "joblib", "emoji")
            },
            "python": sys.version,
        },
        trailing_newline=True,
        allow_nan=False,
        atomic=True,
    )
    LOGGER.info("%d pairs in %d duplicate groups", len(data), data.group_id.nunique())


# ============================================================================ train


def build_model(kind: str, seed: int) -> Pipeline:
    """Translator one-hot + (scaled style features) + (TF-IDF texts) -> L2 logistic regression."""
    # every model sees the translator
    blocks = [("translator", OneHotEncoder(handle_unknown="ignore"), ["translator"])]

    # scaled style features
    if kind in ("style_logreg", "combined_logreg"):
        blocks.append(("style", StandardScaler(), NUMERIC))

    # tf-idf: japanese character n-grams, english word n-grams
    if kind in ("text_logreg", "combined_logreg"):
        blocks += [
            (
                "ja",
                TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=3, max_features=20000, sublinear_tf=True),
                "ja_text",
            ),
            (
                "en",
                TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True),
                "en_text",
            ),
        ]

    # balanced l2 logistic regression on the stacked features
    return Pipeline(
        [
            ("features", ColumnTransformer(blocks, sparse_threshold=1.0)),
            (
                "model",
                LogisticRegression(C=1, class_weight="balanced", solver="liblinear", max_iter=3000, random_state=seed),
            ),
        ]
    )


def metrics(y: np.ndarray, scores: np.ndarray) -> dict:
    """Ranking metrics and threshold-0.5 classification metrics. y, scores: shape (n,)."""
    predicted = scores >= THRESHOLD
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "pairs": int(len(y)),
        "flips": int(np.sum(y)),
        "prevalence": float(np.mean(y)),
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "accuracy": float(accuracy_score(y, predicted)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def fitted_model(
    path: Path,
    kind: str,
    seed: int,
    manifest: dict,
    provider: str,
    fold: int,
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_train: np.ndarray,
) -> Pipeline:
    """Load a cached fold pipeline fitted on the same data and rows, or fit and save one."""
    # reuse a cached pipeline only if it was fit on the same rows
    if path.exists():
        saved = joblib.load(path)  # only load trusted local files
        require(
            saved["dataset_sha256"] == manifest["dataset_sha256"]
            and saved["train_pair_ids"] == train.pair_id.tolist()
            and saved["test_pair_ids"] == test.pair_id.tolist(),
            f"Cached model does not match: {path}",
        )
        return saved["pipeline"]

    # otherwise fit (convergence warnings are errors) and cache it
    model = build_model(kind, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(train[MODEL_INPUTS], y_train)
    joblib.dump(
        {
            "pipeline": model,
            "dataset_sha256": manifest["dataset_sha256"],
            "provider": provider,
            "model": kind,
            "fold": fold,
            "train_pair_ids": train.pair_id.tolist(),
            "test_pair_ids": test.pair_id.tolist(),
        },
        path,
        compress=3,
    )
    return model


def train(folder: Path, data_root: Path, seed: int) -> None:
    manifest = verify_inputs(folder, data_root)
    require(manifest["seed"] == seed, "--seed differs from the frozen manifest (cached models use its seed)")
    data = pd.read_csv(folder / "dataset.csv", dtype=ID_TYPES, keep_default_na=False)
    (folder / "models").mkdir(exist_ok=True)
    predictions, fold_rows, overall, by_translator, audit_rows = [], [], [], [], []
    started = time.perf_counter()
    folds = data.fold.to_numpy()

    # 2 judges x 4 models x 5 folds
    with threadpool_limits(limits=THREADS):
        for provider in PROVIDERS:
            y = data[f"{provider}_flip"].to_numpy(dtype=int)
            for kind in MODELS:
                scores = np.full(len(data), np.nan)
                for fold in range(1, N_FOLDS + 1):
                    # grouped split: no duplicate group in both train and test
                    train_idx, test_idx = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
                    train_rows, test_rows = data.iloc[train_idx], data.iloc[test_idx]
                    train_groups, test_groups = set(train_rows.group_id), set(test_rows.group_id)
                    require(train_groups.isdisjoint(test_groups), "Train and test share a group")

                    # fit (or load) the fold model and score the held-out fold
                    tick = time.perf_counter()
                    n_features = iterations = 0
                    if kind == "always_no_flip":
                        scores[test_idx] = 0.0
                    else:
                        model = fitted_model(
                            folder / "models" / f"{provider}_{kind}_fold_{fold}.joblib",
                            kind,
                            seed,
                            manifest,
                            provider,
                            fold,
                            train_rows,
                            test_rows,
                            y[train_idx],
                        )
                        scores[test_idx] = model.predict_proba(test_rows[MODEL_INPUTS])[:, 1]
                        n_features = int(model.named_steps["model"].n_features_in_)
                        iterations = int(model.named_steps["model"].n_iter_.max())

                    # per-fold metrics and training audit
                    row = {"provider": provider, "model": kind, "fold": fold, **metrics(y[test_idx], scores[test_idx])}
                    fold_rows.append(row)
                    audit_rows.append(
                        {
                            "provider": provider,
                            "model": kind,
                            "fold": fold,
                            "train_pairs": len(train_idx),
                            "test_pairs": len(test_idx),
                            "train_post_groups": len(train_groups),
                            "test_post_groups": len(test_groups),
                            "group_overlap": 0,
                            "feature_count": n_features,
                            "iterations": iterations,
                            "elapsed_seconds": time.perf_counter() - tick,
                        }
                    )
                    LOGGER.info("%s %s fold %d: AP=%.3f", provider, kind, fold, row["average_precision"])

                # out-of-fold metrics and predictions of this model
                require(bool(np.isfinite(scores).all()), "Missing out-of-fold score")
                overall.append({"provider": provider, "model": kind, **metrics(y, scores)})
                frame = data[["pair_id", "tweet_id", "group_id", "translator", "fold"]].copy()
                frame["provider"], frame["model"], frame["target"], frame["score"] = provider, kind, y, scores
                frame["predicted_flip"] = (scores >= THRESHOLD).astype(int)
                predictions.append(frame)

                # metrics per translator
                for translator in config.TRANSLATORS:
                    mask = data.translator.to_numpy() == translator
                    by_translator.append(
                        {
                            "provider": provider,
                            "model": kind,
                            "translator": translator,
                            **metrics(y[mask], scores[mask]),
                        }
                    )

    # write predictions, metric tables and summary
    pd.concat(predictions, ignore_index=True).to_csv(folder / "oof_predictions.csv", index=False, encoding="utf-8-sig")
    for name, rows in (
        ("metrics", overall),
        ("fold_metrics", fold_rows),
        ("translator_metrics", by_translator),
        ("training_audit", audit_rows),
    ):
        pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_posts": int(data.tweet_id.nunique()),
        "translation_pairs": len(data),
        "groups": manifest["duplicate_groups"],
        "primary_metric": "Average precision",
        "fixed_threshold": THRESHOLD,
        "targets": manifest["targets"],
        "metrics": overall,
        "elapsed_seconds": time.perf_counter() - started,
        "cpu_threads_limit": THREADS,
        "source_hash_unchanged": sha256_file(data_root / SOURCE) == manifest["source_sha256"],
        "all_train_test_groups_disjoint": True,
        "trained_fold_pipelines": len(PROVIDERS) * (len(MODELS) - 1) * N_FOLDS,
        "oof_predictions": len(data) * len(MODELS) * len(PROVIDERS),
    }
    save_json(folder / "summary.json", summary, trailing_newline=True, allow_nan=False, atomic=True)

    # barebones report
    columns = ["average_precision", "roc_auc", "precision", "recall", "f1", "balanced_accuracy", "accuracy"]
    write_markdown(
        folder / "REPORT.md",
        [
            "# Flip prediction: grouped 5-fold out-of-fold metrics",
            "",
            f"{len(data)} pairs, {data.tweet_id.nunique()} posts, {manifest['duplicate_groups']} groups. "
            f"Threshold {THRESHOLD}.",
            "",
            markdown_table(
                ["Judge", "Model", "AP", "ROC-AUC", "Precision", "Recall", "F1", "Balanced acc.", "Accuracy"],
                [[r["provider"], r["model"], *(f"{r[k]:.3f}" for k in columns)] for r in overall],
            ),
        ],
    )


# ============================================================================ audit


def plot_precision_recall(predictions: pd.DataFrame, manifest: dict, folder: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # colors and labels per model
    colors = {"style_logreg": "#3576A8", "text_logreg": "#A16C9F", "combined_logreg": "#188577"}
    names = {"style_logreg": "Style", "text_logreg": "Text (TF-IDF)", "combined_logreg": "Style + text"}
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )

    # one panel per judge: constant baseline and the three models
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), sharey=True, layout="constrained")
    for ax, provider in zip(axes, PROVIDERS):
        prevalence = manifest["targets"][provider]["prevalence"]
        ax.axhline(prevalence, color="#7B8492", linestyle="--", linewidth=1.2, label=f"Constant: AP {prevalence:.3f}")
        for kind in colors:
            rows = predictions[(predictions.provider == provider) & (predictions.model == kind)]
            precision, recall, _ = precision_recall_curve(rows.target, rows.score)
            ax.step(
                recall,
                precision,
                where="post",
                color=colors[kind],
                linewidth=1.6,
                label=f"{names[kind]}: AP {average_precision_score(rows.target, rows.score):.3f}",
            )
        ax.set(title=f"{provider.upper()} flips", xlabel="Recall", xlim=(0, 1), ylim=(0, 1.02))
        ax.grid(alpha=0.15)
        ax.legend(loc="upper right", frameon=False, fontsize=8)

    # save png and pdf
    axes[0].set_ylabel("Precision")
    fig.savefig(folder / "precision_recall.png", dpi=180)
    fig.savefig(folder / "precision_recall.pdf")
    plt.close(fig)


def audit(folder: Path, data_root: Path) -> None:
    """Reload all fitted pipelines, re-predict their test folds and recompute the metrics."""
    manifest = verify_inputs(folder, data_root)
    data = pd.read_csv(folder / "dataset.csv", dtype=ID_TYPES, keep_default_na=False)
    predictions = pd.read_csv(folder / "oof_predictions.csv", dtype=ID_TYPES, keep_default_na=False)
    saved_metrics = pd.read_csv(folder / "metrics.csv")

    # prediction table: complete, unique, no target among the inputs
    require(len(predictions) == len(data) * len(MODELS) * len(PROVIDERS), "Wrong prediction count")
    require(not predictions.duplicated(["provider", "model", "pair_id"]).any(), "Duplicate prediction")
    require(
        not set(MODEL_INPUTS) & {"gpt_flip", "gemini_flip", "tweet_id", "group_id", "fold", "pair_id"},
        "Target or ID among model inputs",
    )

    # per (judge, model): check folds, targets, scores and metrics
    verified = 0
    ids = set(data.pair_id)
    with threadpool_limits(limits=THREADS):
        for (provider, kind), rows in predictions.groupby(["provider", "model"], sort=True):
            require(set(rows.pair_id) == ids, f"Missing predictions: {provider} {kind}")
            joined = rows.merge(
                data[["pair_id", "fold", f"{provider}_flip"]],
                on="pair_id",
                validate="one_to_one",
                suffixes=("_prediction", "_frozen"),
            )
            require(
                bool(
                    joined.fold_prediction.eq(joined.fold_frozen).all()
                    and joined.target.eq(joined[f"{provider}_flip"]).all()
                ),
                "Fold or target differs",
            )
            require(bool(rows.score.between(0, 1).all()), "Score outside [0, 1]")
            expected = saved_metrics[(saved_metrics.provider == provider) & (saved_metrics.model == kind)].iloc[0]
            require(
                bool(
                    np.isclose(average_precision_score(rows.target, rows.score), expected.average_precision)
                    and np.isclose(roc_auc_score(rows.target, rows.score), expected.roc_auc)
                ),
                "Metric differs",
            )
            require(bool(rows.predicted_flip.eq((rows.score >= THRESHOLD).astype(int)).all()), "Threshold differs")

            # the constant baseline has no fitted pipeline
            if kind == "always_no_flip":
                require(bool(rows.score.eq(0).all()), "Constant baseline is not 0")
                continue

            # reload each fold pipeline and re-predict its test fold
            for fold in range(1, N_FOLDS + 1):
                saved = joblib.load(folder / "models" / f"{provider}_{kind}_fold_{fold}.joblib")
                train_rows, test_rows = data[data.fold != fold], data[data.fold == fold]
                require(
                    saved["train_pair_ids"] == train_rows.pair_id.tolist()
                    and saved["test_pair_ids"] == test_rows.pair_id.tolist()
                    and saved["dataset_sha256"] == manifest["dataset_sha256"],
                    "Saved model rows differ",
                )
                pipeline = saved["pipeline"]

                # scaler statistics must come from the training rows only
                if kind in ("style_logreg", "combined_logreg"):
                    scaler = pipeline.named_steps["features"].named_transformers_["style"]
                    require(
                        int(scaler.n_samples_seen_) == len(train_rows)
                        and bool(np.allclose(scaler.mean_, train_rows[NUMERIC].to_numpy().mean(axis=0))),
                        "Scaler was not fitted on the training rows only",
                    )
                repeated = pipeline.predict_proba(test_rows[MODEL_INPUTS])[:, 1]
                recorded = rows.set_index("pair_id").loc[test_rows.pair_id, "score"].to_numpy()
                require(bool(np.allclose(repeated, recorded, rtol=1e-10, atol=1e-12)), "Re-prediction differs")
                verified += 1

    # plot and write the audit record
    plot_precision_recall(predictions, manifest, folder)
    save_json(
        folder / "final_audit.json",
        {
            "verified_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PASS",
            "prediction_rows": len(predictions),
            "trained_pipelines_reloaded_and_repredicted": verified,
            "source_posts": int(data.tweet_id.nunique()),
            "translation_pairs": len(data),
            "train_test_post_and_duplicate_groups_disjoint": True,
            "scalers_match_training_rows_only": True,
            "targets_excluded_from_inputs": True,
            "metrics_recomputed_from_oof_predictions": True,
            "source_hashes_unchanged": True,
            "artifact_sha256": {
                name: sha256_file(folder / name)
                for name in (
                    "manifest.json",
                    "dataset.csv",
                    "splits.csv",
                    "metrics.csv",
                    "summary.json",
                    "oof_predictions.csv",
                )
            },
        },
        ensure_ascii=True,
        trailing_newline=True,
    )
    LOGGER.info("Audit passed: %d pipelines re-predicted", verified)


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("command", choices=("prepare", "train", "audit"))
    parser.add_argument(
        "--seed", type=int, default=config.SEED_CV_FOLDS, help="fold assignment and liblinear random_state"
    )
    args: argparse.Namespace = parser.parse_args()
    cli.setup_logging()
    folder = cli.resolve_output_root(args, {"seed": config.SEED_CV_FOLDS}) / FOLDER
    if args.command == "prepare":
        prepare(folder, args.data_root, args.seed)
    elif args.command == "train":
        train(folder, args.data_root, args.seed)
    else:
        audit(folder, args.data_root)


if __name__ == "__main__":
    main()
