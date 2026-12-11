"""Experiment 5: add Qi et al.'s three Japanese classifier scores to flip prediction.

Inputs per pair: p = the three classifiers' P(YES) on the Japanese text (shape (n, 3)),
|p - 0.5| and std(p) across the three (7 columns), alone ("qi_scores") or appended to the style
inputs of 50_flip_prediction.py ("style_and_qi"). "prior_style" reuses the saved style_logreg
out-of-fold scores. Same folds; StandardScaler + balanced L2 logistic regression (liblinear).

Also writes per-translator style-feature summaries and their unadjusted association with flips.
Output: analysis/week_final/ flip_model_comparison.csv, new_oof.csv, style_changes.csv,
style_associations.csv.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ragebait import cli, config
from ragebait.io_utils import require

LOGGER = logging.getLogger("flip_prediction_qi")
FOLDER = "analysis/week_final"
QI_MODELS = ("tohoku", "rinna", "line")
SCORE_COLUMNS = [f"{m}_ja_p_yes" for m in QI_MODELS]
PROVIDERS = ("gpt", "gemini")
N_FOLDS = 5
THREADS = 2


def read(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"tweet_id": str, "group_id": str}, keep_default_na=False)


def qi_inputs(probabilities: np.ndarray) -> np.ndarray:
    """(n, 3) P(YES) -> (n, 7): scores, distances from 0.5, standard deviation across classifiers."""
    require(bool(np.all((probabilities >= 0) & (probabilities <= 1))), "Score outside [0, 1]")
    return np.column_stack([probabilities, np.abs(probabilities - 0.5), np.std(probabilities, axis=1)])


def style_inputs(data: pd.DataFrame) -> np.ndarray:
    """The style inputs of 50_flip_prediction.py with translator as dummy columns."""
    numeric = [
        c for c in data if c.startswith("delta_") or c == "log_length_ratio" or (c.startswith("ja_") and c != "ja_text")
    ]
    return np.column_stack([data[numeric], pd.get_dummies(data.translator).astype(int)])


def cross_validated_scores(X: np.ndarray, y: np.ndarray, folds: pd.Series, seed: int) -> np.ndarray:
    scores = np.zeros(len(y))
    for fold in range(1, N_FOLDS + 1):
        test = folds.eq(fold)
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=1, class_weight="balanced", solver="liblinear", random_state=seed)
        )
        model.fit(X[~test], y[~test])
        scores[test] = model.predict_proba(X[test])[:, 1]
    return scores


def style_tables(data: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Per translator and feature: Japanese/English means, and flip rates when the feature changes."""
    styles, effects = [], []
    features = [c[len("delta_") :] for c in data if c.startswith("delta_")]
    for system, group in data.groupby("translator"):
        for feature in features:
            source, change = group[f"ja_{feature}"], group[f"delta_{feature}"]
            styles.append(
                dict(
                    system=system,
                    feature=feature,
                    pairs=len(group),
                    source_mean=source.mean(),
                    english_mean=(source + change).mean(),
                    mean_change=change.mean(),
                    gain=(change > 0).sum(),
                    loss=(change < 0).sum(),
                )
            )

            # flip rates when the feature changed vs when it was preserved
            for provider in PROVIDERS:
                changed, target = change != 0, group[f"{provider}_flip"]
                effects.append(
                    dict(
                        system=system,
                        feature=feature,
                        evaluator=provider,
                        feature_changed=int(changed.sum()),
                        feature_preserved=int((~changed).sum()),
                        flips_changed=int(target[changed].sum()),
                        flips_preserved=int(target[~changed].sum()),
                        rate_changed=target[changed].mean(),
                        rate_preserved=target[~changed].mean(),
                        mean_delta_flip=change[target == 1].mean(),
                        mean_delta_stable=change[target == 0].mean(),
                    )
                )
    return styles, effects


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=config.SEED_FOLLOWUP, help="liblinear random_state")
    args = parser.parse_args()
    cli.setup_logging()
    output_root = cli.resolve_output_root(args, {"seed": config.SEED_FOLLOWUP})

    # pair table, cohort and qi scores
    pairs = read(args.data_root / "analysis/ml_flip_prediction/dataset.csv")
    posts = read(args.data_root / "analysis/three_translators/paired_posts.csv")
    qi = read(args.data_root / "posts_with_three_classifiers.csv")
    historical = read(args.data_root / "analysis/ml_flip_prediction/oof_predictions.csv")
    require(
        posts.tweet_id.is_unique and qi.tweet_id.is_unique and set(posts.tweet_id) == set(qi.tweet_id),
        "Qi scores do not cover the cohort",
    )

    # join qi scores to the pair table
    joined = posts.merge(qi, on="tweet_id", validate="one_to_one", suffixes=("", "_qi"))
    require(bool(joined.original_ja.eq(joined.original_ja_qi).all()), "Qi input text differs")
    data = pairs.merge(qi[["tweet_id"] + SCORE_COLUMNS], on="tweet_id", validate="many_to_one")
    require(len(data) == 3 * len(posts) and data.groupby("tweet_id").fold.nunique().max() == 1, "Bad pair table")

    # cross-validated ap for each set of inputs
    aux = qi_inputs(data[SCORE_COLUMNS].to_numpy())
    base = style_inputs(data)
    results, saved = [], []
    with threadpool_limits(limits=THREADS):
        for provider in PROVIDERS:
            # targets must match the saved predictions
            y = data[f"{provider}_flip"].to_numpy()
            prior = historical[(historical.provider == provider) & (historical.model == "style_logreg")]
            prior = prior.set_index("pair_id").loc[data.pair_id]
            require(bool(np.array_equal(y, prior.target)), "Targets differ from the saved predictions")
            for name, X in (("prior_style", None), ("qi_scores", aux), ("style_and_qi", np.column_stack([base, aux]))):
                scores = prior.score.to_numpy() if X is None else cross_validated_scores(X, y, data.fold, args.seed)
                results.append(
                    dict(
                        target=provider,
                        inputs=name,
                        AP=average_precision_score(y, scores),
                        ROC_AUC=roc_auc_score(y, scores),
                    )
                )
                saved += [
                    dict(pair_id=i, provider=provider, variant=name, score=s) for i, s in zip(data.pair_id, scores)
                ]

    # style change tables
    styles, effects = style_tables(data)

    # write results
    destination = output_root / FOLDER
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(destination / "flip_model_comparison.csv", index=False)
    pd.DataFrame(saved).to_csv(destination / "new_oof.csv", index=False)
    pd.DataFrame(styles).to_csv(destination / "style_changes.csv", index=False)
    pd.DataFrame(effects).to_csv(destination / "style_associations.csv", index=False)
    LOGGER.info("\n%s", pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
