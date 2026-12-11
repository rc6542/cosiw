"""Experiment 5: paired source-post bootstrap of the AP gain from adding Qi scores (paper's flip-prediction table).

The out-of-fold predictions are fixed. Each resample draws as many source posts as the cohort has, with replacement
(``np.random.default_rng(seed).integers``); a pair's weight is its post's draw count, so the
three translations of a post stay together. Both models are scored with the same weights.
Interval: 2.5% and 97.5% quantiles of AP(style_and_qi) - AP(baseline).

Baselines: "style" = the saved style-only model; "constant" = a constant score (AP = prevalence).
Output: analysis/week_final/paired_ap.json (style) or constant_baseline_ap.json (constant).
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from ragebait import cli, config, tables

LOGGER = logging.getLogger("bootstrap_ap_gain")
FOLDER = "analysis/week_final"


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("--baseline", choices=("style", "constant"), default="style")
    parser.add_argument("--seed", type=int, default=config.SEED_FOLLOWUP)
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args()
    cli.setup_logging()
    output_root = cli.resolve_output_root(args, {"seed": config.SEED_FOLLOWUP, "resamples": 1000})
    scores = pd.read_csv(args.data_root / FOLDER / "new_oof.csv", dtype={"pair_id": str})
    data = pd.read_csv(args.data_root / "analysis/ml_flip_prediction/splits.csv", dtype={"tweet_id": str})
    out = tables.ap_gain_summary(scores, data, args.baseline, args.seed, args.resamples)

    destination = output_root / FOLDER
    destination.mkdir(parents=True, exist_ok=True)
    filename = "paired_ap.json" if args.baseline == "style" else "constant_baseline_ap.json"
    (destination / filename).write_text(json.dumps(out, indent=2), encoding="utf8")
    LOGGER.info("%s", out)


if __name__ == "__main__":
    main()
