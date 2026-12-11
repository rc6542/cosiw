"""Central experiment configuration.

Every value is the default used in the paper.
Values a researcher may want to vary are exposed as ``--flags`` by the scripts in ``scripts/``;
change them there, not here.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "ragebait"  # private study data (not distributed); rehydrated text goes here

# ----------------------------------------------------------------------------- cohort
TRANSLATORS = ("grok", "nmt", "tllm")
TRANSLATOR_TITLES = {"grok": "Grok", "nmt": "Google NMT", "tllm": "Google Translation LLM"}
LABELS = ("YES", "NO")

# ----------------------------------------------------------------------------- LLM judges
GPT_MODEL = "gpt-5.4-mini"
GEMINI_MODEL = "gemini-3.8-flash"
TEMPERATURE = 0.2  # sent to both GPT and Gemini
GPT_REASONING_EFFORT = "none"
GEMINI_THINKING = "provider_default"  # Gemini 3.8 Flash thinking cannot be disabled
GPT_REPEATS = 3  # GPT runs per text (majority of 3); Gemini: 1 run in Exp. 1

# ----------------------------------------------------------------------------- Google Cloud
GCP_PROJECT = os.environ.get("RAGEBAIT_GCP_PROJECT", "")
GCS_BUCKET = os.environ.get("RAGEBAIT_GCS_BUCKET", "")

# project number accepted as the model owner in translation responses (optional)
GCP_PROJECT_NUMBER = os.environ.get("RAGEBAIT_GCP_PROJECT_NUMBER", "")
TRANSLATION_MODELS = {"nmt": "general/nmt", "tllm": "general/translation-llm"}

# ----------------------------------------------------------------------------- seeds
SEED_TWO_SYSTEM_BOOTSTRAP = 20261030  # Grok vs one Google system (11_compare_translators.py)
SEED_TRANSLATOR_BOOTSTRAP = 20261105  # three-way comparison; original 9-case selection
SEED_CASE_REVIEW = 20261112  # unchanged-control sampling; 16-post request orders
SEED_CV_FOLDS = 20261113  # StratifiedGroupKFold for flip prediction
SEED_FOLLOWUP = 20261119  # 20/24-post follow-ups, prompt study, encoders, AP bootstrap

BOOTSTRAP_RESAMPLES = 5000  # drawn as 50 blocks x 100 (see stats.paired_bootstrap_means)
