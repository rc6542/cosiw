# Evaluating the Impact of Machine Translation on Cross-Lingual Ragebait Classification

Code for "Evaluating the Impact of Machine Translation on Cross-Lingual Ragebait Classification"

1,557 Japanese posts from the test split of Qi et al.'s ragebait dataset were each translated
into English by Grok (X's built-in translation), Google NMT and Google Translation LLM. Every text
is judged YES/NO by `gpt-5.4-mini` (3 runs, majority vote) and `gemini-3.8-flash`. A *flip*
is a judge giving a translation a different label from the Japanese original.

## Setup

Python 3.12.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e . --no-deps        # makes `ragebait` importable from scripts/
pytest
```

Run every script from the repository root. Each takes `--help`.

Paid API steps also need:

| Variable | Used by |
|---|---|
| `OPENAI_API_KEY` | GPT judgments |
| `RAGEBAIT_GCP_PROJECT` | Google translation, Gemini (Vertex AI); `gcloud auth login` first |
| `RAGEBAIT_GCS_BUCKET` | Gemini batch jobs (`gs://...`) |
| `RAGEBAIT_GCP_PROJECT_NUMBER` | optional; also accepted as the model owner in translation responses |

Three scripts use other environments: `requirements-colab.txt` (scripts 42 and 43, Colab GPU) and
`requirements-qi.txt` (script 45, which needs transformers 5.6.2).

## Data

Tweet text is not distributed. `data/public/` holds everything else needed to recompute the
paper's tables and figures: post IDs, every LLM label (no reasons), the translator assignment,
classifier and encoder scores, CV folds, out-of-fold flip scores and the swapped phrases of
Experiment 2. `data/public/README.md` describes each file. It is written from the private study
data by `scripts/90_export_release.py`, which refuses any column holding or derived from text.

### Reproducing the paper from the public data

```bash
python scripts/91_reproduce_from_public.py --output-root out
```

This recomputes the translator, phrase-swap, prompt-language and flip-prediction tables and
both evaluation figures, offline and without text. Model fitting
(flip prediction, encoders, Qi et al.'s classifiers) and the case review need the text; their
saved scores and labels are used instead.

### Rehydrating the text

To rerun the full pipeline, fetch the posts yourself and write
`data/private/collected_posts_paired_v2.csv` with the columns
`tweet_id,url,original_ja,grok_translation,status,error`. `grok_translation` is the English text
X's "Translate post" shows. Every row needs both texts and `status` set to `extracted`; leave out
posts you could not fetch. Posts deleted since collection cannot be recovered, and Grok may
translate differently today, so a rehydrated cohort will not be identical to the paper's. The
scripts take the cohort size from the data, so a smaller cohort runs unchanged. If fewer posts
qualify, the word pairs (23) and the unchanged-label controls (20) continue with those and log
a warning. Script 23 excludes the 67 posts in `data/public/exp2_followup_excluded_ids.csv`, as in
the paper: the 24 case-review posts and 43 posts from earlier pilots whose code is not included,
so the list is a fixed input. The GPU encoder runs (42, 43) log a warning when their inputs differ from the paper's.

The author's choices in Experiment 2 are input files in `data/inputs/`:
`phrase_swaps.csv` (the 16 hand-chosen phrase swaps of `22_prepare_phrase_swaps.py`) and
`word_pairs.csv` (the candidate word pairs of `23_prepare_followups.py`). The phrase swaps name
their posts and English phrases, so with the default file they rerun only where your texts
still contain the paper's phrases; the others are skipped with a warning and listed in the
manifest. `91_reproduce_from_public.py` recomputes the phrase-swap table from the released labels.
To choose your own swaps from your case selection, write a CSV with the same columns and pass
`--swaps` (or `--word-pairs` for script 23); this repeats the paper's design on new swaps, not
its numbers. Script 21 needs case-review notes (`--notes`, format in its docstring).

The Japanese classification prompt is Qi et al.'s and is not redistributed. Download it as
described in `ragebait/prompts/ragebait_ja.SOURCE.md`; its hash is checked before every use.
The English prompt (Experiment 3) is `ragebait/prompts/ragebait_en.txt`.

The full pipeline reads and writes the private data folder. Outputs are written under
`--data-root` (default `data/private/`) unless `--output-root` is given. Saved files marked frozen
are compared on rerun, and a script stops if they differ. A run with non-default parameters
(`--seed`, `--epochs`, ...) must use a different `--output-root`. Model settings
(`--gpt-model`, `--gemini-model`, ...) are exempt: each run records them, and the later steps
read them from the runs, so a retired model can be replaced.

## Pipeline

Steps marked **paid** call an external API; their responses are cached in the run folders.
All other steps are offline and deterministic, except the GPU runs (42, 43, 45).

### Experiment 1: translator comparison

```bash
# Japanese + Grok texts: three GPT runs, one Gemini run (paid)
for run in annotation_both annotation_both_repeat_2 annotation_both_repeat_3; do
  python scripts/03_annotate.py gpt prepare --source data/private/collected_posts_paired_v2.csv --column both --run-dir data/private/$run
  python scripts/03_annotate.py gpt submit  --run-dir data/private/$run
  python scripts/03_annotate.py gpt collect --run-dir data/private/$run --wait
done
python scripts/03_annotate.py gemini prepare --source-run data/private/annotation_both --run-dir data/private/annotation_vertex_gemini_3_8_flash
python scripts/03_annotate.py gemini submit  --run-dir data/private/annotation_vertex_gemini_3_8_flash
python scripts/03_annotate.py gemini collect --run-dir data/private/annotation_vertex_gemini_3_8_flash --wait

python scripts/10_aggregate_judgments.py

# Google translations (paid), then the same judging for each system
for system in nmt tllm; do
  python scripts/02_translate.py prepare --system $system
  python scripts/02_translate.py run     --system $system   # rerun to retry rejected requests
  python scripts/02_translate.py collect --system $system
  dir=data/private/translation_google_$system
  for i in 1 2 3; do
    python scripts/03_annotate.py gpt prepare --source $dir/translated_posts.csv --column google_${system}_translation --run-dir $dir/gpt_run_$i
    python scripts/03_annotate.py gpt submit  --run-dir $dir/gpt_run_$i
    python scripts/03_annotate.py gpt collect --run-dir $dir/gpt_run_$i --wait
  done
  python scripts/03_annotate.py gemini prepare --source-run $dir/gpt_run_1 --run-dir $dir/gemini_vertex
  python scripts/03_annotate.py gemini submit  --run-dir $dir/gemini_vertex
  python scripts/03_annotate.py gemini collect --run-dir $dir/gemini_vertex --wait
done
# The TLLM Gemini batch had one server timeout, retried online with the identical request:
python scripts/03_annotate.py gemini recover --run-dir data/private/translation_google_tllm/gemini_vertex
# After any collect, `03_annotate.py {gpt,gemini} recover --run-dir RUN` retries each failed request
# once (at most 5% of the run). Posts still missing a label are left out of later counts, which
# report how many (excluded_missing_labels). A translation request rejected twice marks its posts
# failed (untranslated_posts); after a timeout, check billing and pass --retry-uncertain.

python scripts/11_compare_translators.py
python scripts/12_translator_overlap.py
```

### Experiment 2: case review and phrase swaps

```bash
python scripts/19_select_initial_cases.py
python scripts/20_select_review_cases.py
python scripts/21_code_review_cases.py              # needs review notes (--notes); skip without them
python scripts/22_prepare_phrase_swaps.py           # --swaps FILE for your own swaps
python scripts/24_run_online_judgments.py phrase16 --provider gpt       # paid
python scripts/24_run_online_judgments.py phrase16 --provider gemini    # paid
python scripts/23_prepare_followups.py             # --word-pairs FILE for your own pairs
python scripts/24_run_online_judgments.py followup20 --provider gpt     # paid
python scripts/24_run_online_judgments.py followup20 --provider gemini  # paid
python scripts/25_analyze_phrase_swaps.py --experiment all
```

### Experiment 3: prompt language

```bash
python scripts/30_prompt_language.py prepare
python scripts/30_prompt_language.py run --provider gpt --wait       # paid
python scripts/30_prompt_language.py run --provider gemini --wait    # paid
python scripts/30_prompt_language.py status
python scripts/31_prompt_language_report.py
```

### Experiments 4 and 5: classifiers and flip prediction

`50_flip_prediction.py prepare` creates the folds, and fold 1 is the classifier holdout, so it runs first.

```bash
python scripts/50_flip_prediction.py prepare
python scripts/50_flip_prediction.py train
python scripts/50_flip_prediction.py audit

python scripts/45_score_qi_classifiers.py     # separate env (requirements-qi.txt)
python scripts/40_finetune_distilmbert.py fetch
python scripts/40_finetune_distilmbert.py train
python scripts/44_build_colab_inputs.py       # -> analysis/week_final/colab/private_inputs.zip (contains text)
```

Run `notebooks/colab_encoders.ipynb` on a Colab GPU with `private_inputs.zip`. Copy the three
result zips it produces into `data/private/analysis/week_final/colab/`, then:

```bash
python scripts/41_compare_classifiers.py
python scripts/51_flip_prediction_qi.py
python scripts/52_bootstrap_ap_gain.py
python scripts/52_bootstrap_ap_gain.py --baseline constant
python scripts/60_paper_figures.py
```

## Paper tables and figures

| Paper | Script | Output |
|---|---|---|
| Translator flip rates (table) | 11 | `analysis/three_translators/flip_rates.csv`, `paired_tests.csv` |
| Flip overlap (figure) | 12, 60 | `analysis/three_translators/robustness/`, `analysis/figures/evaluation_overlap.png` |
| Phrase swaps (table) | 25 | `analysis/translation_phrase_experiment/`, `analysis/week_final/phrase_results.csv` |
| Prompt language (table) | 31 | `analysis/instruction_language_full/breakdown.csv` |
| Classifier label changes (figure) | 41, 60 | `analysis/week_final/encoder_comparison.csv`, `analysis/figures/evaluation_classifiers.png` |
| Flip prediction (table) | 50, 51, 52 | `analysis/ml_flip_prediction/metrics.csv`, `analysis/week_final/flip_model_comparison.csv`, `paired_ap.json`, `constant_baseline_ap.json` |

All paths are under the output root (`--output-root`, default: the data root, `data/private/`).
From the public data, `91_reproduce_from_public.py` writes all of these numbers and both figures.

## Layout

```
ragebait/            library code (config, I/O, statistics, tables, figures, LLM clients, prompts)
data/private/        the study data with text: rehydrated posts, API runs, analysis outputs
                     (gitignored, not distributed; default --data-root)
data/public/         released labels and scores (no text)
data/inputs/         the author's Experiment 2 choices: phrase swaps and word pairs
scripts/             one entry point per pipeline step, numbered in run order
notebooks/           Colab notebook for the GPU encoder runs
tests/               offline unit tests
```

`ragebait/config.py` holds the defaults used in the paper: models, temperature and
seeds. Change parameters with script flags, not by editing `config.py`.

## Reproducibility notes

- API models can change behind a fixed name. Every request and response is saved, and the
  analysis steps use only the saved responses.
- Gemini 3.8 Flash thinking cannot be turned off; GPT runs with `reasoning_effort=none`.
- The Colab GPU runs (42, 43, 45) are not bitwise reproducible.
- All Hugging Face checkpoints are pinned to a commit hash.
- `21_code_review_cases.py` reads the author's case-review notes, which are not released, so
  only its counts (`coded_cases.csv`) can be checked.

## AI Usage
LLMs were first used to resolve bugs and speed up the coding process for experiments. Then, LLMs were also used to refactor the entire codebase for publishing on GitHub. This means that all of the code may have been rewritten with LLMs.
