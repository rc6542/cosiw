# Public data

Written by `scripts/90_export_release.py`. No post text, translations, LLM reasons or raw
responses. Labels are YES/NO. See the repository README for how each table is used.

| File | Rows | Columns | Description |
|---|---:|---|---|
| `tweet_ids.csv` | 1,557 | tweet_id | The 1,557 recovered posts, in cohort order. |
| `qi_test_ids.csv` | 2,000 | tweet_id, status | All 2,000 IDs of Qi et al.'s test split. status: recovered or unavailable (post could not be retrieved when collected). |
| `exp1_judgments.csv` | 24,912 | tweet_id, version, judge, run, label | Experiment 1. version: ja (original) or the translator (grok, nmt, tllm). judge: gpt (runs 1-3) or gemini (run 1). Japanese prompt. |
| `exp2_case_review.csv` | 24 | tweet_id, group, charged_wording, idiom_metaphor, omission_addition, changed_reference, grammatical_clarity | Experiment 2, 24-post case review: sample group and coded contrast categories (1 = present). |
| `exp2_phrase_contexts.csv` | 16 | experiment_id, tweet_id, group, category, system_a, system_b, span_a, span_b, historical_gpt_a, historical_gpt_a_votes, historical_gemini_a, historical_gpt_b, historical_gpt_b_votes, historical_gemini_b | Experiment 2, 16 phrase swaps: the span of translation A swapped with the span of translation B, and the Experiment 1 labels of A and B. |
| `exp2_phrase_variants.csv` | 64 | variant_id, experiment_id, tweet_id, frame, frame_system, donor_system, condition | The 64 judged texts: frame translation, donor of the swapped span, original or swapped. |
| `exp2_phrase_labels.csv` | 384 | provider, variant_id, repeat, status, label | Labels of the 64 texts, 3 runs per provider. |
| `exp2_followup_excluded_ids.csv` | 67 | tweet_id | Posts already examined before the follow-up selection, excluded from it (23_prepare_followups.py): the 24 case-review posts (scripts 19 and 20) and 43 posts from earlier pilots and notes whose code is not part of this repository. A fixed input; posts outside the cohort are left out. |
| `exp2_word_swaps.csv` | 20 | pair, tweet_id, a, b, left, right | Experiment 2 follow-up: word `left` in translation a swapped with word `right` in translation b. |
| `exp2_followup_variants.csv` | 176 | variant_id, tweet_id, system, condition, instruction | Follow-up texts: word swaps (condition original/swap) and the 24-post prompt pilot (condition prompt; system ja = Japanese text). instruction: prompt language. |
| `exp2_followup_votes.csv` | 352 | provider, variant, tweet_id, votes, majority | Labels of the follow-up texts: 3 runs (votes, run order) and their majority. |
| `exp3_assignment.csv` | 1,557 | tweet_id, system, pilot | Experiment 3: the translation judged for each post; pilot = 1 for the 24 pilot posts. |
| `exp3_votes.csv` | 37,368 | tweet_id, system, text_language, provider, instruction, repeat, label, origin | Experiment 3: every vote per (post, text language, instruction language, provider), runs 1-3. origin: historical (Experiment 1 run), pilot (prompt pilot) or the new batch. |
| `exp4_qi_scores.csv` | 1,557 | tweet_id, tohoku_ja_label, tohoku_ja_p_yes, tohoku_ja_truncated, rinna_ja_label, rinna_ja_p_yes, rinna_ja_truncated, line_ja_label, line_ja_p_yes, line_ja_truncated, ensemble_ja_label, ensemble_ja_yes_votes, ensemble_ja_unanimous | Experiment 4: Qi et al.'s three classifiers on the Japanese text (P(YES), label, input truncated at 256 tokens) and their 2-of-3 ensemble. |
| `exp4_encoder_predictions.csv` | 4,976 | tweet_id, version, model, p_yes, label | Experiment 4: fine-tuned DistilBERT, XLM-R, XLM-T and E5 + logistic regression on the 311 held-out posts (fold 1), Japanese and each translation. |
| `exp5_pairs.csv` | 4,671 | pair_id, tweet_id, group_id, translator, fold, gpt_flip, gemini_flip | Experiment 5: one row per (post, translator). flip = 1 if the Japanese and English majority labels differ. group_id: posts sharing identical text; fold: CV fold. |
| `exp5_oof_scores.csv` | 37,368 | pair_id, provider, model, target, score, predicted_flip | Out-of-fold flip scores of the four models of 50_flip_prediction.py. |
| `exp5_qi_oof_scores.csv` | 28,026 | pair_id, provider, variant, score | Out-of-fold flip scores of the models of 51_flip_prediction_qi.py. |
