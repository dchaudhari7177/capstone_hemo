# Review-3 follow-up — PW26_DN_03

**Explainable Inhibitor Risk Classification for Haemophilia A Using Fused Genomic–Clinical Data**
Guide: Dr. Divyashree N · Team: Dipak Chaudhari, Tejas Nagmote, Sneha A, Varsha V P

This note answers every point raised at Review 3 and in the guide's follow-up. Every number below is read from the
result tables written by notebooks 05–07 (`results/tables/`); nothing is typed by hand.

## 1. What was asked and where it is answered

| # | Request | What was done | Where |
|---|---|---|---|
| 1 | Implement the **baseline model first**, then compare | The base paper's method (label-encoded inputs + random over-sampling + random forest, decision at 0.5) re-implemented without its leakage and evaluated on its own first | `src/models.py` `LiteratureBaseline`; notebook 06 §1 |
| 2 | A model **better than the baseline without the threshold part** | The tuned cut-off (0.258) is gone. Every model decides with its own `predict()`; class weighting during training makes that decision usable | notebook 06 §2, §4, §5 |
| 3 | Panel: "**ensembles of ensembles**" | Each model is now one estimator; the final model is a single **CatBoost**. Averaging four tree ensembles was measured and adds nothing | notebook 06 §3 |
| 4 | **Proof of over-sampling / data leakage** in the earlier research | Published pipeline re-run on the same CDC CHAMP file, one leak removed at a time, plus a shuffled-label control | notebook 05, `src/literature.py` |
| 5 | Train on the **whole ~10,000 rows without cleaning** | All 10,064 rows trained on with the literature labelling, scored against all labels and against recorded outcomes | notebook 07, `src/full_data.py` |
| 6 | F1 is low (0.45–0.60) — can it reach 0.85–0.90? | Every F1 variant computed and named; ceiling measured; selective prediction (refer uncertain patients) with coverage stated | notebook 08 |
| 7 | Dashboard: **choose the model** | Sidebar model selector: final model, baseline, every single model, the all-rows model and the Review-3 model; prediction, SHAP, LIME and a per-patient comparison of all models switch with it | `app/app.py`, `src/registry.py` |

## 2. Baseline vs models — no tuned threshold

Data: 4,962 patient reports with a recorded outcome (836 with inhibitor, 16.8 %). Protocol: 5 × 5 repeated
cross-validation grouped by variant (every test report carries a variant the model never saw); mean ± sd over 25 folds.
Decision = each model's own `predict()`. Class weighting: each inhibitor report counts √(negatives/positives) ≈ 2.2×,
one fixed setting for all models, decided in advance.

| Model | ROC-AUC | PR-AUC | MCC | F1 | Balanced acc. | Sensitivity | Specificity | Accuracy |
|---|---|---|---|---|---|---|---|---|
| Majority class | 0.500 ± 0.000 | 0.168 ± 0.018 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.832 ± 0.018 |
| Literature baseline (RF + ROS) | 0.722 ± 0.043 | 0.395 ± 0.065 | 0.255 ± 0.070 | 0.370 ± 0.066 | 0.621 ± 0.035 | 0.350 ± 0.071 | 0.893 ± 0.021 | 0.801 ± 0.019 |
| Logistic regression | 0.745 ± 0.042 | 0.435 ± 0.056 | 0.329 ± 0.050 | 0.433 ± 0.054 | 0.658 ± 0.031 | 0.414 ± 0.077 | 0.901 ± 0.024 | 0.820 ± 0.017 |
| Random forest | 0.761 ± 0.042 | 0.447 ± 0.054 | 0.298 ± 0.055 | 0.387 ± 0.062 | 0.629 ± 0.031 | 0.331 ± 0.073 | 0.926 ± 0.017 | 0.826 ± 0.012 |
| Extra trees | 0.746 ± 0.037 | 0.428 ± 0.051 | 0.287 ± 0.046 | 0.392 ± 0.052 | 0.634 ± 0.027 | 0.364 ± 0.070 | 0.904 ± 0.020 | 0.813 ± 0.012 |
| LightGBM | 0.767 ± 0.046 | 0.456 ± 0.056 | 0.326 ± 0.051 | 0.431 ± 0.054 | 0.658 ± 0.031 | 0.417 ± 0.076 | 0.898 ± 0.023 | 0.817 ± 0.016 |
| XGBoost | 0.768 ± 0.044 | 0.458 ± 0.055 | 0.322 ± 0.053 | 0.426 ± 0.057 | 0.654 ± 0.032 | 0.406 ± 0.078 | 0.902 ± 0.023 | 0.819 ± 0.016 |
| **CatBoost (final)** | **0.767 ± 0.041** | **0.456 ± 0.057** | **0.328 ± 0.053** | **0.425 ± 0.057** | **0.651 ± 0.031** | **0.388 ± 0.073** | **0.914 ± 0.020** | **0.826 ± 0.016** |

**Final model: CatBoost** (selection rule: best average rank over MCC — decision quality — and PR-AUC — ranking quality; on MCC alone logistic regression, CatBoost and LightGBM are within 0.003, a tie).
It is better than the baseline on: ROC-AUC, PR-AUC, MCC, F1, Balanced accuracy, Sensitivity, Specificity, Accuracy — every headline metric.
Folds (of 25) in which it beats the baseline: ROC-AUC 25/25, PR-AUC 25/25, MCC 25/25, F1 25/25, Accuracy 23/25.

Held-out split (same split as notebooks 02–03; 95 % variant-bootstrap intervals):

| Metric | Baseline | CatBoost |
|---|---|---|
| ROC-AUC | 0.747 [0.697–0.798] | 0.782 [0.729–0.831] |
| PR-AUC | 0.413 [0.326–0.524] | 0.469 [0.373–0.579] |
| MCC | 0.281 [0.200–0.388] | 0.313 [0.216–0.430] |
| F1 | 0.400 [0.328–0.491] | 0.424 [0.340–0.521] |
| Balanced accuracy | 0.644 [0.604–0.695] | 0.657 [0.610–0.708] |
| Sensitivity | 0.414 [0.320–0.518] | 0.427 [0.333–0.524] |
| Specificity | 0.875 [0.810–0.928] | 0.888 [0.831–0.936] |
| Accuracy | 0.801 [0.746–0.850] | 0.814 [0.762–0.859] |

**Compared with the Review-3 model** (average of four models + threshold tuned by inner CV, same 25 folds, from
notebook 02): ROC-AUC 0.768 vs 0.767, PR-AUC 0.457 vs
0.456, MCC 0.337 vs 0.328, F1 0.452 vs
0.425, sensitivity 0.538 vs 0.388, accuracy
0.787 vs 0.826. The single model ranks patients as well as the four-model
average. Its decision is more conservative than the tuned threshold was (fewer patients flagged: higher specificity and
accuracy, lower sensitivity and F1), because nothing is tuned after training any more — that is the trade the guide
asked for. A stronger class weight (table below, power 0.75) moves it back towards the Review-3 operating point.

**Why the threshold could be removed.** The Review-3 model was trained without class weights; its probabilities sit
around the 17 % base rate, so at the ordinary 0.5 it flags almost nobody and needed the tuned 0.258. Training with class
weights moves the model's own decision to a useful point, so `predict()` is the decision. The weight changes only the
balance between sensitivity and specificity, not how well patients are ranked (ROC-AUC is flat):

| Class-weight power | ROC-AUC | MCC | Sensitivity | Specificity | Accuracy | Flagged |
|---|---|---|---|---|---|---|
| 0 | 0.763 | 0.265 | 0.190 | 0.971 | 0.839 | 5.6 % |
| 0.25 | 0.765 | 0.295 | 0.262 | 0.954 | 0.836 | 8.3 % |
| 0.5 | 0.767 | 0.340 | 0.387 | 0.921 | 0.830 | 13.1 % |
| 0.75 | 0.764 | 0.344 | 0.477 | 0.878 | 0.810 | 18.2 % |
| 1 | 0.767 | 0.331 | 0.571 | 0.812 | 0.771 | 25.3 % |

## 3. "Ensembles of ensembles"

Random forest, LightGBM, XGBoost and CatBoost are already ensembles of trees; the Review-3 model averaged all four.

| Metric | Best single (CatBoost) | Average of 4 | Difference | Folds where the average is better |
|---|---|---|---|---|
| ROC-AUC | 0.767 | 0.770 | +0.0033 | 16/25 |
| PR-AUC | 0.456 | 0.461 | +0.0049 | 16/25 |
| MCC | 0.328 | 0.320 | -0.0082 | 10/25 |
| F1 | 0.425 | 0.418 | -0.0070 | 11/25 |
| Accuracy | 0.826 | 0.823 | -0.0026 | 7/25 |

The average is no better, so the final model is a single model — simpler to train, explain and defend.

## 4. Proof of over-sampling and data leakage in the earlier research

The base paper (Singh & Singh 2025) reports 97.37 % accuracy on the CDC CHAMP list. Re-running its pipeline on the
same file (mean of 5 seeds):

* **Published protocol reproduced:** accuracy 94.9 %, ROC-AUC 0.992.
* **Over-sampling before the split:** 49.9 % of test rows — and
  99.8 % of the inhibitor test rows — are copies of training rows;
  the model scores 100.0 % on them.
* **Shuffled-label control:** with the labels randomly permuted (nothing left to learn) the same protocol scores
  **95.2 %** accuracy, ROC-AUC 0.994. Random labels should give ~50 %. A score that does
  not depend on the labels is produced by the protocol, not by learning.
* **Identifiers as features:** `HGVS cDNA` is unique for every one of the 4,038 rows; identifier columns alone score in
  the 90s under the published protocol.
* **Invented negatives:** 1742 of 4038 CHAMP rows
  (43.1 %) have no recorded outcome and were set to "no inhibitor" — about half of all
  negatives. Prevalence falls from 20.1 % to
  11.4 %, and always answering "no" already scores
  88.6 %.
* **All leaks removed:** the same method scores ROC-AUC 0.679 on CHAMP and 0.701 on EAHAD
  (variant-grouped). That is the honest level of the published method, and the baseline used above.

## 5. Training on all 10,064 rows without cleaning

Only 4,962 of the 10,064 MMC3 rows have a recorded outcome. The rest become "no inhibitor" under the literature rule:
3,804 reports whose outcome was never given and 1,289 gnomAD rows (a general-population database — people who are
not haemophilia patients and were never treated). CatBoost was trained both ways on the same grouped folds:

| | Accuracy | ROC-AUC | MCC | F1 | Sensitivity | Always-"no" accuracy |
|---|---|---|---|---|---|---|
| All rows, scored on all labels (how a paper would report it) | 0.897 | 0.789 | 0.255 | 0.306 | 0.276 | 0.917 |
| All rows, scored on **recorded** outcomes | 0.832 | 0.748 | 0.283 | 0.352 | 0.276 | 0.832 |
| Recorded rows only, scored on **recorded** outcomes | 0.821 | 0.769 | 0.314 | 0.415 | 0.381 | 0.832 |

The all-rows model is in the dashboard as a separate choice. Its high headline accuracy comes from the padded "no"
class; on the outcomes that were actually recorded it is the weaker decision-maker, so the final model stays the one
trained on recorded outcomes.

## 6. Why F1 stays around 0.4–0.45 (and why papers show 0.9+)

* The F1 of the **inhibitor class** depends on prevalence: with 16.8 % positives a model must find the rare cases *and*
  keep false alarms low. On unseen variants every honest model here lands at F1 0.39–0.43; the baseline is
  0.370.
* The 0.9+ F1 in the literature comes from the leaky protocol: on CHAMP it gives F1 0.951 — and
  **F1 0.954 with randomly shuffled labels** (section 4). An F1 that random labels also reach measures the
  copied rows, not the model.
* The data limits it: 12.3 % of reports share identical inputs with a report of the opposite outcome, and treatment
  exposure, product type and HLA are not recorded anywhere public. F1 for the inhibitor class should therefore be
  compared against the baseline and the always-"no" model (F1 0), not against leaky published figures.

Every F1 variant, final model vs baseline, same 25 folds (notebook 08). The higher values are legitimate only with
their names and coverage attached:

| F1 variant | CatBoost (final) | Baseline | What it covers |
|---|---|---|---|
| F1, inhibitor class (headline) | 0.425 | 0.370 | all patients, real prevalence |
| Macro F1 | 0.661 | 0.626 | both classes count equally |
| Weighted F1 | 0.818 | 0.796 | dominated by 'no inhibitor'; always-'no' scores 0.76 |
| F1 at 50 % prevalence (expected) | 0.528 | 0.481 | balanced population, same model |
| Selective F1, inhibitor class, 20 % coverage | 0.668 | 0.592 | only the 20 % most confident patients decided |
| Selective macro F1, 20 % coverage | 0.731 | 0.677 | only the 20 % most confident patients decided |

The final model beats the baseline on every variant. Even its 2 % most confident inhibitor predictions are only about
77 % correct, so an inhibitor-class F1 of 0.85 across all patients is not reachable with this data.

## 7. Dashboard

`streamlit run app/app.py` — the sidebar **Choose the model** list holds the final model (★), the literature
baseline, each single model, the all-10,064-rows model and the Review-3 model. For the chosen model the app shows the
risk score, the model's own decision, a SHAP waterfall, a LIME cross-check, a global SHAP importance chart, and a table
comparing every model's decision on the same patient. New tabs: *Baseline vs models*, *Leakage in earlier research*,
*All 10,064 rows*.

## 8. Reproduce

```
python scripts/build_05_leakage.py      # notebook 05  (~3 min)
python scripts/build_06_baseline.py     # notebook 06  (~10 min) - also saves models/app/
python scripts/build_07_all_rows.py     # notebook 07  (~8 min)
python scripts/build_08_f1.py           # notebook 08  (~3 min)
python scripts/build_followup_doc.py    # this document
python -m pytest -q
streamlit run app/app.py
```

## 9. Limits that remain

* Inhibitor risk is driven strongly by treatment exposure, product type and HLA, which no public registry provides;
  identical inputs with opposite outcomes make part of the error irreducible. The honest ceiling on this data is
  around ROC-AUC 0.77 for unseen variants.
* Class weighting makes the score a risk score, not a calibrated population probability.
* Research decision-support only; not validated for clinical use.
