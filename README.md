# Explainable Inhibitor Risk Classification for Haemophilia A Using Fused Genomic–Clinical Data

Capstone project PW26_DN_03 · PES University, Department of CSE
Guide: Dr. Divyashree N · Team: Dipak Chaudhari, Tejas Nagmote, Sneha A, Varsha V P

## Problem

People with haemophilia A lack clotting factor VIII (FVIII) because of a variant in the *F8* gene and are treated with
replacement FVIII. In 15–30 % of severe patients the immune system produces **inhibitors** — antibodies that neutralise
the replacement FVIII. This project predicts, from a patient's **F8 variant** and **baseline clinical data**, whether an
inhibitor is reported, and **explains every prediction with SHAP and LIME**.

## Review-3 follow-up (December 2026)

| Request (panel / guide) | Answer | Where |
|---|---|---|
| Baseline model first, then compare | The base paper's method (label-encoded inputs + over-sampling + random forest) re-implemented **without its leakage** and evaluated first | `src/models.py`, notebook 06 |
| Better than the baseline **without the threshold** | No tuned threshold anywhere: every model decides with its own `predict()`; class weights in training replace the cut-off | notebook 06 |
| "Ensembles of ensembles" | Single models only; the final model is **one CatBoost**. Averaging four tree ensembles was measured and adds nothing | notebook 06 §3 |
| Proof of over-sampling / leakage in earlier research | Published pipeline re-run on the same CDC CHAMP file: 94.9 % reproduced, **95.2 % with randomly shuffled labels** | notebook 05, `src/literature.py` |
| Train on all ~10,000 rows without cleaning | All 10,064 rows trained on; scored against all labels and against recorded outcomes | notebook 07, `src/full_data.py` |
| F1 too low — can it reach 0.85–0.90? | Every F1 variant computed honestly: inhibitor-class 0.425 (baseline 0.370), macro 0.661, weighted 0.818, 0.668 on the 20 % most confident patients; 0.85+ for all patients is not reachable with this data | notebook 08 |
| Choose the model in the dashboard | Sidebar model selector (final, baseline, every single model, all-rows model, Review-3 model) | `app/app.py` |

Full write-up with every number: [`docs/REVIEW3_FOLLOWUP.md`](docs/REVIEW3_FOLLOWUP.md).

## Data

EAHAD / HADB F8 variant database supplement (Print et al., *Blood Vessels, Thrombosis & Hemostasis* 2025):
`mmc2` = one row per variant (6,211), `mmc3` = one row per published patient report (10,064). After cleaning — unknown
outcomes removed, **never counted as "no inhibitor"** — **4,962 labelled reports, 836 with inhibitor (16.8 %),
2,639 variants in 2,474 variant groups**.

| File | Contents |
|---|---|
| `data/raw/BVTH_VTH-2024-000215-mmc2.csv`, `...-mmc3.csv` | The original published tables |
| `data/processed/final_modelling_dataset.csv` / `.xlsx` | The exact table the model is trained on: 4,962 rows × 73 columns (identifiers, original fields, the 51 model inputs, target `inhibitor`); the `.xlsx` has a column-dictionary sheet |
| `data/processed/final_modelling_dataset_dictionary.csv` | Role, family and meaning of every column |
| `data/processed/final_modelling_dataset_encoded.csv` / `.xlsx` | The same rows as the model sees them: 38 numeric inputs + 147 one-hot columns from the 13 categorical inputs |

Missing inputs are kept as missing: LightGBM, XGBoost and CatBoost read them directly; the random forest fills them with
the training median and adds a "was missing" flag. Categorical inputs are one-hot encoded inside the model pipeline,
fitted on the training data of each fold only.

## Results (every test patient carries a variant the model never saw)

5 × 5 cross-validation grouped by variant, 4,962 reports; every model decides with its **own `predict()`** — no tuned
threshold. Mean ± sd over 25 test folds (`results/tables/review4_model_comparison.csv`).

| Model | ROC-AUC | PR-AUC (no-skill 0.168) | MCC | F1 | Balanced acc. | Sensitivity | Specificity | Accuracy |
|---|---|---|---|---|---|---|---|---|
| Majority class ("always no") | 0.500 | 0.168 | 0.000 | 0.000 | 0.500 | 0.000 | 1.000 | 0.832 |
| **Baseline — published method, leak-free** | 0.722 ± 0.043 | 0.395 | 0.255 | 0.370 | 0.621 | 0.350 | 0.893 | 0.801 |
| Logistic regression | 0.745 ± 0.042 | 0.435 | 0.329 | 0.433 | 0.658 | 0.414 | 0.901 | 0.820 |
| Random forest | 0.761 ± 0.042 | 0.447 | 0.298 | 0.387 | 0.629 | 0.331 | 0.926 | 0.826 |
| Extra trees | 0.746 ± 0.037 | 0.428 | 0.287 | 0.392 | 0.634 | 0.364 | 0.904 | 0.813 |
| LightGBM | 0.767 ± 0.046 | 0.456 | 0.326 | 0.431 | 0.658 | 0.417 | 0.898 | 0.817 |
| XGBoost | 0.768 ± 0.044 | 0.458 | 0.322 | 0.426 | 0.654 | 0.406 | 0.902 | 0.819 |
| **CatBoost — final model** | **0.767 ± 0.041** | **0.456** | **0.328** | **0.425** | **0.651** | **0.388** | **0.914** | **0.826** |

* **Final vs baseline:** CatBoost is better on every metric and wins 25/25 folds on ROC-AUC, PR-AUC, MCC, F1 and
  balanced accuracy. Held-out split (979 reports, 505 unseen variants): ROC-AUC 0.782 vs 0.747, PR-AUC 0.469 vs 0.413,
  MCC 0.313 vs 0.281, accuracy 0.814 vs 0.801.
* **Ensemble of ensembles:** averaging RF + LightGBM + XGBoost + CatBoost gives ROC-AUC 0.770 but lower MCC and F1 than
  CatBoost alone — no gain, so the final model is a single model.
* **Leakage in the published result:** on CHAMP the published protocol scores 94.9 % (paper 97.37 %); with randomly
  shuffled labels it scores 95.2 %; 99.8 % of inhibitor test rows are copies of training rows. With the leaks removed
  the same method scores ROC-AUC ≈ 0.68 (CHAMP) / 0.70 (EAHAD).
* **All 10,064 rows:** 5,102 of them have no recorded outcome (3,804 unreported, 1,289 gnomAD population controls) and
  become "no inhibitor"; see notebook 07 for how that changes the scores.
* **Ablation (notebook 04):** genomic only 0.746, clinical only 0.695, fused **0.765**; position / protein-structure
  features matter most.
* **Explainability:** every model is explained with SHAP (TreeSHAP in probability space; linear SHAP for logistic
  regression) and LIME. Notebook 03's detailed analysis of the Review-3 ensemble: genomic families 68 %, clinical 25 %,
  interactions 7 % of the attribution; 5/5 published risk factors reproduced; LIME shares 2.75 of SHAP's top-5 inputs.

## Repository layout

```
notebooks/
  01_dataset_cleaning_and_feature_selection.ipynb      data audit and cleaning rules
  02_model_improvement_and_literature_comparison.ipynb metric panel, bias–variance diagnosis, biology features
  03_final_model_explainability_SHAP_LIME.ipynb         Review-3 model: held-out evaluation, SHAP, LIME, faithfulness
  04_ablation_study.ipynb                              data blocks, leave-one-family-out, models
  05_literature_leakage_proof.ipynb                    proof of over-sampling / identifier / label leakage   (~3 min)
  06_baseline_and_model_comparison.ipynb               baseline first, single models, no threshold, final model (~6 min)
  07_all_10064_rows_without_cleaning.ipynb             training on every MMC3 row                            (~8 min)
  08_honest_f1_analysis.ipynb                          every F1 variant, prevalence effect, selective prediction (~3 min)
  09_final_model_explainability.ipynb                  SHAP and LIME for the final CatBoost model             (~4 min)
  10_base_paper_pipeline_on_our_data.ipynb             the paper's six classifiers + ROS + grid search on EAHAD (~15 min)
src/
  pipeline.py    cleaning, biology reference tables, features (51 inputs), Review-3 InhibitorEnsemble
  models.py      single class-weighted models, LiteratureBaseline, 5x5 grouped evaluation
  literature.py  CHAMP loader and the published protocol, one leak at a time
  full_data.py   all 10,064 MMC3 rows with the literature labelling and a label_status column
  explain.py     ModelShap (any single model), EnsembleShap (Review-3 model), LimeView
  registry.py    the models the dashboard can choose from (models/app/)
  predict.py     load_final_model() / predict_patient() for the Review-3 model
  diagrams.py    architecture, data-flow, evaluation, class, sequence and use-case diagrams
scripts/        build_05/06/07/08/09/10_*.py rebuild and run the notebooks; build_followup_doc.py writes docs/REVIEW3_FOLLOWUP.md
app/app.py      Streamlit dashboard with a model selector
tests/          pytest suite (parsing, leakage rules, models, SHAP, LIME, saved models)
data/           raw (EAHAD mmc2/mmc3, CDC CHAMP 2022) and processed datasets
models/         app/ = every dashboard model + registry.json; final_inhibitor_ensemble.joblib = Review-3 model
results/        figures (PNG) and result tables (CSV/JSON) written by the notebooks
docs/           REVIEW3_FOLLOWUP.md
archive/        earlier modelling notebook
```

## How to run

Requires Python 3.12.

```powershell
pip install -r requirements.txt
```

```powershell
python -m pytest -q
```

```powershell
streamlit run app/app.py
```

The app opens at `http://localhost:8501`; choose the model in the sidebar. Rebuild and re-run the Review-3 follow-up
notebooks (06 must run before 07; it re-creates `models/app/`):

```powershell
cd scripts; python build_05_leakage.py; python build_06_baseline.py; python build_07_all_rows.py; python build_08_f1.py; python build_09_final_model_explain.py; python build_10_paper_pipeline.py; python build_followup_doc.py
```

Notebooks 01–04 run top to bottom from the `notebooks/` folder; notebook 03 re-creates the Review-3 model and
`data/processed/`. From Python (Review-3 model):

```python
from src.predict import load_final_model, predict_patient
predict_patient(load_final_model(), raw_report_row)   # MMC3 + MMC2 columns of one report
```

## Limitations

* No treatment exposure, product type, treatment intensity or HLA data — the strongest known inhibitor drivers.
  12.3 % of reports share identical inputs with a report of the opposite outcome, so part of the error is irreducible.
* Class-weighted models output a risk score, not a calibrated population probability.
* SHAP and LIME explain the model, not causation.
* Research decision-support only; not validated for clinical use.
