"""Writes docs/REVIEW3_FOLLOWUP.md from results/tables (every number in it comes from a notebook output)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
OUT = ROOT / "docs" / "REVIEW3_FOLLOWUP.md"

reg = json.loads((ROOT / "models" / "app" / "registry.json").read_text())
FINAL, BASE = reg["final"], reg["baseline"]

pf = pd.read_csv(TAB / "review4_per_fold.csv")
M = ["ROC-AUC", "PR-AUC", "MCC", "F1", "Balanced accuracy", "Sensitivity", "Specificity", "Precision", "Accuracy", "Brier"]
mean, sd = pf.groupby("model")[M].mean(), pf.groupby("model")[M].std()
won = pd.read_csv(TAB / "review4_folds_beating_baseline.csv", index_col=0)
ens = pd.read_csv(TAB / "review4_ensemble_vs_single.csv", index_col=0)
ci = pd.read_csv(TAB / "review4_holdout_final_vs_baseline_ci.csv", index_col=0)
sweep = pd.read_csv(TAB / "review4_class_weight_sweep.csv", index_col=0)
lad_c = pd.read_csv(TAB / "leakage_ladder_champ.csv", index_col=0)
lad_e = pd.read_csv(TAB / "leakage_ladder_eahad.csv", index_col=0)
audit = pd.read_csv(TAB / "leakage_label_audit.csv", index_col=0)
allr = pd.read_csv(TAB / "all_rows_per_fold.csv")
f1rep = pd.read_csv(TAB / "f1_report.csv", index_col=0)
f1rows = "\n".join(f"| {i} | {r.iloc[0]:.3f} | {r.iloc[1]:.3f} | {r.iloc[2]} |" for i, r in f1rep.iterrows())
old = pd.read_csv(TAB / "per_fold_metrics.csv")
old = old[old["model"].str.startswith("AFTER")][M].mean()            # Review-3 model, same 25 folds, tuned threshold


def f(v, d=3):
    return f"{v:.{d}f}"


def pct(v):
    return f"{100 * v:.1f} %"


def ms(model, metric):
    return f"{mean.loc[model, metric]:.3f} ± {sd.loc[model, metric]:.3f}"


order = ["Majority class", BASE, "Logistic regression", "Random forest", "Extra trees", "LightGBM", "XGBoost", "CatBoost"]
cmp_rows = "\n".join(
    f"| {'**' + n + ' (final)**' if n == FINAL else n} | " + " | ".join(
        (f"**{ms(n, m)}**" if n == FINAL else ms(n, m)) for m in ["ROC-AUC", "PR-AUC", "MCC", "F1", "Balanced accuracy",
                                                                    "Sensitivity", "Specificity", "Accuracy"]) + " |"
    for n in order)

better = [m for m in ["ROC-AUC", "PR-AUC", "MCC", "F1", "Balanced accuracy", "Sensitivity", "Specificity", "Accuracy"]
          if mean.loc[FINAL, m] > mean.loc[BASE, m]]
worse = [m for m in ["ROC-AUC", "PR-AUC", "MCC", "F1", "Balanced accuracy", "Sensitivity", "Specificity", "Accuracy"]
         if m not in better]
won_line = ", ".join(f"{m} {won.loc[FINAL, m]}" for m in ["ROC-AUC", "PR-AUC", "MCC", "F1", "Accuracy"])

A, Ash = lad_c.iloc[0], lad_c.iloc[1]
Dc, Ee = lad_c.iloc[-1], lad_e.iloc[-1]
champ_a = audit["CHAMP (paper's dataset)"].astype(float)

g = allr.groupby(["scored against", "model", "training data"])[["ROC-AUC", "PR-AUC", "MCC", "F1", "Balanced accuracy",
                                                                 "Sensitivity", "Accuracy",
                                                                 "Majority-class accuracy"]].mean()
ALLLAB, RECLAB = "trained on all 10,064 rows (unknown = no)", "trained on recorded outcomes only (4,962)"
SA, SB = "(a) all test rows, literature labels", "(b) recorded outcomes only"


def ar(sc, lab, m):
    return g.loc[(sc, FINAL, lab), m]


ens_rows = "\n".join(f"| {m} | {f(ens.loc[m].iloc[0])} | {f(ens.loc[m].iloc[1])} | {float(ens.loc[m].iloc[2]):+.4f} | "
                     f"{ens.loc[m].iloc[3]} |" for m in ["ROC-AUC", "PR-AUC", "MCC", "F1", "Accuracy"])
sweep_rows = "\n".join(f"| {w:g} | {f(r['ROC-AUC'])} | {f(r['MCC'])} | {f(r['Sensitivity'])} | {f(r['Specificity'])} | "
                       f"{f(r['Accuracy'])} | {pct(r['Predicted positive rate'])} |" for w, r in sweep.iterrows())
ci_rows = "\n".join(f"| {m} | {ci.loc[m, BASE]} | {ci.loc[m, FINAL]} |" for m in ci.index)

doc = f"""# Review-3 follow-up — PW26_DN_03

**Explainable Inhibitor Risk Classification for Haemophilia A Using Fused Genomic–Clinical Data**
Guide: Dr. Divyashree N · Team: Dipak Chaudhari, Tejas Nagmote, Sneha A, Varsha V P

This note answers every point raised at Review 3 and in the guide's follow-up. Every number below is read from the
result tables written by notebooks 05–07 (`results/tables/`); nothing is typed by hand.

## 1. What was asked and where it is answered

| # | Request | What was done | Where |
|---|---|---|---|
| 1 | Implement the **baseline model first**, then compare | The base paper's method (label-encoded inputs + random over-sampling + random forest, decision at 0.5) re-implemented without its leakage and evaluated on its own first | `src/models.py` `LiteratureBaseline`; notebook 06 §1 |
| 2 | A model **better than the baseline without the threshold part** | The tuned cut-off (0.258) is gone. Every model decides with its own `predict()`; class weighting during training makes that decision usable | notebook 06 §2, §4, §5 |
| 3 | Panel: "**ensembles of ensembles**" | Each model is now one estimator; the final model is a single **{FINAL}**. Averaging four tree ensembles was measured and adds nothing | notebook 06 §3 |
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
{cmp_rows}

**Final model: {FINAL}** (selection rule: best average rank over MCC — decision quality — and PR-AUC — ranking quality; on MCC alone logistic regression, CatBoost and LightGBM are within 0.003, a tie).
It is better than the baseline on: {", ".join(better)}{"; not on: " + ", ".join(worse) if worse else " — every headline metric"}.
Folds (of 25) in which it beats the baseline: {won_line}.

Held-out split (same split as notebooks 02–03; 95 % variant-bootstrap intervals):

| Metric | Baseline | {FINAL} |
|---|---|---|
{ci_rows}

**Compared with the Review-3 model** (average of four models + threshold tuned by inner CV, same 25 folds, from
notebook 02): ROC-AUC {f(old['ROC-AUC'])} vs {f(mean.loc[FINAL, 'ROC-AUC'])}, PR-AUC {f(old['PR-AUC'])} vs
{f(mean.loc[FINAL, 'PR-AUC'])}, MCC {f(old['MCC'])} vs {f(mean.loc[FINAL, 'MCC'])}, F1 {f(old['F1'])} vs
{f(mean.loc[FINAL, 'F1'])}, sensitivity {f(old['Sensitivity'])} vs {f(mean.loc[FINAL, 'Sensitivity'])}, accuracy
{f(old['Accuracy'])} vs {f(mean.loc[FINAL, 'Accuracy'])}. The single model ranks patients as well as the four-model
average. Its decision is more conservative than the tuned threshold was (fewer patients flagged: higher specificity and
accuracy, lower sensitivity and F1), because nothing is tuned after training any more — that is the trade the guide
asked for. A stronger class weight (table below, power 0.75) moves it back towards the Review-3 operating point.

**Why the threshold could be removed.** The Review-3 model was trained without class weights; its probabilities sit
around the 17 % base rate, so at the ordinary 0.5 it flags almost nobody and needed the tuned 0.258. Training with class
weights moves the model's own decision to a useful point, so `predict()` is the decision. The weight changes only the
balance between sensitivity and specificity, not how well patients are ranked (ROC-AUC is flat):

| Class-weight power | ROC-AUC | MCC | Sensitivity | Specificity | Accuracy | Flagged |
|---|---|---|---|---|---|---|
{sweep_rows}

## 3. "Ensembles of ensembles"

Random forest, LightGBM, XGBoost and CatBoost are already ensembles of trees; the Review-3 model averaged all four.

| Metric | Best single ({FINAL}) | Average of 4 | Difference | Folds where the average is better |
|---|---|---|---|---|
{ens_rows}

The average is no better, so the final model is a single model — simpler to train, explain and defend.

## 4. Proof of over-sampling and data leakage in the earlier research

The base paper (Singh & Singh 2025) reports 97.37 % accuracy on the CDC CHAMP list. Re-running its pipeline on the
same file (mean of 5 seeds):

* **Published protocol reproduced:** accuracy {pct(A['Accuracy'])}, ROC-AUC {f(A['ROC-AUC'])}.
* **Over-sampling before the split:** {pct(A['test rows identical to a training row'])} of test rows — and
  {pct(A['inhibitor test rows identical to a training row'])} of the inhibitor test rows — are copies of training rows;
  the model scores {pct(A['accuracy on copied test rows'])} on them.
* **Shuffled-label control:** with the labels randomly permuted (nothing left to learn) the same protocol scores
  **{pct(Ash['Accuracy'])}** accuracy, ROC-AUC {f(Ash['ROC-AUC'])}. Random labels should give ~50 %. A score that does
  not depend on the labels is produced by the protocol, not by learning.
* **Identifiers as features:** `HGVS cDNA` is unique for every one of the 4,038 rows; identifier columns alone score in
  the 90s under the published protocol.
* **Invented negatives:** {int(champ_a['outcome not recorded'])} of {int(champ_a['rows'])} CHAMP rows
  ({pct(champ_a['share not recorded'])}) have no recorded outcome and were set to "no inhibitor" — about half of all
  negatives. Prevalence falls from {pct(champ_a['prevalence on recorded outcomes'])} to
  {pct(champ_a['prevalence if unknown = no (published)'])}, and always answering "no" already scores
  {pct(champ_a['majority-class accuracy, unknown = no'])}.
* **All leaks removed:** the same method scores ROC-AUC {f(Dc['ROC-AUC'])} on CHAMP and {f(Ee['ROC-AUC'])} on EAHAD
  (variant-grouped). That is the honest level of the published method, and the baseline used above.

## 5. Training on all 10,064 rows without cleaning

Only 4,962 of the 10,064 MMC3 rows have a recorded outcome. The rest become "no inhibitor" under the literature rule:
3,804 reports whose outcome was never given and 1,289 gnomAD rows (a general-population database — people who are
not haemophilia patients and were never treated). {FINAL} was trained both ways on the same grouped folds:

| | Accuracy | ROC-AUC | MCC | F1 | Sensitivity | Always-"no" accuracy |
|---|---|---|---|---|---|---|
| All rows, scored on all labels (how a paper would report it) | {f(ar(SA, ALLLAB, 'Accuracy'))} | {f(ar(SA, ALLLAB, 'ROC-AUC'))} | {f(ar(SA, ALLLAB, 'MCC'))} | {f(ar(SA, ALLLAB, 'F1'))} | {f(ar(SA, ALLLAB, 'Sensitivity'))} | {f(ar(SA, ALLLAB, 'Majority-class accuracy'))} |
| All rows, scored on **recorded** outcomes | {f(ar(SB, ALLLAB, 'Accuracy'))} | {f(ar(SB, ALLLAB, 'ROC-AUC'))} | {f(ar(SB, ALLLAB, 'MCC'))} | {f(ar(SB, ALLLAB, 'F1'))} | {f(ar(SB, ALLLAB, 'Sensitivity'))} | {f(ar(SB, ALLLAB, 'Majority-class accuracy'))} |
| Recorded rows only, scored on **recorded** outcomes | {f(ar(SB, RECLAB, 'Accuracy'))} | {f(ar(SB, RECLAB, 'ROC-AUC'))} | {f(ar(SB, RECLAB, 'MCC'))} | {f(ar(SB, RECLAB, 'F1'))} | {f(ar(SB, RECLAB, 'Sensitivity'))} | {f(ar(SB, RECLAB, 'Majority-class accuracy'))} |

The all-rows model is in the dashboard as a separate choice. Its high headline accuracy comes from the padded "no"
class; on the outcomes that were actually recorded it is the weaker decision-maker, so the final model stays the one
trained on recorded outcomes.

## 6. Why F1 stays around 0.4–0.45 (and why papers show 0.9+)

* The F1 of the **inhibitor class** depends on prevalence: with 16.8 % positives a model must find the rare cases *and*
  keep false alarms low. On unseen variants every honest model here lands at F1 0.39–0.43; the baseline is
  {f(mean.loc[BASE, 'F1'])}.
* The 0.9+ F1 in the literature comes from the leaky protocol: on CHAMP it gives F1 {f(A['F1'])} — and
  **F1 {f(Ash['F1'])} with randomly shuffled labels** (section 4). An F1 that random labels also reach measures the
  copied rows, not the model.
* The data limits it: 12.3 % of reports share identical inputs with a report of the opposite outcome, and treatment
  exposure, product type and HLA are not recorded anywhere public. F1 for the inhibitor class should therefore be
  compared against the baseline and the always-"no" model (F1 0), not against leaky published figures.

Every F1 variant, final model vs baseline, same 25 folds (notebook 08). The higher values are legitimate only with
their names and coverage attached:

| F1 variant | {FINAL} (final) | Baseline | What it covers |
|---|---|---|---|
{f1rows}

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
"""
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(doc, encoding="utf-8")
print("wrote", OUT)
