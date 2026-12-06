"""Builds and runs notebooks/06_baseline_and_model_comparison.ipynb (~10 min)."""
from nbtools import SETUP, build

cells = [
("md", r'''
# 06 · Baseline model first, then a threshold-free comparison of single models

**Project:** Explainable Inhibitor Risk Classification for Haemophilia A Using Fused Genomic–Clinical Data · **PW26_DN_03**

What the guide and the Review-3 panel asked, and where each is answered:

| Request | Answer in this notebook |
|---|---|
| Implement the **baseline model first**, then compare | §1 builds the baseline (the published method, leak-free) and scores it alone; §2 compares every model with it |
| Build a model **better than the baseline without the threshold part** | Every model decides with its **own `predict()`** (probability ≥ 0.5). No threshold is searched or stored. §2, §6 |
| "You are doing **ensembles of ensembles**" | Each model is now **one** estimator; the final model is a single model. §3 measures what averaging four ensembles added |
| Why did the Review-3 model need a threshold? | §4 |

**Evaluation protocol (unchanged from notebooks 02–04):** 4,962 patient reports with a recorded outcome (836 with
inhibitor, 16.8 %), 5 × 5 repeated `StratifiedGroupKFold` grouped by variant — every test report carries a variant the
model never saw. Metrics are computed per test fold and averaged (mean ± sd over 25 folds).

**How the threshold was removed.** With 16.8 % positives an unweighted model almost never reaches probability 0.5, which
is why the Review-3 model needed a tuned cut-off (0.258). Now each model is trained with **class weights** — every
inhibitor report counts √(negatives / positives) ≈ 2.2 times — so its ordinary 0.5 decision is usable. This is one
fixed training setting for all models (decided in advance, not tuned on test folds); §5 shows the effect of
weaker or stronger weighting.
'''),
("code", SETUP + r'''
import joblib, json
from scipy.stats import wilcoxon
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from src.pipeline import load_reports, build_features, InhibitorEnsemble
from src.models import (ALL_MODEL_NAMES, HEADLINE, LiteratureBaseline, InhibitorModel, SINGLE_MODELS, default_metrics,
                        evaluate_cv, folds_won, make_model, summarise, class_weights)
df, flow = load_reports()
num, cat = build_features(df)
X = pd.concat([num, cat], axis=1)
y, groups = df["y"].astype(int).to_numpy(), df["variant_key"].to_numpy()
BASE = LiteratureBaseline.name
print(f"{len(y):,} reports · {y.sum()} with inhibitor ({y.mean():.1%}) · {len(set(groups)):,} variant groups · "
      f"{num.shape[1]} numeric + {cat.shape[1]} categorical inputs")
def fmt(mean, sd):
    return mean.round(3).astype(str) + " ± " + sd.round(3).astype(str)
'''),
("md", r'''
## 1 · The baseline model

The baseline is the method of the base paper (Singh & Singh 2025), **implemented correctly** — notebook 05 showed that
the same method run the published way scores 95 % only because of leakage:

* inputs: the 24 original fields (13 numeric + 11 categorical), gaps filled with −999, categories label-encoded;
* **random over-sampling of the training rows only** (never before the split);
* random forest (300 trees, library defaults), decision at probability 0.5 (`predict()`).
'''),
("code", r'''
t = time.time()
pf_base, _ = evaluate_cv([BASE, "Majority class"], num, cat, y, groups, log=None)
m, s = summarise(pf_base)
print(f"done in {(time.time() - t) / 60:.1f} min")
display(fmt(m, s).T)
'''),
("md", r'''
The baseline ranks patients better than chance (ROC-AUC ≈ 0.72) but its F1 and MCC are low, and its accuracy is
**below** the 83 % a model gets by always answering "no inhibitor". This is the bar to beat.

## 2 · Every model against the baseline — decision = the model's own `predict()`
'''),
("code", r'''
t = time.time()
names = [BASE, *SINGLE_MODELS]
per_fold, oof = evaluate_cv(names, num, cat, y, groups, log=None)
per_fold = pd.concat([pf_base[pf_base["model"] == "Majority class"], per_fold], ignore_index=True)
per_fold.to_csv(f"{TAB}/review4_per_fold.csv", index=False)
print(f"5x5 CV of {len(names)} models in {(time.time() - t) / 60:.1f} min")
mean, sd = summarise(per_fold)
table = fmt(mean, sd)
table.to_csv(f"{TAB}/review4_model_comparison.csv")
display(table)
'''),
("code", r'''
SINGLE = list(SINGLE_MODELS)
METRICS = ["ROC-AUC", "PR-AUC", "MCC", "F1", "Balanced accuracy", "Sensitivity", "Accuracy", "Brier"]
won = pd.DataFrame({n: {m_: "{}/{}".format(*folds_won(per_fold, n, BASE, m_)[:2]) for m_ in METRICS} for n in SINGLE}).T
delta = pd.DataFrame({n: {m_: folds_won(per_fold, n, BASE, m_)[2] for m_ in METRICS} for n in SINGLE}).T
print("Mean difference vs the baseline (positive = better; Brier: negative = better)")
display(delta.round(3))
print("Folds (of 25) in which the model beats the baseline")
display(won)
won.to_csv(f"{TAB}/review4_folds_beating_baseline.csv")
'''),
("code", r'''
order = ["Majority class", BASE, *SINGLE]
fig, ax = plt.subplots(1, 4, figsize=(17, 4))
for a, m_ in zip(ax, ["ROC-AUC", "PR-AUC", "MCC", "F1"]):
    data = [per_fold.loc[per_fold["model"] == n, m_] for n in order]
    bp = a.boxplot(data, showmeans=True, patch_artist=True, widths=0.6)
    for i, box in enumerate(bp["boxes"]):
        box.set_facecolor("#dddddd" if i < 2 else "#aed6f1")
    a.axhline(per_fold.loc[per_fold["model"] == BASE, m_].mean(), color="#c0392b", ls="--", lw=1)
    a.set_xticks(range(1, len(order) + 1), ["Majority", "Baseline", "LogReg", "RF", "ExtraT", "LGBM", "XGB", "CatB"],
                 rotation=45, fontsize=8)
    a.set_title(f"{m_} (25 grouped test folds)"); a.grid(axis="y", alpha=.3)
plt.suptitle("Red dashed line = literature baseline mean; decisions at each model's own predict(), no threshold tuning", y=1.03)
plt.tight_layout(); plt.savefig(f"{FIG}/14_model_comparison_vs_baseline.png", bbox_inches="tight"); plt.show()
'''),
("md", r'''
### Choosing the final model

A final model has to do two things well: **decide** (MCC — uses all four cells of the confusion matrix and is not
inflated by the 83 % majority class) and **rank** patients by risk (PR-AUC — threshold-free and sensitive to the rare
class). The final model is the single model with the best **average rank over MCC and PR-AUC** across the 25 test
folds, and it must beat the baseline on every headline metric.

*Why not MCC alone:* on MCC alone logistic regression, CatBoost and LightGBM are separated by 0.001–0.003, far inside the
±0.05 fold-to-fold spread — a tie — while logistic regression ranks patients clearly worse (ROC-AUC about 0.02 lower).
Both rankings are printed below so the choice can be checked.
'''),
("code", r'''
ranks = pd.DataFrame({"MCC": mean.loc[SINGLE, "MCC"], "PR-AUC": mean.loc[SINGLE, "PR-AUC"]})
ranks["rank by MCC"] = ranks["MCC"].rank(ascending=False)
ranks["rank by PR-AUC"] = ranks["PR-AUC"].rank(ascending=False)
ranks["average rank"] = ranks[["rank by MCC", "rank by PR-AUC"]].mean(axis=1)
ranks = ranks.sort_values(["average rank", "MCC"], ascending=[True, False])
display(ranks.round(4))
FINAL = ranks.index[0]
check = pd.DataFrame({"Final: " + FINAL: mean.loc[FINAL], "Baseline": mean.loc[BASE]}).loc[METRICS + ["Specificity", "Precision"]]
check["better?"] = [(a < b) if k == "Brier" else (a > b) for k, a, b in zip(check.index, check.iloc[:, 0], check.iloc[:, 1])]
print(f"FINAL MODEL = {FINAL}")
display(check.round(3))
stat = {m_: wilcoxon(per_fold[per_fold.model == FINAL][m_].to_numpy(), per_fold[per_fold.model == BASE][m_].to_numpy()).pvalue
        for m_ in ["ROC-AUC", "PR-AUC", "MCC", "F1", "Accuracy"]}
print("Wilcoxon signed-rank p-values, final vs baseline over the 25 paired folds (folds overlap, so read as indicative):")
print({k: f"{v:.1e}" for k, v in stat.items()})
'''),
("md", r'''
## 3 · "Ensembles of ensembles" — what averaging four ensembles adds

Random forest, LightGBM, XGBoost and CatBoost are each already an ensemble of hundreds of trees. The Review-3 model
averaged all four. Below, that average (of the same class-weighted models, decided at 0.5) is compared with the best
single model on the same 25 folds.
'''),
("code", r'''
AVG = "Average of 4 (ensemble of ensembles)"
e = pd.DataFrame({"Best single model: " + FINAL: mean.loc[FINAL], "Average of RF+LGBM+XGB+CatBoost": mean.loc[AVG]}).loc[METRICS]
e["difference (average - single)"] = e.iloc[:, 1] - e.iloc[:, 0]
e["folds where average is better"] = ["{}/{}".format(*folds_won(per_fold, AVG, FINAL, m_)[:2]) for m_ in METRICS]
display(e.round(4))
e.to_csv(f"{TAB}/review4_ensemble_vs_single.csv")
'''),
("md", r'''
Averaging four ensembles changes the scores by about a hundredth or less — inside the fold-to-fold spread — while it
quadruples training time and makes the explanation an average of four models. Following the panel's advice, the final
model is **one** model. (The average is kept in the comparison only as evidence.)

## 4 · Why the Review-3 model needed a threshold

The Review-3 model (unweighted average of four models) is refitted on the training part of the same held-out split used
in notebooks 02–03 and decided two ways: at the ordinary 0.5 and at its tuned 0.258.
'''),
("code", r'''
tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=2026).split(num, y, groups))
old = InhibitorEnsemble().fit(num.iloc[tr], cat.iloc[tr], y[tr])
p_old = old.predict_proba(X.iloc[te])
rows = {"Review-3 model, decision at 0.5": default_metrics(y[te], p_old, p_old >= 0.5),
        "Review-3 model, tuned threshold 0.258": default_metrics(y[te], p_old, p_old >= 0.258)}
fitted = {n: make_model(n).fit(num.iloc[tr], cat.iloc[tr], y[tr]) for n in ["Majority class", BASE, *SINGLE]}
P = {n: m_.predict_proba(X.iloc[te]) for n, m_ in fitted.items()}
D = {n: m_.predict(X.iloc[te]) for n, m_ in fitted.items()}
rows[f"New final model ({FINAL}), own predict()"] = default_metrics(y[te], P[FINAL], D[FINAL])
display(pd.DataFrame(rows).T[["Predicted positive rate", "Sensitivity", "Specificity", "MCC", "F1", "Accuracy", "ROC-AUC"]].round(3))
'''),
("md", r'''
At 0.5 the Review-3 model flags almost nobody (sensitivity near zero): its probabilities sit around the 17 % base rate,
so it only works with the tuned cut-off. The new model reaches its operating point by itself, through training, and
`predict()` is the decision — there is no threshold to choose, store or justify.

## 5 · Sensitivity analysis — how strong should the class weighting be?

Power 0 = no weighting, 1 = fully balanced (both classes weigh the same). The project uses 0.5. Shown for the final model
on repeat 0 (5 grouped folds).
'''),
("code", r'''
from sklearn.model_selection import StratifiedGroupKFold as SGKF
sweep = []
for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
    for k, (a_, b_) in enumerate(SGKF(5, shuffle=True, random_state=0).split(num, y, groups)):
        m_ = InhibitorModel(FINAL, weight_power=w).fit(num.iloc[a_], cat.iloc[a_], y[a_])
        sweep.append({"weight power": w, "fold": k, **default_metrics(y[b_], m_.predict_proba(X.iloc[b_]), m_.predict(X.iloc[b_]))})
sweep = pd.DataFrame(sweep).groupby("weight power")[["ROC-AUC", "PR-AUC", "MCC", "F1", "Sensitivity", "Specificity",
                                                      "Accuracy", "Predicted positive rate"]].mean()
sweep.to_csv(f"{TAB}/review4_class_weight_sweep.csv")
display(sweep.round(3))
fig, ax = plt.subplots(figsize=(8, 3.8))
for c, st_ in [("Sensitivity", "-o"), ("Specificity", "-s"), ("Accuracy", "-^"), ("MCC", "-D"), ("ROC-AUC", "--")]:
    ax.plot(sweep.index, sweep[c], st_, label=c)
bm = mean.loc[BASE]
ax.axhline(bm["MCC"], color="#c0392b", ls=":", lw=1); ax.text(1.0, bm["MCC"], " baseline MCC", color="#c0392b", fontsize=8, va="bottom", ha="right")
ax.axvline(0.5, color="k", lw=0.8, ls=":"); ax.set_xlabel("class-weight power (0 = none, 1 = balanced)")
ax.set_title(f"{FINAL}: weighting trades sensitivity for specificity; ranking (ROC-AUC) is unchanged")
ax.legend(fontsize=8, ncol=3); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/15_class_weight_sweep.png", bbox_inches="tight"); plt.show()
'''),
("md", r'''
Weighting does not change how well the model **ranks** patients (ROC-AUC is flat); it chooses the balance between
catching inhibitor cases (sensitivity) and avoiding false alarms (specificity). With no weighting the model catches
very few cases; full balancing catches more but flags many more patients and costs accuracy. 0.5 is the middle setting,
and at it the model beats the baseline on all headline metrics (§2).

## 6 · Held-out test split (same split as notebooks 02–03)
'''),
("code", r'''
print(f"Held-out test: {len(te)} reports, {y[te].sum()} with inhibitor, {len(set(groups[te]))} unseen variants")
ho = pd.DataFrame({n: default_metrics(y[te], P[n], D[n]) for n in fitted}).T
display(ho[HEADLINE].round(3))
ho.to_csv(f"{TAB}/review4_holdout_all_models.csv")

def group_bootstrap(p, pred, n=1000, seed=0):
    rng, g = np.random.default_rng(seed), groups[te]
    ug = np.unique(g); pos = {k: np.where(g == k)[0] for k in ug}
    out = []
    for _ in range(n):
        idx = np.concatenate([pos[k] for k in rng.choice(ug, len(ug))])
        if y[te][idx].min() != y[te][idx].max():
            out.append(default_metrics(y[te][idx], p[idx], pred[idx]))
    return pd.DataFrame(out).quantile([0.025, 0.975])
ci_rows = {}
for n in [BASE, FINAL]:
    point, ci = default_metrics(y[te], P[n], D[n]), group_bootstrap(P[n], D[n])
    ci_rows[n] = {c: f"{point[c]:.3f} [{ci.loc[0.025, c]:.3f}–{ci.loc[0.975, c]:.3f}]"
                  for c in ["ROC-AUC", "PR-AUC", "MCC", "F1", "Balanced accuracy", "Sensitivity", "Specificity", "Accuracy"]}
ci_tab = pd.DataFrame(ci_rows); ci_tab.to_csv(f"{TAB}/review4_holdout_final_vs_baseline_ci.csv")
print("Point estimate [95 % variant-bootstrap interval]"); display(ci_tab)
'''),
("code", r'''
fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
for n, c in [(BASE, "#c0392b"), (FINAL, "#2e86c1"), ("Logistic regression", "#95a5a6")]:
    fpr, tpr, _ = roc_curve(y[te], P[n]); pr, rc, _ = precision_recall_curve(y[te], P[n])
    ax[0].plot(fpr, tpr, color=c, label=f"{n} (AUC {roc_auc_score(y[te], P[n]):.3f})")
    ax[1].plot(rc, pr, color=c, label=f"{n} (AP {average_precision_score(y[te], P[n]):.3f})")
    m_ = default_metrics(y[te], P[n], D[n])
    ax[0].plot(1 - m_["Specificity"], m_["Sensitivity"], "o", color=c, ms=8, mec="k")
ax[0].plot([0, 1], [0, 1], "k:", lw=1); ax[1].axhline(y[te].mean(), color="k", ls=":", lw=1)
ax[0].set(xlabel="1 − specificity", ylabel="sensitivity", title="ROC (dots = each model's own predict())")
ax[1].set(xlabel="recall", ylabel="precision", title="Precision–recall")
ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
for a, n in zip(ax[2:], [BASE, FINAL]):
    cm = confusion_matrix(y[te], D[n])
    a.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        a.text(j, i, v, ha="center", va="center", fontsize=14, color="white" if v > cm.max() / 2 else "black")
    a.set_xticks([0, 1], ["pred: no", "pred: inhibitor"]); a.set_yticks([0, 1], ["true: no", "true: inhibitor"])
    a.set_title(("Baseline" if n == BASE else "Final: " + n) + " — confusion matrix")
plt.tight_layout(); plt.savefig(f"{FIG}/16_holdout_final_vs_baseline.png", bbox_inches="tight"); plt.show()
'''),
("md", r'''
## 7 · Train every model on all 4,962 reports for the dashboard

Each model is refitted on all labelled reports and saved to `models/app/` with a SHAP background sample and its
cross-validated scores, so the dashboard can switch between them. The Review-3 ensemble stays available as
`models/final_inhibitor_ensemble.joblib` for reference.
'''),
("code", r'''
from src.registry import APP_DIR, slug, save_app_model
APP_DIR.mkdir(parents=True, exist_ok=True)
background = X.sample(200, random_state=0)
DESCR = {
    BASE: "Published method (Singh & Singh 2025) without its leakage: 24 label-encoded inputs, over-sampling of "
          "training rows, random forest, decision at 0.5.",
    "Logistic regression": "Linear model on the 51 inputs (one-hot categories, standardised numbers).",
    "Random forest": "500 bagged decision trees.", "Extra trees": "500 extremely randomised trees.",
    "LightGBM": "Gradient-boosted trees (leaf-wise).", "XGBoost": "Gradient-boosted trees (depth-wise).",
    "CatBoost": "Gradient-boosted symmetric trees.",
}
registry = {"final": FINAL, "baseline": BASE, "models": []}
t = time.time()
for n in [BASE, *SINGLE]:
    m_ = make_model(n).fit(num, cat, y)
    cv = {k: round(float(mean.loc[n, k]), 4) for k in METRICS + ["Specificity", "Precision"]}
    path = save_app_model(m_, background, {
        "name": n, "role": "final" if n == FINAL else ("baseline" if n == BASE else "comparison"),
        "description": DESCR[n], "trained_on": "4,962 reports with a recorded outcome",
        "n_train": int(len(y)), "prevalence": float(y.mean()),
        "decision": "the model's own predict() (score >= 0.5); no tuned threshold",
        "class_weight_power": getattr(m_, "weight_power_", None), "cv_5x5_grouped": cv})
    registry["models"].append({"name": n, "file": path.name, "role": "final" if n == FINAL else ("baseline" if n == BASE else "comparison")})
json.dump(registry, open(APP_DIR / "registry.json", "w"), indent=2)
print(f"saved {len(registry['models'])} models in {time.time() - t:.0f} s:")
for f in sorted(APP_DIR.glob("*.joblib")):
    print(f"  {f.name:40s} {f.stat().st_size / 1e6:5.1f} MB")
'''),
("md", r'''
## Summary

* **Baseline first:** the published method, run without leakage, is the reference (§1).
* **Threshold removed:** every model decides with its own `predict()`; class weighting is one fixed training setting.
* **Better than the baseline:** the final single model beats the baseline on ranking (ROC-AUC, PR-AUC), on the
  decision metrics (MCC, F1, balanced accuracy, sensitivity, specificity, precision) and on accuracy across the 25
  grouped folds — see the tables in §2 and the held-out intervals in §6.
* **About accuracy:** with 16.8 % positives, answering "no inhibitor" for everybody scores about 83 % and catches no
  case. No model can beat that by much on accuracy; the right comparison is MCC, F1, sensitivity and PR-AUC.
* **No ensembles of ensembles:** averaging four tree ensembles adds nothing measurable (§3); the final model is one model.
* Tables: `results/tables/review4_*.csv` · Figures: `results/figures/14–16_*.png` · Models: `models/app/`.
'''),
]

if __name__ == "__main__":
    build("06_baseline_and_model_comparison.ipynb", cells)
