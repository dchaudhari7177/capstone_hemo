"""Builds and runs notebooks/07_all_10064_rows_without_cleaning.ipynb (~6 min). Needs notebook 06 first."""
from nbtools import SETUP, build

cells = [
("md", r'''
# 07 · Training on all 10,064 rows, without cleaning

**Project:** Explainable Inhibitor Risk Classification for Haemophilia A Using Fused Genomic–Clinical Data · **PW26_DN_03**

**Guide's request:** *train the model on the whole ~10,000-row dataset, without cleaning it down to ~5,000 records.*

This notebook does exactly that: every one of the 10,064 MMC3 rows is kept and labelled the way the earlier literature
did (**1 if the report says "Yes", otherwise 0**). The same final model and the same baseline as notebook 06 are trained
on all rows and evaluated with the same variant-grouped 5 × 5 protocol.

Because a model trained this way is graded against labels that were partly invented, every test fold is scored
**twice**: (a) against all labels, the way a paper would report it, and (b) against only the outcomes that were actually
recorded. A model trained only on the recorded rows of the same training folds is scored on the same rows, so the
comparison is like for like.
'''),
("code", SETUP + r'''
import json
from src.full_data import load_all_reports, status_table
from src.models import LiteratureBaseline, default_metrics, grouped_splits, make_model
from src.pipeline import build_features
from src.registry import APP_DIR, save_app_model
FINAL = json.load(open(APP_DIR / "registry.json"))["final"]
BASE = LiteratureBaseline.name
df = load_all_reports()
num, cat = build_features(df)
X = pd.concat([num, cat], axis=1)
y_all = df["y"].astype(int).to_numpy()                 # literature labels: Yes = 1, everything else = 0
y_rec = df["y_recorded"].to_numpy()                    # recorded outcome, NaN if none
rec = ~np.isnan(y_rec)
groups = df["variant_key"].to_numpy()
print(f"final model from notebook 06: {FINAL}")
print(f"{len(df):,} rows · labelled 1: {y_all.sum()} ({y_all.mean():.1%}) · with a recorded outcome: {rec.sum():,}")
display(status_table(df))
'''),
("md", r'''
**What the 10,064 rows are.** Only **4,962** rows carry a recorded outcome (836 yes, 4,126 no). The other **5,102**
become "no inhibitor" under the literature rule:

* **3,804** reports whose outcome was never given ("Not reported", "Not", blank);
* **1,289** gnomAD v2.1.1 rows — carriers from a **general-population database**, not haemophilia patients. They were
  never treated with FVIII, so "no inhibitor" is not an observation about them;
* **9** rows with shifted columns or a non-F8 variant.

So in this training set **55 % of the "no inhibitor" labels are not observations**.
'''),
("code", r'''
rows, oof_clean, oof_all = [], np.full(len(df), np.nan), np.full(len(df), np.nan)
t = time.time()
for r, k, tr, te in grouped_splits(y_all, groups, repeats=5, folds=5):
    tr_rec, te_rec = tr[rec[tr]], te[rec[te]]
    for name in [FINAL, BASE]:
        m_all = make_model(name).fit(num.iloc[tr], cat.iloc[tr], y_all[tr])
        m_cln = make_model(name).fit(num.iloc[tr_rec], cat.iloc[tr_rec], y_rec[tr_rec].astype(int))
        for label, m_ in [("trained on all 10,064 rows (unknown = no)", m_all),
                          ("trained on recorded outcomes only (4,962)", m_cln)]:
            p_te, d_te = m_.predict_proba(X.iloc[te]), m_.predict(X.iloc[te])
            rows.append({"model": name, "training data": label, "scored against": "(a) all test rows, literature labels",
                         "repeat": r, "fold": k, **default_metrics(y_all[te], p_te, d_te)})
            sel = rec[te]
            rows.append({"model": name, "training data": label, "scored against": "(b) recorded outcomes only",
                         "repeat": r, "fold": k, **default_metrics(y_rec[te_rec].astype(int), p_te[sel], d_te[sel])})
            if r == 0 and name == FINAL:
                (oof_all if m_ is m_all else oof_clean)[te] = p_te
    print(f"repeat {r} fold {k}  ({(time.time() - t) / 60:.1f} min)", end="\r")
res = pd.DataFrame(rows)
res.to_csv(f"{TAB}/all_rows_per_fold.csv", index=False)
cols = ["ROC-AUC", "PR-AUC", "MCC", "F1", "Balanced accuracy", "Sensitivity", "Specificity", "Accuracy",
        "Majority-class accuracy", "Predicted positive rate"]
g = res.groupby(["scored against", "model", "training data"])[cols]
summary = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
summary.to_csv(f"{TAB}/all_rows_summary.csv")
display(summary)
'''),
("code", r'''
mm = res.groupby(["scored against", "model", "training data"])[cols].mean()
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
for a, sc in zip(ax, ["(a) all test rows, literature labels", "(b) recorded outcomes only"]):
    sub = mm.loc[sc].loc[FINAL]
    x = np.arange(4); w = 0.38
    for i, (lab, c) in enumerate([("trained on all 10,064 rows (unknown = no)", "#7f8c8d"),
                                  ("trained on recorded outcomes only (4,962)", "#2e86c1")]):
        v = sub.loc[lab, ["Accuracy", "ROC-AUC", "MCC", "F1"]].to_numpy()
        a.bar(x + (i - .5) * w, v, w, label=lab, color=c)
        for xi, vi in zip(x, v):
            a.text(xi + (i - .5) * w, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=8)
    a.axhline(sub["Majority-class accuracy"].iloc[0], color="k", ls=":", lw=1)
    a.text(3.6, sub["Majority-class accuracy"].iloc[0], "always 'no'", fontsize=8, ha="right", va="bottom")
    a.set_xticks(x, ["Accuracy", "ROC-AUC", "MCC", "F1"]); a.set_ylim(0, 1.05); a.set_title(f"{FINAL} — scored on {sc}")
ax[0].legend(fontsize=8, loc="upper right")
plt.tight_layout(); plt.savefig(f"{FIG}/17_all_rows_vs_recorded.png", bbox_inches="tight"); plt.show()
'''),
("md", r'''
**Reading.**

* Scored the literature way **(a)**, the all-rows model shows a high accuracy — but that is close to the 91.7 % a model
  gets by always answering "no", because half of the negatives are rows with no outcome and gnomAD controls.
* Scored against **recorded outcomes (b)** — the question a clinician actually asks — the model trained on the recorded
  rows does better on the decision metrics, and the all-rows model's decision is shifted towards "no inhibitor": it was
  taught that thousands of untreated or unreported people are negatives.
* The two training sets rank patients similarly (ROC-AUC), because most unknown rows resemble the recorded negatives —
  but not all of them, as the next cell shows.
'''),
("code", r'''
first = res[(res.repeat == 0)]
status = df["label_status"]
score = pd.DataFrame({"status": status, "score (model trained on recorded outcomes)": oof_clean})
desc = score.groupby("status")["score (model trained on recorded outcomes)"].describe()[["count", "mean", "50%"]]
flag = (oof_clean >= 0.5)
desc["flagged as inhibitor risk"] = pd.Series(flag).groupby(status.to_numpy()).mean()
desc = desc.loc[["yes", "no", "unknown", "population"]]
desc.to_csv(f"{TAB}/all_rows_unknown_scores.csv")
display(desc.round(3))
fig, ax = plt.subplots(figsize=(8, 3.6))
for s_, c in [("yes", "#c0392b"), ("no", "#2e86c1"), ("unknown", "#7f8c8d"), ("population", "#27ae60")]:
    v = score.loc[status == s_].iloc[:, 1].dropna()
    ax.hist(v, bins=30, range=(0, 1), density=True, histtype="step", lw=2, color=c, label=f"{s_} (n={len(v):,})")
ax.axvline(0.5, color="k", ls=":", lw=1); ax.set_xlabel("out-of-fold risk score"); ax.set_ylabel("density")
ax.set_title("Rows labelled 'no' by the literature rule are not all low-risk"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/18_unknown_rows_scores.png", bbox_inches="tight"); plt.show()
'''),
("md", r'''
Scored out-of-fold by the model trained on recorded outcomes, a clear share of the "unknown" rows look like the
inhibitor cases (several of them are severe patients with null variants — the highest-risk group). The literature rule
teaches the model that these patients are negatives. That is the reason the project trains on recorded outcomes.

## Train the all-rows model for the dashboard

So the guide can compare both in the app, the final model is also trained on all 10,064 rows (literature labels) and
added to the dashboard as a separate, clearly labelled choice.
'''),
("code", r'''
m_ = make_model(FINAL).fit(num, cat, y_all)
mean_rec = mm.loc["(b) recorded outcomes only"].loc[FINAL].loc["trained on all 10,064 rows (unknown = no)"]
path = save_app_model(m_, X.sample(200, random_state=0), {
    "name": f"{FINAL} - all 10,064 rows (unknown = no)", "role": "all_rows",
    "description": f"Same {FINAL} model trained on every MMC3 row with the literature labelling (Yes = 1, everything else "
                   "= 0, incl. 3,804 unreported outcomes and 1,289 gnomAD population rows).",
    "trained_on": "all 10,064 MMC3 rows, unknown outcomes counted as 'no inhibitor'", "n_train": int(len(df)),
    "prevalence": float(y_all.mean()), "decision": "the model's own predict() (score >= 0.5); no tuned threshold",
    "class_weight_power": m_.weight_power_,
    "cv_5x5_grouped": {k: round(float(mean_rec[k]), 4) for k in ["ROC-AUC", "PR-AUC", "MCC", "F1", "Balanced accuracy",
                                                                "Sensitivity", "Specificity", "Accuracy"]},
    "cv_note": "scored against recorded outcomes only"})
reg = json.load(open(APP_DIR / "registry.json"))
reg["models"] = [e for e in reg["models"] if e["role"] != "all_rows"] + [{"name": f"{FINAL} - all 10,064 rows (unknown = no)",
                                                                          "file": path.name, "role": "all_rows"}]
json.dump(reg, open(APP_DIR / "registry.json", "w"), indent=2)
print("saved", path.name, f"{path.stat().st_size / 1e6:.1f} MB")
'''),
("md", r'''
## Conclusion

* Training on all 10,064 rows is possible and is now in the project and the dashboard.
* Its headline accuracy is high only because about half of its "no inhibitor" labels are invented (unreported outcomes
  and population-database controls) — the same label leak notebook 05 found in the published research.
* Against the outcomes that were actually recorded, the model trained on recorded outcomes is the better decision-maker,
  so it remains the project's final model; the all-rows model is kept as a documented comparison.

Tables: `results/tables/all_rows_*.csv` · Figures: `results/figures/17–18_*.png`.
'''),
]

if __name__ == "__main__":
    build("07_all_10064_rows_without_cleaning.ipynb", cells)
