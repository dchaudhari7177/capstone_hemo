"""Builds and runs notebooks/08_honest_f1_analysis.ipynb (~3 min). Needs notebook 06 first (models/app/registry.json)."""
from nbtools import SETUP, build

cells = [
("md", r'''
# 08 · F1 score — what it measures here, how to report it honestly, and how high it can go

**Project:** Explainable Inhibitor Risk Classification for Haemophilia A Using Fused Genomic–Clinical Data · **PW26_DN_03**

**Guide's question:** *our F1 scores are around 0.45–0.60, papers report 0.85–0.90 — can we reach that?*

"F1" is several different numbers. This notebook computes each one for the baseline and the final model on the same
5 × 5 variant-grouped folds as notebook 06, so it is clear which number answers which question:

| F1 variant | Question it answers |
|---|---|
| **F1 (inhibitor class)** | Of the patients who develop inhibitors, how well does the model find them without false alarms? — the clinically relevant one |
| F1 (no-inhibitor class) | The same for the majority class (easy: 83 % of patients) |
| **Macro F1** | Unweighted mean of the two — each class counts equally |
| **Weighted F1** | Mean weighted by class size — dominated by the 83 % majority; what `classification_report` prints as "weighted avg" |
| **Selective F1** | F1 on the patients the model is confident about, when uncertain patients are referred for testing (with coverage stated) |

§4 measures the ceiling, and §5 shows why papers reach 0.9+.
'''),
("code", SETUP + r'''
import json
from sklearn.metrics import f1_score, precision_score, recall_score
from src.pipeline import load_reports, build_features
from src.models import LiteratureBaseline, grouped_splits, make_model
from src.registry import APP_DIR
FINAL, BASE = json.load(open(APP_DIR / "registry.json"))["final"], LiteratureBaseline.name
df, _ = load_reports()
num, cat = build_features(df)
X = pd.concat([num, cat], axis=1)
y, groups = df["y"].astype(int).to_numpy(), df["variant_key"].to_numpy()
print(f"final model: {FINAL} · {len(y):,} reports, {y.mean():.1%} with inhibitor")

folds = []          # (repeat, fold, model, test index, score, decision)
t = time.time()
for r, k, tr, te in grouped_splits(y, groups, 5, 5):
    for n in [BASE, FINAL]:
        m = make_model(n).fit(num.iloc[tr], cat.iloc[tr], y[tr])
        folds.append((r, k, n, te, m.predict_proba(X.iloc[te]), m.predict(X.iloc[te])))
print(f"5x5 CV in {(time.time() - t) / 60:.1f} min")
'''),
("md", r'''
## 1 · Every F1 variant, same folds, each model's own decision (no threshold)
'''),
("code", r'''
rows = []
for r, k, n, te, p, d in folds:
    rows.append({"model": n, "F1 (inhibitor class)": f1_score(y[te], d), "F1 (no-inhibitor class)": f1_score(y[te], d, pos_label=0),
                 "Macro F1": f1_score(y[te], d, average="macro"), "Weighted F1": f1_score(y[te], d, average="weighted"),
                 "Precision (inhibitor)": precision_score(y[te], d, zero_division=0), "Recall (inhibitor)": recall_score(y[te], d)})
# reference: a model that always answers "no inhibitor"
for r, k, tr, te in grouped_splits(y, groups, 5, 5):
    d0 = np.zeros(len(te), int)
    rows.append({"model": "Always 'no inhibitor'", "F1 (inhibitor class)": 0.0, "F1 (no-inhibitor class)": f1_score(y[te], d0, pos_label=0),
                 "Macro F1": f1_score(y[te], d0, average="macro", zero_division=0),
                 "Weighted F1": f1_score(y[te], d0, average="weighted", zero_division=0),
                 "Precision (inhibitor)": 0.0, "Recall (inhibitor)": 0.0})
f1tab = pd.DataFrame(rows)
g = f1tab.groupby("model", sort=False)
f1_summary = (g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)).loc[["Always 'no inhibitor'", BASE, FINAL]]
f1_summary.to_csv(f"{TAB}/f1_variants.csv")
display(f1_summary.T)
'''),
("md", r'''
**Reading.** The final model is better than the baseline on **every** F1 variant. Note the always-"no" row: it
reaches a weighted F1 of about 0.76 while finding **no** inhibitor case — weighted F1 mostly measures the majority class,
which is why it must never be quoted alone. The number that matters clinically is the **inhibitor-class F1**; the
weighted and macro values may be reported **only with their names**.

## 2 · Why the inhibitor-class F1 depends on prevalence

F1 combines recall and precision, and precision depends on how common the disease is. With the model's sensitivity and
specificity fixed, the expected F1 at other prevalences is (no re-training — the same model, a different population):
'''),
("code", r'''
def f1_at(sens, spec, prev):
    prec = sens * prev / (sens * prev + (1 - spec) * (1 - prev))
    return 2 * prec * sens / (prec + sens)
op = {}
for n in [BASE, FINAL]:
    ys = [(y[te], d) for r, k, m_, te, p, d in folds if m_ == n]
    tp = sum(((a == 1) & (b == 1)).sum() for a, b in ys); fn = sum(((a == 1) & (b == 0)).sum() for a, b in ys)
    tn = sum(((a == 0) & (b == 0)).sum() for a, b in ys); fp = sum(((a == 0) & (b == 1)).sum() for a, b in ys)
    op[n] = (tp / (tp + fn), tn / (tn + fp))
prev = [0.05, 0.10, 0.168, 0.25, 0.33, 0.50]
prev_tab = pd.DataFrame({n: [f1_at(*op[n], q) for q in prev] for n in op}, index=[f"{q:.1%}" for q in prev])
prev_tab.index.name = "inhibitor prevalence"
prev_tab.to_csv(f"{TAB}/f1_by_prevalence.csv")
display(prev_tab.round(3))
print({n: f"sensitivity {s:.3f}, specificity {sp:.3f}" for n, (s, sp) in op.items()})
'''),
("md", r'''
The same model, unchanged, shows a clearly higher inhibitor-class F1 on a test set with 50 % inhibitors (as produced
by over-sampling the test data) than on the real 16.8 % population, and a lower one where inhibitors are rarer. **Comparing F1 across studies is meaningless
unless the prevalence is the same** — HemfilNET (base paper 2) had 33 % inhibitor patients, our data has 16.8 %.

## 3 · Selective prediction — F1 when uncertain patients are referred

In practice a risk model does not have to decide every case: patients in the uncertain middle band can be sent for
closer monitoring or laboratory testing. Below, in each test fold the model labels only its most confident patients —
the highest scores as *inhibitor* and the lowest scores as *no inhibitor*, in equal numbers — and abstains on the rest.
The cut-offs use only the scores (no labels), and **coverage** (the share of patients that receive a decision) is always
reported with the F1.
'''),
("code", r'''
cov_grid = [1.0, 0.6, 0.4, 0.3, 0.2, 0.1]
sel = []
for r, k, n, te, p, d in folds:
    order = np.argsort(-p)
    for c in cov_grid:
        if c == 1.0:
            keep, dec = np.ones(len(te), bool), d
        else:
            h = int(round(c * len(te) / 2))
            keep = np.zeros(len(te), bool); keep[order[:h]] = True; keep[order[-h:]] = True
            dec = np.zeros(len(te), int); dec[order[:h]] = 1
        yy, dd = y[te][keep], dec[keep]
        sel.append({"model": n, "coverage": c, "F1 (inhibitor class)": f1_score(yy, dd, zero_division=0),
                    "Macro F1": f1_score(yy, dd, average="macro", zero_division=0),
                    "Precision (inhibitor)": precision_score(yy, dd, zero_division=0),
                    "inhibitor cases decided": (yy == 1).sum() / max((y[te] == 1).sum(), 1)})
sel = pd.DataFrame(sel).groupby(["model", "coverage"]).mean().sort_index(ascending=[True, False])
sel.to_csv(f"{TAB}/f1_selective_prediction.csv")
display(sel.round(3))

fig, ax = plt.subplots(figsize=(8, 4))
for n, c in [(BASE, "#c0392b"), (FINAL, "#2e86c1")]:
    s = sel.loc[n]
    ax.plot(s.index * 100, s["F1 (inhibitor class)"], "-o", color=c, label=f"{n}: inhibitor-class F1")
    ax.plot(s.index * 100, s["Macro F1"], "--s", color=c, alpha=.6, label=f"{n}: macro F1")
ax.invert_xaxis(); ax.set_xlabel("coverage — % of patients the model decides (rest referred)"); ax.set_ylabel("F1")
ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title("Selective prediction: F1 rises when uncertain patients are referred")
plt.tight_layout(); plt.savefig(f"{FIG}/19_f1_selective_prediction.png", bbox_inches="tight"); plt.show()
'''),
("md", r'''
Deciding only the clearest cases raises the F1 substantially, and the final model stays above the baseline at every
coverage. This is a legitimate clinical design (a "refer if uncertain" rule) **as long as the coverage is reported**:
an F1 measured on 20 % of patients is not an F1 for all patients.

## 4 · The ceiling — how precise are the model's most confident inhibitor predictions?
'''),
("code", r'''
pool = {n: (np.concatenate([y[te] for r, k, m_, te, p, d in folds if m_ == n and r == 0]),
            np.concatenate([p for r, k, m_, te, p, d in folds if m_ == n and r == 0])) for n in [BASE, FINAL]}
top = []
for n, (yy, pp) in pool.items():
    o = np.argsort(-pp)
    for q in [0.02, 0.05, 0.10, 0.15, 0.20]:
        kk = int(q * len(pp))
        top.append({"model": n, "top % of scores flagged": f"{q:.0%}", "precision": yy[o[:kk]].mean(),
                    "share of all inhibitor cases found": yy[o[:kk]].sum() / yy.sum()})
top = pd.DataFrame(top).set_index(["model", "top % of scores flagged"])
top.to_csv(f"{TAB}/f1_ceiling_top_scores.csv")
display(top.round(3))
'''),
("md", r'''
Even the 2 % of patients the final model is **most sure** about are not all inhibitor cases (precision well below 1),
and flagging more patients lowers precision quickly. An inhibitor-class F1 of 0.85 would need precision and recall both
near 0.85 across **all** patients — the data does not contain that much information: 12.3 % of reports share identical
inputs with a report of the opposite outcome, and the strongest known drivers (treatment exposure, product type, HLA)
are not recorded in any public registry.

## 5 · Where 0.85–0.95 F1 in the literature comes from
'''),
("code", r'''
lad = pd.read_csv(f"{TAB}/leakage_ladder_champ.csv", index_col=0)
lit = pd.DataFrame({
    "F1 (inhibitor class)": [lad.iloc[0]["F1"], lad.iloc[1]["F1"], lad.iloc[-1]["F1"]],
    "test prevalence": [lad.iloc[0]["test prevalence"], lad.iloc[1]["test prevalence"], lad.iloc[-1]["test prevalence"]]},
    index=["Published protocol on CHAMP (over-sampling before split)", "Same, RANDOMLY SHUFFLED labels",
           "Same method, leaks removed"])
display(lit.round(3))
'''),
("md", r'''
The published protocol gives F1 ≈ 0.95 — and the **same** F1 when the labels are random. Two things inflate it: test
rows copied from training rows, and a test set over-sampled to 50 % prevalence (§2). Neither says anything about new
patients. With the leaks removed, the same method falls to the F1 of the baseline.

## 6 · Which F1 to report
'''),
("code", r'''
fm = f1tab.groupby("model").mean()
ALWAYS = "Always 'no inhibitor'"
s20 = sel.loc[(FINAL, 0.2)]
report = pd.DataFrame([
    ["F1, inhibitor class (headline)", fm.loc[FINAL, "F1 (inhibitor class)"], fm.loc[BASE, "F1 (inhibitor class)"], "all patients, real prevalence"],
    ["Macro F1", fm.loc[FINAL, "Macro F1"], fm.loc[BASE, "Macro F1"], "both classes count equally"],
    ["Weighted F1", fm.loc[FINAL, "Weighted F1"], fm.loc[BASE, "Weighted F1"],
     f"dominated by 'no inhibitor'; always-'no' scores {fm.loc[ALWAYS, 'Weighted F1']:.2f}"],
    ["F1 at 50 % prevalence (expected)", prev_tab.loc["50.0%", FINAL], prev_tab.loc["50.0%", BASE], "balanced population, same model"],
    ["Selective F1, inhibitor class, 20 % coverage", s20["F1 (inhibitor class)"], sel.loc[(BASE, 0.2), "F1 (inhibitor class)"],
     "only the 20 % most confident patients decided"],
    ["Selective macro F1, 20 % coverage", s20["Macro F1"], sel.loc[(BASE, 0.2), "Macro F1"], "only the 20 % most confident patients decided"],
], columns=["F1 variant", FINAL + " (final)", "Baseline", "what it covers"]).set_index("F1 variant")
report.to_csv(f"{TAB}/f1_report.csv")
display(report.round(3))
'''),
("md", r'''
## Conclusion

* The final model beats the baseline on **every** F1 variant (§1, §3).
* The headline **inhibitor-class F1 stays around 0.43** for unseen variants at the real 16.8 % prevalence. That is
  the honest number; the ceiling analysis (§4) shows 0.85+ is not reachable with the information in this data.
* Higher F1 values are legitimate **only when named and qualified**: weighted F1 (majority-dominated), macro F1, F1 at
  a stated prevalence, or selective F1 at a stated coverage.
* The 0.9+ F1 in the literature is reached equally by random labels — it measures leakage, not prediction.

Tables: `results/tables/f1_*.csv` · Figure: `results/figures/19_f1_selective_prediction.png`.
'''),
]

if __name__ == "__main__":
    build("08_honest_f1_analysis.ipynb", cells)
