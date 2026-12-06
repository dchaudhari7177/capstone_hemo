"""Builds and runs notebooks/05_literature_leakage_proof.ipynb (~3 min)."""
from nbtools import SETUP, build

cells = [
("md", r'''
# 05 · Proof of over-sampling and data leakage in the earlier published research

**Project:** Explainable Inhibitor Risk Classification for Haemophilia A Using Fused Genomic–Clinical Data · **PW26_DN_03**

**Review-3 panel request:** *"Show proof that the existing research has data leakage and over-sampling problems."*

The base paper (Singh & Singh 2025) reports **97.37 % accuracy** (random forest) for predicting FVIII inhibitors from the
CDC **CHAMP** variant list. This notebook re-runs that pipeline **on the same CHAMP file** and then on our EAHAD data,
and measures every leak with a controlled experiment — one change at a time.

The published pipeline, step by step:

| Step | What the paper does | Why it leaks |
|---|---|---|
| 1 | `History of Inhibitor`: "Yes" → 1, **everything else → 0** ("Not reported", blank) | invents "no inhibitor" labels for patients whose outcome was never recorded |
| 2 | Label-encodes **every** text column, incl. `HGVS cDNA`, genomic coordinate, protein notation | these columns are unique per row — a row ID, not biology |
| 3 | **Random over-sampling (ROS) of the whole dataset** | copies each inhibitor row ~8×, before any split |
| 4 | **Then** a random 80/20 split, random forest, decision at 0.5 | the copies land on both sides: the test set contains rows the model was trained on |

Five pieces of evidence follow: **(1)** label audit, **(2)** identifier audit, **(3)** copies between train and test,
**(4)** the shuffled-label control, **(5)** removing one leak at a time.
'''),
("code", SETUP + r'''
from src.literature import (CHAMP_IDENTIFIERS, champ_reference_matrix, eahad_reference_matrix, five_fold_published,
                            identifiers_only, label_audit, leakage_ladder, load_champ, published_protocol, repeat)
from src.pipeline import load_reports
from src.full_data import load_all_reports
SEEDS = range(5)            # every number below is the mean over 5 different over-samples / splits
champ = load_champ()
print(f"CHAMP 2022: {len(champ):,} variant rows, {champ.shape[1]} columns")
'''),
("md", r'''
## Evidence 1 — "unknown" outcomes were turned into "no inhibitor"

A report whose outcome was **never recorded** is not a patient without inhibitors. The published label rule makes it one.
EAHAD is shown twice: the 8,766 patient reports, and all 10,064 MMC3 rows (which include 1,289 gnomAD **population
database** rows — people from a general-population database, not haemophilia patients at all).
'''),
("code", r'''
X_c, y_c, st_c = champ_reference_matrix(champ)
X_c_noid, _, _ = champ_reference_matrix(champ, keep_identifiers=False)
eahad, _ = load_reports(keep_unknown=True)
X_e, y_e, st_e = eahad_reference_matrix(eahad)
X_e_noid = X_e.drop(columns=["hgvs_cdna_code"])
allrows = load_all_reports()
st_all = allrows["label_status"].replace({"population": "unknown", "other": "unknown"})
audit = pd.DataFrame([label_audit(st_c, "CHAMP (paper's dataset)"), label_audit(st_e, "EAHAD patient reports"),
                      label_audit(st_all, "EAHAD all 10,064 MMC3 rows")]).set_index("dataset")
audit.T.to_csv(f"{TAB}/leakage_label_audit.csv")
shown = audit.copy().astype(object)
for c in audit.columns:
    shown[c] = [f"{v:.1%}" if audit[c].dtype.kind == "f" else f"{int(v):,}" for v in audit[c]]
display(shown.T)

fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for a, (name, s) in zip(ax, [("CHAMP", st_c), ("EAHAD all 10,064 rows", st_all)]):
    c = pd.Series(s).value_counts().reindex(["yes", "no", "unknown"])
    a.barh(["inhibitor recorded", "no inhibitor recorded", "outcome NOT recorded\n(published: set to 'no')"],
           c.values, color=["#c0392b", "#2e86c1", "#999999"])
    for i, v in enumerate(c.values):
        a.text(v, i, f" {v:,} ({v / c.sum():.0%})", va="center")
    a.set_title(f"{name}: where the labels come from"); a.set_xlim(0, c.max() * 1.35)
plt.tight_layout(); plt.savefig(f"{FIG}/11_leakage_labels.png", bbox_inches="tight"); plt.show()
'''),
("md", r'''
**Reading.** In CHAMP, **43 %** of rows have no recorded outcome; the published rule turns all of them into negatives,
so **about half of all "no inhibitor" labels are invented**. Prevalence drops from 20.1 % (which matches published
epidemiology) to 11.4 %, and the majority-class accuracy — the score of a model that always answers "no" — rises from
79.9 % to **88.6 %**. Part of any accuracy figure reported this way is simply the padded majority class.
'''),
("md", r'''
## Evidence 2 — the "features" include row identifiers
'''),
("code", r'''
ident = pd.DataFrame({c: {"distinct values": champ[c].nunique(), "rows": len(champ),
                          "rows with a value seen only once": int((champ[c].map(champ[c].value_counts()) == 1).sum())}
                      for c in CHAMP_IDENTIFIERS}).T
ident["share unique"] = ident["rows with a value seen only once"] / ident["rows"]
display(ident)
id_cols = [c for c in CHAMP_IDENTIFIERS if c in X_c.columns]
only_id = identifiers_only(X_c, y_c, id_cols, seeds=SEEDS)
print("Published protocol fed ONLY the identifier columns (no biology):")
display(only_id.to_frame("identifiers only").T.round(3))
'''),
("md", r'''
`HGVS cDNA` is different for **every** CHAMP row — it is the variant's name, i.e. a primary key. A model given **only**
identifier columns (names and coordinates, no biological information) still reaches the 90s under the published
protocol. A genuine predictor cannot learn inhibitor risk from a name; the score comes from recognising rows.
'''),
("md", r'''
## Evidence 3 — over-sampling before the split copies training rows into the test set

ROS duplicates inhibitor rows until both classes are equal. Done **before** the split, the copies of one row are spread
across training and test. Below: the published protocol on CHAMP for 5 seeds, with the share of test rows that are
exact copies of a training row, and accuracy on the copied vs the genuinely new test rows.
'''),
("code", r'''
per_seed = pd.DataFrame([published_protocol(X_c, y_c, seed=s) for s in SEEDS])
per_seed.index.name = "seed"
display(per_seed[["Accuracy", "ROC-AUC", "F1", "test rows identical to a training row",
                  "inhibitor test rows identical to a training row", "accuracy on copied test rows",
                  "accuracy on new test rows"]].round(3))
cv5 = pd.DataFrame([five_fold_published(X_c, y_c, seed=s) for s in SEEDS]).mean()
print(f"Published protocol, 80/20 split : accuracy {per_seed['Accuracy'].mean():.1%}, AUC {per_seed['ROC-AUC'].mean():.3f}")
print(f"Published protocol, 5-fold CV   : accuracy {cv5['Accuracy']:.1%}, AUC {cv5['ROC-AUC']:.3f}  (paper: 97.37 %)")
print(f"Test rows that are copies of a training row: {per_seed['test rows identical to a training row'].mean():.1%}; "
      f"of the inhibitor test rows: {per_seed['inhibitor test rows identical to a training row'].mean():.1%}")
'''),
("md", r'''
**Reading.** The published protocol reproduces a mid-90s accuracy on CHAMP, the paper's range. But about **half of the
test rows are exact copies of training rows**, and almost **every inhibitor case in the test set is a copy** — the model
is graded on patients it has already seen, and it gets those **100 %** right. The test set does not measure prediction
on new patients. (5-fold CV after over-sampling, the other protocol used in this literature, gives the same picture.)
'''),
("md", r'''
## Evidence 4 — the shuffled-label control (the decisive test)

Shuffle the labels at random **before** anything else. The inputs then carry **no information** about the label, so any
honest protocol must score about **50 %** on the balanced (over-sampled) data. If the published protocol still scores
high, that score cannot come from biology — only from memorised copies.
'''),
("code", r'''
shuf = pd.DataFrame([published_protocol(X_c, y_c, seed=s, shuffle_labels=True) for s in SEEDS])
cmp = pd.DataFrame({"real labels": per_seed.mean(), "RANDOM labels": shuf.mean()}).T
display(cmp[["Accuracy", "ROC-AUC", "F1", "MCC", "Majority-class accuracy", "accuracy on copied test rows",
             "accuracy on new test rows"]].round(3))

fig, ax = plt.subplots(figsize=(7.5, 3.4))
vals = [per_seed["Accuracy"].mean(), shuf["Accuracy"].mean(), 0.5]
bars = ax.bar(["Published protocol\nreal labels", "Published protocol\nRANDOM labels", "What random labels\nshould score"],
              vals, color=["#7f8c8d", "#c0392b", "#2e86c1"])
for b_, v in zip(bars, vals):
    ax.text(b_.get_x() + b_.get_width() / 2, v - 0.08, f"{v:.1%}", ha="center", fontweight="bold", color="white", fontsize=12)
ax.axhline(0.9737, color="k", ls="--", lw=1); ax.text(2.45, 0.975, "paper: 97.37 %", ha="right", va="bottom", fontsize=8)
ax.set_ylim(0, 1.08); ax.set_ylabel("test accuracy"); ax.set_title("CHAMP: the published protocol scores the same on random labels")
plt.tight_layout(); plt.savefig(f"{FIG}/12_leakage_shuffled_labels.png", bbox_inches="tight"); plt.show()
'''),
("md", r'''
**Reading.** With **random labels** the published protocol scores **the same** as with the real ones (mid-90s instead of
~50 %). A model cannot predict random labels; it can only remember them. This proves that the reported accuracy is
produced by the evaluation protocol (copies of training rows in the test set), not by the model learning inhibitor
biology.
'''),
("md", r'''
## Evidence 5 — remove one leak at a time

Each row changes one step relative to the row above, so the drop between two rows is the effect of that one leak.
Row **E** is this project's protocol (variant-grouped split: a variant's reports are never on both sides).
'''),
("code", r'''
cols = ["Accuracy", "ROC-AUC", "F1", "MCC", "Majority-class accuracy", "test prevalence",
        "test rows identical to a training row"]
lad_c = leakage_ladder(X_c, y_c, st_c, X_c_noid, seeds=SEEDS)
lad_e = leakage_ladder(X_e, y_e, st_e, X_e_noid, groups=eahad["variant_key"].to_numpy(), seeds=SEEDS)
lad_c.to_csv(f"{TAB}/leakage_ladder_champ.csv"); lad_e.to_csv(f"{TAB}/leakage_ladder_eahad.csv")
print("CHAMP (the paper's dataset)"); display(lad_c[cols].round(3))
print("EAHAD (this project's dataset, 8,766 patient reports)"); display(lad_e[cols].round(3))

fig, ax = plt.subplots(1, 2, figsize=(14, 4.2), sharey=True)
for a, (name, lad) in zip(ax, [("CHAMP", lad_c), ("EAHAD", lad_e)]):
    lab = [i.split(".")[0] for i in lad.index]
    x = np.arange(len(lad))
    a.bar(x - 0.2, lad["Accuracy"], 0.4, label="accuracy", color="#7f8c8d")
    a.bar(x + 0.2, lad["ROC-AUC"], 0.4, label="ROC-AUC", color="#2e86c1")
    a.plot(x, lad["Majority-class accuracy"], "k_", ms=22, mew=2, label="always-'no' accuracy")
    a.set_xticks(x, lab); a.set_ylim(0.4, 1.02); a.set_title(name); a.grid(axis="y", alpha=.3)
ax[1].legend(fontsize=8, loc="upper right"); ax[0].set_ylabel("test score")
plt.suptitle("Removing the leaks one at a time (A = published, A' = random labels)", y=1.02)
plt.tight_layout(); plt.savefig(f"{FIG}/13_leakage_ladder.png", bbox_inches="tight"); plt.show()
'''),
("md", r'''
**Reading the ladder.**

* **A → A'** (random labels): no change on CHAMP (94.9 % → 95.2 %) and only a small one on EAHAD — the score does not
  depend on the labels.
* **A → B** (over-sample only the training rows): accuracy falls below the always-"no" level and ROC-AUC
  collapses from 0.99 to about 0.68 on CHAMP. This single change removes most of the published score — **the
  over-sampling order is the main leak**.
* **B → C** (drop identifier columns) and **C → D** (stop inventing "no" labels): accuracy keeps falling because the
  padded majority class is gone; ROC-AUC, which does not reward the majority class, rises slightly once the labels are
  honest.
* **D → E** (EAHAD only): in D about 30 % of test reports still have inputs identical to a training report — other
  patients with the **same variant**. EAHAD has several reports per variant, so a variant-grouped split is needed to
  test on genuinely new variants. With every leak removed, the published method scores about **0.70 ROC-AUC** (one
  split per seed, 100 trees; notebook 06 measures it on the full 5×5 protocol). This is the **baseline** that notebook
  06 compares our models against.
'''),
("code", r'''
summary = pd.DataFrame({
    "Paper (Singh & Singh 2025)": {"Accuracy": 0.9737, "ROC-AUC": np.nan, "Protocol": "published"},
    "Published protocol re-run on CHAMP": {"Accuracy": lad_c.iloc[0]["Accuracy"], "ROC-AUC": lad_c.iloc[0]["ROC-AUC"],
                                           "Protocol": "ROS before split, unknown = no, identifiers"},
    "Same, RANDOM labels": {"Accuracy": lad_c.iloc[1]["Accuracy"], "ROC-AUC": lad_c.iloc[1]["ROC-AUC"],
                            "Protocol": "nothing to learn - pure leakage"},
    "Same method, leaks removed (CHAMP)": {"Accuracy": lad_c.iloc[4]["Accuracy"], "ROC-AUC": lad_c.iloc[4]["ROC-AUC"],
                                           "Protocol": "split first, ROS on train only, no identifiers, recorded labels"},
    "Same method, leaks removed (EAHAD, grouped)": {"Accuracy": lad_e.iloc[5]["Accuracy"], "ROC-AUC": lad_e.iloc[5]["ROC-AUC"],
                                                    "Protocol": "+ variant-grouped split = notebook 06 baseline"},
}).T
summary.to_csv(f"{TAB}/leakage_summary.csv")
display(summary)
'''),
("md", r'''
## Conclusion

1. **Over-sampling leak (main cause).** Random over-sampling was applied before the train/test split. About half of
   the test rows — and almost every inhibitor test row — are copies of training rows, and the model scores 100 % on them.
2. **Shuffled-label proof.** The published protocol scores the same on **random** labels as on the real ones. A score
   that does not depend on the labels cannot be evidence of prediction.
3. **Identifier leak.** `HGVS cDNA` is unique per row; identifier columns alone reproduce a 90 %+ score.
4. **Label leak.** 43 % of CHAMP rows (and 5,102 of the 10,064 EAHAD rows) have no recorded outcome; setting them to
   "no inhibitor" invents about half of all negatives and inflates accuracy through the majority class.
5. With the leaks removed, the published method scores about **0.68 ROC-AUC on CHAMP and 0.70 on EAHAD** — the honest
   baseline used in notebook 06.

Tables: `results/tables/leakage_*.csv` · Figures: `results/figures/11–13_leakage_*.png`.
'''),
]

if __name__ == "__main__":
    build("05_literature_leakage_proof.ipynb", cells)
