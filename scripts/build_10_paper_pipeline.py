"""Builds and runs notebooks/10_base_paper_pipeline_on_our_data.ipynb (~15 min).

The full pipeline of the base paper (Singh & Singh 2025) - six classifiers, random over-sampling, label encoding and
grid search - applied to this project's EAHAD dataset: once exactly as published, once with the leaks fixed.
"""
from nbtools import SETUP, build

cells = [
("md", r'''
# 10 · The base paper's full pipeline on our dataset

**Project:** Explainable Inhibitor Risk Classification for Haemophilia A Using Fused Genomic–Clinical Data · **PW26_DN_03**

The guide asked us to take the **same pipeline as the base paper** (Singh & Singh 2025) and implement it on our dataset.
Notebook 06 already uses the paper's method as the baseline, but only its random forest. The paper's pipeline is
wider, so here it is in full:

| Step of the paper | Here |
|---|---|
| Label = 1 for "Yes", 0 for everything else | Part A: same. Part B: only recorded Yes / No |
| Label-encode every text column, including the variant name | Part A: same (HGVS cDNA name kept). Part B: variant name removed |
| Random over-sampling (ROS) of the minority class | Part A: on the whole dataset, before the split. Part B: training rows only |
| Random 80/20 split | Part A: same. Part B: 5 folds grouped by variant (same folds as notebook 06, repeat 0) |
| Six classifiers: random forest, XGBoost, CatBoost, LightGBM, gradient boosting, logistic regression | Same six in both parts |
| Grid search for each classifier | Same small grids in both parts (the paper's exact grids are not given), 3-fold inner CV |
| Decision at probability 0.5 | Same |

**Part A** shows what the paper's pipeline reports on our data, **Part A'** repeats it with randomly shuffled labels,
and **Part B** is the honest score of the same six classifiers, compared with the final CatBoost model.
'''),
("code", SETUP + r'''
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
from src.pipeline import N_JOBS, load_reports
from src.literature import eahad_reference_matrix, _ros, _copied, _score
from src.models import default_metrics, grouped_splits

MODELS = {
    "Random forest": (RandomForestClassifier(random_state=0, n_jobs=N_JOBS),
                      {"n_estimators": [100, 300], "max_depth": [None, 12]}),
    "XGBoost": (XGBClassifier(n_estimators=300, learning_rate=0.05, n_jobs=N_JOBS, random_state=0, verbosity=0),
                {"max_depth": [4, 6]}),
    "CatBoost": (CatBoostClassifier(iterations=300, learning_rate=0.05, verbose=0, random_seed=0,
                                    allow_writing_files=False, thread_count=N_JOBS), {"depth": [4, 6]}),
    "LightGBM": (LGBMClassifier(n_estimators=300, learning_rate=0.05, verbose=-1, n_jobs=N_JOBS, random_state=0),
                 {"num_leaves": [15, 31]}),
    "Gradient boosting": (GradientBoostingClassifier(random_state=0), {"n_estimators": [100, 200]}),
    "Logistic regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                            {"logisticregression__C": [0.1, 1.0]}),
}

def grid_fit(est, grid, X, y, splits, score):
    """Small grid search; `splits` = list of (train, test) index pairs on X, y; refit the best on all of X, y."""
    best, best_s = None, -np.inf
    for params in ParameterGrid(grid):
        s = np.mean([score(y[b], clone(est).set_params(**params).fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1])
                     for a, b in splits])
        if s > best_s:
            best, best_s = params, s
    return clone(est).set_params(**best).fit(X, y), best

eahad, _ = load_reports(keep_unknown=True)          # all 8,766 patient reports, unknown outcomes included
X_all, y_all, status = eahad_reference_matrix(eahad)
print(f"{len(X_all):,} reports | recorded yes {int((status == 'yes').sum())}, no {int((status == 'no').sum())}, "
      f"unknown {int((status == 'unknown').sum())} | {X_all.shape[1]} label-encoded inputs (incl. HGVS name code)")
'''),
("md", r'''
## Part A · The paper's pipeline exactly as published, on our data

Unknown outcomes become "no", the variant name stays in as a label-encoded column, ROS runs on all rows, then the 80/20
split. Grid search scores accuracy on 3 folds of the (over-sampled) training part, as a standard `GridSearchCV` would.
'''),
("code", r'''
def published(shuffle=False, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y_all).copy()
    if shuffle:
        y = rng.permutation(y)
    Xr, yr = _ros(X_all, y, rng)
    tr, te = train_test_split(np.arange(len(yr)), test_size=0.2, stratify=yr, random_state=seed)
    Xtr, ytr, Xte, yte = Xr.iloc[tr].reset_index(drop=True), yr[tr], Xr.iloc[te], yr[te]
    copied = _copied(Xtr, Xte)
    inner = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(Xtr, ytr))
    acc = lambda yt, p: accuracy_score(yt, p >= 0.5)
    rows = {}
    for name, (est, grid) in MODELS.items():
        t = time.time()
        m, best = grid_fit(est, grid, Xtr, ytr, inner, acc)
        rows[name] = {**_score(yte, m.predict_proba(Xte)[:, 1], copied), "best params": str(best)}
        print(f"  {name:20s} acc {rows[name]['Accuracy']:.3f}  ({time.time() - t:.0f} s, {best})")
    return pd.DataFrame(rows).T

print("A: published pipeline, real labels"); pubA = published()
print("A': published pipeline, RANDOMLY SHUFFLED labels"); pubS = published(shuffle=True)
cols = ["Accuracy", "ROC-AUC", "F1", "MCC", "Majority-class accuracy", "test rows identical to a training row",
        "inhibitor test rows identical to a training row"]
pubA.to_csv(f"{TAB}/paper_pipeline_published_eahad.csv"); pubS.to_csv(f"{TAB}/paper_pipeline_shuffled_eahad.csv")
display(pubA[cols].astype(float).round(3)); display(pubS[cols].astype(float).round(3))
'''),
("md", r'''
About two thirds of the test rows are copies of training rows made by the over-sampling, and almost every inhibitor
test row is one. The flexible classifiers exploit this: the random forest scores ~94 % and still ~92 % with random
labels, where there is nothing to learn. Logistic regression cannot memorise individual rows, so it scores far lower
and falls close to 50 % on random labels. The more a classifier can memorise, the more the published protocol
inflates it; the gap between real and random labels is the only part that reflects learning.

## Part B · The same pipeline with the leaks fixed

Only recorded outcomes; no variant name; split first (5 folds grouped by variant, the folds of notebook 06 repeat 0);
ROS on the training rows only; grid search on 3 inner folds of the training rows (grouped by variant, ROS inside each
inner training part). Inner folds score **ROC-AUC**: once the copies are gone, accuracy on 17 % prevalence would
simply reward the settings that predict "no" most often. Decision at 0.5, as in the paper.
'''),
("code", r'''
known = (status != "unknown").to_numpy()
Xk = X_all[known].drop(columns=["hgvs_cdna_code"]).reset_index(drop=True)
yk = (status[known] == "yes").astype(int).to_numpy()
gk = eahad["variant_key"].to_numpy()[known]
rec, _ = load_reports()
assert len(yk) == len(rec) and (yk == rec["y"].to_numpy()).all() and (gk == rec["variant_key"].to_numpy()).all()

def ros_splits(X, y, g, seed):
    """Inner grouped folds with ROS applied to each inner training part only -> (X_ros, y_ros, splits)."""
    rng = np.random.default_rng(seed)
    Xs, ys, splits, off = [], [], [], 0
    for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(X, y, g):
        Xa, ya = _ros(X.iloc[a], y[a], rng)
        Xs += [Xa, X.iloc[b]]; ys += [ya, y[b]]
        splits.append((np.arange(off, off + len(ya)), np.arange(off + len(ya), off + len(ya) + len(b))))
        off += len(ya) + len(b)
    return pd.concat(Xs).reset_index(drop=True), np.concatenate(ys), splits

rows = []
t0 = time.time()
for r, k, tr, te in grouped_splits(yk, gk, repeats=1):
    Xi, yi, inner = ros_splits(Xk.iloc[tr].reset_index(drop=True), yk[tr], gk[tr], seed=k)
    Xtr, ytr = _ros(Xk.iloc[tr], yk[tr], np.random.default_rng(k))
    for name, (est, grid) in MODELS.items():
        best_s, best = -np.inf, None
        for params in ParameterGrid(grid):
            s = np.mean([roc_auc_score(yi[b], clone(est).set_params(**params).fit(Xi.iloc[a], yi[a]).predict_proba(Xi.iloc[b])[:, 1])
                         for a, b in inner])
            if s > best_s:
                best_s, best = s, params
        m = clone(est).set_params(**best).fit(Xtr, ytr)
        p = m.predict_proba(Xk.iloc[te])[:, 1]
        rows.append({"model": f"Paper pipeline: {name}", "repeat": r, "fold": k, "best params": str(best),
                     **default_metrics(yk[te], p, (p >= 0.5).astype(int))})
    print(f"fold {k} done ({(time.time() - t0) / 60:.1f} min)")
pfB = pd.DataFrame(rows)
pfB.to_csv(f"{TAB}/paper_pipeline_corrected_per_fold.csv", index=False)
'''),
("code", r'''
ours = pd.read_csv(f"{TAB}/review4_per_fold.csv")
ours = ours[(ours.repeat == 0) & ours.model.isin(["Literature baseline (RF + ROS)", "CatBoost"])]
ours = ours.replace({"model": {"Literature baseline (RF + ROS)": "Baseline of notebook 06 (paper's RF, leak-free)",
                               "CatBoost": "Final model: class-weighted CatBoost (ours)"}})
both = pd.concat([pfB, ours], ignore_index=True)
show = ["ROC-AUC", "PR-AUC", "MCC", "F1", "Balanced accuracy", "Sensitivity", "Specificity", "Accuracy"]
corr = both.groupby("model", sort=False)[show].mean()
corr.to_csv(f"{TAB}/paper_pipeline_corrected_eahad.csv")
display(corr.round(3))
fin = both[both.model.str.startswith("Final")].set_index("fold")
wins = {m: f"{int((fin['ROC-AUC'] > d.set_index('fold')['ROC-AUC']).sum())}/5 AUC, "
           f"{int((fin['MCC'] > d.set_index('fold')['MCC']).sum())}/5 MCC"
        for m, d in both.groupby("model") if m.startswith("Paper")}
pd.Series(wins, name="folds where the final CatBoost is better").to_csv(f"{TAB}/paper_pipeline_final_wins.csv")
display(pd.Series(wins, name="folds where the final CatBoost is better").to_frame())
'''),
("code", r'''
names = list(MODELS)
fig, ax = plt.subplots(1, 2, figsize=(16, 5))
xx = np.arange(len(names)); w = 0.27
ax[0].bar(xx - w, pubA.loc[names, "Accuracy"].astype(float), w, label="A: published pipeline", color="#7f8c8d")
ax[0].bar(xx, pubS.loc[names, "Accuracy"].astype(float), w, label="A': same, RANDOM labels", color="#c0392b")
ax[0].bar(xx + w, corr.loc[[f"Paper pipeline: {n}" for n in names], "Accuracy"], w, label="B: leaks fixed", color="#2e86c1")
ax[0].axhline(0.5, color="k", ls=":", lw=1); ax[0].text(-0.45, 0.455, "random labels should score 0.5 (dotted)", ha="left", fontsize=8)
ax[0].set_xticks(xx, names, rotation=20); ax[0].set_ylim(0.4, 1.02); ax[0].set_ylabel("test accuracy")
ax[0].set_title("Base paper's six classifiers on our EAHAD data"); ax[0].legend(fontsize=8, loc="upper right")
order = [f"Paper pipeline: {n}" for n in names] + ["Baseline of notebook 06 (paper's RF, leak-free)",
                                                   "Final model: class-weighted CatBoost (ours)"]
vals = corr.loc[order, "ROC-AUC"]
cols = ["#2e86c1"] * len(names) + ["#95a5a6", "#27ae60"]
ax[1].barh(range(len(order))[::-1], vals.values, color=cols)
for i, v in enumerate(vals.values):
    ax[1].text(v + 0.003, len(order) - 1 - i, f"{v:.3f}", va="center", fontsize=8)
ax[1].set_yticks(range(len(order))[::-1], [o.replace("Paper pipeline: ", "paper: ") for o in order], fontsize=8)
ax[1].set_xlim(0.6, 0.82); ax[1].set_xlabel("ROC-AUC, 5 variant-grouped folds")
ax[1].set_title("Leak-free: the paper's classifiers against our final model")
plt.tight_layout(); plt.savefig(f"{FIG}/22_paper_pipeline_eahad.png", dpi=150, bbox_inches="tight"); plt.show()
'''),
("md", r'''
## Summary

* Run exactly as published, the base paper's pipeline gives paper-level accuracy on our data for the flexible
  classifiers (random forest ~94 %) and nearly the same with random labels. The leakage is in the pipeline, not in
  one dataset.
* With the leaks fixed and grid search, the paper's six classifiers reach ROC-AUC 0.74–0.76, a little above the
  single-forest baseline of notebook 06. Our final class-weighted CatBoost (51 engineered inputs, no over-sampling)
  is ahead of all six on ROC-AUC, PR-AUC, MCC, specificity and accuracy on the same folds. On F1 some of the paper's
  classifiers are level with it, because over-sampling to a 50/50 balance makes them flag many more patients
  (higher sensitivity, lower specificity).
'''),
]

if __name__ == "__main__":
    build("10_base_paper_pipeline_on_our_data.ipynb", cells)
