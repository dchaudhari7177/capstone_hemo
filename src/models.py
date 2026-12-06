"""Single models, the literature baseline and the evaluation protocol used after the Review-3 feedback (PW26_DN_03).

Review-3 feedback this module answers
-------------------------------------
1. "Implement the baseline model first, then compare." -> `LiteratureBaseline` re-implements the published method
   (Singh & Singh 2025: label-encoded inputs, random over-sampling, random forest, decision at probability 0.5).
   Here it is trained the leakage-free way (over-sampling inside the training data only) so it can be compared
   fairly; `src/literature.py` shows what the same method scores when it is run the published (leaky) way.
2. "The model should not depend on a tuned threshold." -> every `InhibitorModel` is trained with square-root class
   weights (one fixed setting for all models), so the class it predicts with its own
   `predict()` (probability >= 0.5) is the decision. No threshold is searched, stored or applied in this module.
3. "Ensembles of ensembles." -> Random forest, LightGBM, XGBoost and CatBoost are already ensembles of trees; the
   Review-3 model averaged all four. Each model here is one estimator on its own, and the final model is the single
   best one. `evaluate_cv` also records the average of the four, only to measure what averaging adds.
"""
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

from .pipeline import N_JOBS, features_v1

V1_NUM = ["cdna_position", "aa_position", "exon_intron_number", "log_n_bp", "hydropathy_change", "charge_change",
          "cys_gained", "cys_lost", "arg_lost", "ref_codon_has_cpg", "is_transition", "log_fviii_activity",
          "log_fviii_antigen"]
V1_CAT = ["mut_type", "effect", "domain", "location", "nt_change", "aa_ref", "severity", "crm_type",
          "fviii_activity_kind", "fviii_antigen_kind", "aa_alt_class"]

# ---------------------------------------------------------------- the single models
# name -> (factory, needs imputation + scaling). Settings are the ones notebook 02 used; the only change is that every
# model is fitted with class weights (see InhibitorModel.fit), which replaces the tuned decision threshold.
SINGLE_MODELS = {
    "Logistic regression": (lambda: LogisticRegression(C=0.1, max_iter=5000), True),
    "Random forest": (lambda: RandomForestClassifier(500, max_depth=12, min_samples_leaf=3, max_features=0.3,
                                                     n_jobs=N_JOBS, random_state=0), True),
    "Extra trees": (lambda: ExtraTreesClassifier(500, max_depth=14, min_samples_leaf=3, max_features=0.3,
                                                 n_jobs=N_JOBS, random_state=0), True),
    "LightGBM": (lambda: LGBMClassifier(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=20,
                                        subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5,
                                        verbose=-1, n_jobs=N_JOBS, random_state=0), False),
    "XGBoost": (lambda: XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, min_child_weight=3,
                                      subsample=0.8, colsample_bytree=0.5, reg_lambda=5, n_jobs=N_JOBS,
                                      random_state=0, verbosity=0), False),
    "CatBoost": (lambda: CatBoostClassifier(iterations=600, learning_rate=0.03, depth=6, verbose=0, random_seed=0,
                                            allow_writing_files=False, thread_count=N_JOBS), False),
}
TREE_MODELS = ["Random forest", "Extra trees", "LightGBM", "XGBoost", "CatBoost"]
REVIEW3_FOUR = ["LightGBM", "XGBoost", "CatBoost", "Random forest"]


def one_hot_encoder(num_cols, cat_cols, impute):
    nump = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()) if impute else "passthrough"
    return ColumnTransformer([("num", nump, list(num_cols)),
                              ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                                    sparse_output=False), list(cat_cols))])


WEIGHT_GRID = (0.5, 0.65, 0.8, 1.0)


def class_weights(y, power):
    """Weight of each inhibitor-positive row = (negatives / positives) ** power; negatives weigh 1.
    power 1 is fully 'balanced' (both classes count equally); power 0 is no weighting."""
    y = np.asarray(y).astype(int)
    return np.where(y == 1, ((y == 0).sum() / max((y == 1).sum(), 1)) ** power, 1.0)


class InhibitorModel:
    """One classifier behind its own encoder, trained with class weights.

    predict()       -> the model's own class decision (probability >= 0.5). No decision threshold is tuned.
    predict_proba() -> the model's score for 'inhibitor' (1-D). Class weighting shifts it upwards, so read it as a
                       risk score, not as the population frequency of inhibitors.

    weight_power is a training setting (see `class_weights`). The project uses 0.5 ("square-root" weighting) for every
    model, fixed in advance and never tuned on test rows: it sits between no weighting (the model almost never
    predicts 'inhibitor' at 17 % prevalence) and full balancing (it flags ~30 % of patients). Notebook 06 shows the
    whole range. weight_power="auto" instead picks it by an inner variant-grouped 3-fold CV on the training rows
    (best MCC of predict()).
    """

    def __init__(self, name, weight_power=0.5, grid=WEIGHT_GRID):
        if name not in SINGLE_MODELS:
            raise KeyError(f"unknown model {name!r}; choose from {list(SINGLE_MODELS)}")
        self.name, self.weight_power, self.grid = name, weight_power, tuple(grid)

    def _fit_once(self, X, y, power):
        make, impute = SINGLE_MODELS[self.name]
        pipe = make_pipeline(one_hot_encoder(self.num_cols, self.cat_cols, impute), make())
        pipe.fit(X, y, **{f"{pipe.steps[-1][0]}__sample_weight": class_weights(y, power)})
        return pipe

    def fit(self, num, cat, y, groups=None):
        self.num_cols, self.cat_cols = list(num.columns), list(cat.columns)
        X, y = pd.concat([num, cat], axis=1).reset_index(drop=True), np.asarray(y).astype(int)
        power = self.weight_power
        if power == "auto":
            g = np.asarray(groups) if groups is not None else np.arange(len(y))
            score = {w: [] for w in self.grid}
            for itr, ite in StratifiedGroupKFold(3, shuffle=True, random_state=11).split(X, y, g):
                for w in self.grid:
                    pred = self._fit_once(X.iloc[itr], y[itr], w).predict(X.iloc[ite])
                    score[w].append(matthews_corrcoef(y[ite], pred))
            self.inner_scores_ = {w: float(np.mean(v)) for w, v in score.items()}
            power = max(self.grid, key=lambda w: (round(self.inner_scores_[w], 4), -w))
        self.weight_power_ = float(power)
        self.pipe = self._fit_once(X, y, self.weight_power_)
        self.prevalence_ = float(y.mean())
        return self

    @property
    def feature_names(self):
        return self.num_cols + self.cat_cols

    def predict_proba(self, X):
        return self.pipe.predict_proba(X[self.feature_names])[:, 1]

    def predict(self, X):
        return self.pipe.predict(X[self.feature_names]).astype(int)


class LiteratureBaseline:
    """The published method (Singh & Singh 2025), run without its leakage.

    * inputs: the 24 'v1' fields, numeric gaps filled with -999 and categories label-encoded (as in the paper);
    * random over-sampling (ROS) of the minority class - applied to the TRAINING rows only;
    * random forest, 300 trees, default settings;
    * decision: the forest's own predict() at probability 0.5.
    `src/literature.py` runs the same method the published way (ROS before the split) to show the leak.
    """
    name = "Literature baseline (RF + ROS)"

    def __init__(self, n_estimators=300, seed=0):
        self.n_estimators, self.seed = n_estimators, seed

    def fit(self, num, cat, y, groups=None):
        self.num_cols = [c for c in V1_NUM if c in num.columns]
        self.cat_cols = [c for c in V1_CAT if c in cat.columns]
        X = self._encode(pd.concat([num, cat], axis=1), fit=True)
        y = np.asarray(y).astype(int)
        rng = np.random.default_rng(self.seed)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        idx = np.concatenate([neg, pos, rng.choice(pos, max(len(neg) - len(pos), 0), replace=True)])
        self.rf = RandomForestClassifier(self.n_estimators, n_jobs=N_JOBS, random_state=self.seed)
        self.rf.fit(X[idx], y[idx])
        self.prevalence_ = float(y.mean())
        return self

    def _encode(self, X, fit=False):
        num = X[self.num_cols].astype(float).fillna(-999).to_numpy()
        cat = X[self.cat_cols].astype(str)
        if fit:
            self.ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(cat)
        return np.hstack([num, self.ordinal.transform(cat)])

    @property
    def feature_names(self):
        return self.num_cols + self.cat_cols

    def transform(self, X):
        return self._encode(X[self.feature_names])

    def predict_proba(self, X):
        return self.rf.predict_proba(self.transform(X))[:, 1]

    def predict(self, X):
        return self.rf.predict(self.transform(X)).astype(int)


class MajorityClass:
    name = "Majority class"

    def fit(self, num, cat, y, groups=None):
        self.num_cols, self.cat_cols = list(num.columns), list(cat.columns)
        self.prevalence_ = float(np.mean(y))
        return self

    feature_names = InhibitorModel.feature_names

    def predict_proba(self, X):
        return np.full(len(X), self.prevalence_)

    def predict(self, X):
        return np.full(len(X), int(self.prevalence_ > 0.5))


def make_model(name):
    if name == "Majority class":
        return MajorityClass()
    if name == LiteratureBaseline.name:
        return LiteratureBaseline()
    return InhibitorModel(name)


ALL_MODEL_NAMES = ["Majority class", LiteratureBaseline.name, *SINGLE_MODELS]


# ---------------------------------------------------------------- metrics (decision = model's own predict())
def default_metrics(y_true, p, pred):
    y_true, pred = np.asarray(y_true).astype(int), np.asarray(pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) > 1
    return {"ROC-AUC": roc_auc_score(y_true, p) if both else np.nan,
            "PR-AUC": average_precision_score(y_true, p) if both else np.nan,
            "MCC": matthews_corrcoef(y_true, pred), "Balanced accuracy": balanced_accuracy_score(y_true, pred),
            "F1": f1_score(y_true, pred, zero_division=0), "Sensitivity": tp / (tp + fn) if tp + fn else np.nan,
            "Specificity": tn / (tn + fp) if tn + fp else np.nan, "Precision": tp / (tp + fp) if tp + fp else 0.0,
            "Accuracy": accuracy_score(y_true, pred), "Brier": brier_score_loss(y_true, p),
            "Predicted positive rate": pred.mean(), "Prevalence": y_true.mean(),
            "Majority-class accuracy": max(y_true.mean(), 1 - y_true.mean()),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}


HEADLINE = ["ROC-AUC", "PR-AUC", "MCC", "F1", "Balanced accuracy", "Sensitivity", "Specificity", "Precision",
            "Accuracy", "Brier", "Predicted positive rate"]


def grouped_splits(y, groups, repeats=5, folds=5):
    """The project's protocol: 5x5 StratifiedGroupKFold on variant groups (same seeds as notebook 02)."""
    for r in range(repeats):
        for k, (tr, te) in enumerate(StratifiedGroupKFold(folds, shuffle=True, random_state=r)
                                     .split(np.zeros(len(y)), y, groups)):
            yield r, k, tr, te


def evaluate_cv(names, num, cat, y, groups, repeats=5, folds=5, average_of=REVIEW3_FOUR, log=print):
    """Fit every named model on each training fold; score its own predict() on the test fold.

    Returns (per-fold metrics, out-of-fold probabilities of repeat 0 as {name: array}). If every model in
    `average_of` is evaluated, the mean of their probabilities is scored too ('Average of 4 (ensemble of
    ensembles)'), decided at 0.5 like the others, to show what averaging adds.
    """
    y = np.asarray(y).astype(int)
    X = pd.concat([num, cat], axis=1)
    rows, oof = [], {n: np.full(len(y), np.nan) for n in names}
    avg_name = "Average of 4 (ensemble of ensembles)"
    do_avg = average_of and all(a in names for a in average_of)
    if do_avg:
        oof[avg_name] = np.full(len(y), np.nan)
    t0 = time.time()
    for r, k, tr, te in grouped_splits(y, groups, repeats, folds):
        probs = {}
        for n in names:
            m = make_model(n).fit(num.iloc[tr], cat.iloc[tr], y[tr], groups=np.asarray(groups)[tr])
            if hasattr(m, "weight_power_"):
                rows_extra = {"weight_power": m.weight_power_}
            else:
                rows_extra = {}
            p, pred = m.predict_proba(X.iloc[te]), m.predict(X.iloc[te])
            probs[n] = p
            rows.append({"model": n, "repeat": r, "fold": k, **rows_extra, **default_metrics(y[te], p, pred)})
            if r == 0:
                oof[n][te] = p
        if do_avg:
            p = np.mean([probs[a] for a in average_of], axis=0)
            rows.append({"model": avg_name, "repeat": r, "fold": k, **default_metrics(y[te], p, (p >= 0.5).astype(int))})
            if r == 0:
                oof[avg_name][te] = p
        if log:
            log(f"repeat {r} fold {k} done ({(time.time() - t0) / 60:.1f} min)")
    return pd.DataFrame(rows), oof


def summarise(per_fold, cols=HEADLINE):
    g = per_fold.groupby("model", sort=False)[cols]
    return g.mean(), g.std()


def folds_won(per_fold, model, reference, metric):
    a = per_fold[per_fold["model"] == model].set_index(["repeat", "fold"])[metric]
    b = per_fold[per_fold["model"] == reference].set_index(["repeat", "fold"])[metric]
    d = (a - b).dropna()
    return int((d < 0).sum() if metric == "Brier" else (d > 0).sum()), len(d), float(d.mean())


def v1_view(b):
    """The literature baseline's 24 inputs (subset of the 51 used by the single models)."""
    return features_v1(b)
