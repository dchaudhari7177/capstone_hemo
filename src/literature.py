"""Proof that the earlier published results (Singh & Singh 2025, accuracy 97.37 %) come from data leakage.

The published pipeline, as described in the paper and reproduced here step by step:
  1. 'History of Inhibitor' -> 1 for "Yes", 0 for everything else ("Not reported" and blanks become "no inhibitor");
  2. every remaining text column is label-encoded, including near-unique identifiers (HGVS cDNA, genomic coordinate,
     protein notation);
  3. Random Over-Sampling (ROS) duplicates minority rows on the WHOLE dataset;
  4. only then a random 80/20 split, and a random forest decided at probability 0.5.

Each experiment below changes ONE of these steps, so the effect of every leak is measured, not argued:
  * duplicates - ROS before the split copies the same row into training and test; we count test rows identical to a
    training row and score the copied and the genuinely new test rows separately (once identifiers are removed,
    distinct variants can also share identical inputs - that is not a copy, but it is counted the same way);
  * shuffled labels - the labels are randomly permuted before step 3. Nothing can be learnt from random labels, so a
    fair protocol must score ~50 % on balanced data; anything above that is memorised copies;
  * identifiers only - a model given ONLY the identifier columns (no biology at all);
  * unknown = no - how many "no inhibitor" labels were invented, and how that moves prevalence and accuracy.

Used by notebook 05 on two datasets: CDC CHAMP (the dataset the paper used) and EAHAD/HADB (this project's data).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

from .pipeline import N_JOBS, PROJECT_ROOT

CHAMP_PATH = PROJECT_ROOT / "data" / "raw" / "champ" / "CHAMP-Variant-List-2022.xlsx"
CHAMP_TARGET = "History of Inhibitor"
CHAMP_IDENTIFIERS = ["HGVS cDNA", "hg19 Coordinates", "HGVS Protein", "Mature Protein", "Codon"]
CHAMP_DROP = ["comment", "reference", "year", "newly added", "unnamed"]


def load_champ(path=CHAMP_PATH):
    """CDC CHAMP 2022 variant list (one row per F8 variant). Only the 12 empty footer rows are dropped."""
    df = pd.read_excel(path, sheet_name="CHAMP Variant List")
    df = df[df["HGVS cDNA"].notna()].reset_index(drop=True)
    df.columns = [" ".join(str(c).split()) for c in df.columns]
    return df


def champ_label_status(df):
    """'yes' / 'no' / 'unknown' (Not reported or blank) from the raw History of Inhibitor column."""
    s = df[CHAMP_TARGET].astype(str).str.strip().str.lower()
    return np.select([s == "yes", s == "no"], ["yes", "no"], "unknown")


def champ_reference_matrix(df, keep_identifiers=True):
    """Steps 1-2 of the published pipeline: unknown -> 0, label-encode every text column."""
    status = champ_label_status(df)
    y = (status == "yes").astype(int)
    drop = [c for c in df.columns if any(p in c.lower() for p in CHAMP_DROP) or c == CHAMP_TARGET]
    if not keep_identifiers:
        drop += [c for c in df.columns if c in CHAMP_IDENTIFIERS]
    X = df.drop(columns=drop).fillna("Unknown")
    for c in X.columns:
        X[c] = LabelEncoder().fit_transform(X[c].astype(str))
    return X.reset_index(drop=True).astype(float), pd.Series(y), pd.Series(status)


def eahad_reference_matrix(df):
    """The same published preprocessing applied to EAHAD reports (all rows kept, unknown -> 0)."""
    from .pipeline import base_columns, features_v1
    b = base_columns(df)
    num, cat = features_v1(b)
    X = pd.concat([num.fillna(-999), cat.apply(lambda s: s.astype("category").cat.codes)], axis=1)
    X["hgvs_cdna_code"] = df["mut_syn"].astype("category").cat.codes.values
    status = np.where(df["y"] == 1, "yes", np.where(df["y"] == 0, "no", "unknown"))
    return X.reset_index(drop=True).astype(float), pd.Series((status == "yes").astype(int)), pd.Series(status)


# ---------------------------------------------------------------- the protocols
def _ros(X, y, rng):
    y = np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    idx = np.concatenate([neg, pos, rng.choice(pos, max(len(neg) - len(pos), 0), replace=True)])
    return X.iloc[idx].reset_index(drop=True), y[idx]


def _rf(seed):
    return RandomForestClassifier(n_estimators=100, n_jobs=N_JOBS, random_state=seed)   # library defaults


def _score(y_te, p, copied=None):
    pred = (p >= 0.5).astype(int)
    out = {"Accuracy": accuracy_score(y_te, pred), "ROC-AUC": roc_auc_score(y_te, p) if len(set(y_te)) > 1 else np.nan,
           "F1": f1_score(y_te, pred, zero_division=0), "MCC": matthews_corrcoef(y_te, pred),
           "Majority-class accuracy": max(np.mean(y_te), 1 - np.mean(y_te)), "test rows": len(y_te),
           "test prevalence": float(np.mean(y_te))}
    if copied is not None:
        out["test rows identical to a training row"] = float(np.mean(copied))
        pos = np.asarray(y_te) == 1
        out["inhibitor test rows identical to a training row"] = float(np.mean(copied[pos])) if pos.any() else np.nan
        out["accuracy on copied test rows"] = accuracy_score(y_te[copied], pred[copied]) if copied.any() else np.nan
        out["accuracy on new test rows"] = accuracy_score(y_te[~copied], pred[~copied]) if (~copied).any() else np.nan
    return out


def _copied(X_tr, X_te):
    seen = set(map(tuple, np.asarray(X_tr)))
    return np.array([tuple(r) in seen for r in np.asarray(X_te)])


def published_protocol(X, y, seed=0, shuffle_labels=False):
    """ROS on the whole dataset, THEN a random stratified 80/20 split (the published order)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).copy()
    if shuffle_labels:
        y = rng.permutation(y)
    Xr, yr = _ros(X, y, rng)
    tr, te = train_test_split(np.arange(len(yr)), test_size=0.2, stratify=yr, random_state=seed)
    m = _rf(seed).fit(Xr.iloc[tr], yr[tr])
    return _score(yr[te], m.predict_proba(Xr.iloc[te])[:, 1], _copied(Xr.iloc[tr], Xr.iloc[te]))


def corrected_protocol(X, y, seed=0, shuffle_labels=False, groups=None):
    """Split FIRST (optionally grouped), then ROS on the training rows only."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).copy()
    if shuffle_labels:
        y = rng.permutation(y)
    if groups is None:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
    else:
        from sklearn.model_selection import StratifiedGroupKFold
        tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups))
    Xtr, ytr = _ros(X.iloc[tr], y[tr], rng)
    m = _rf(seed).fit(Xtr, ytr)
    return _score(y[te], m.predict_proba(X.iloc[te])[:, 1], _copied(Xtr, X.iloc[te]))


def repeat(fn, *args, seeds=range(5), **kw):
    """Mean over seeds of one protocol (each seed: a different over-sample and a different split)."""
    return pd.DataFrame([fn(*args, seed=s, **kw) for s in seeds]).mean()


def leakage_ladder(X, y, status, X_noid, groups=None, seeds=range(5)):
    """Remove one leak at a time. Rows: A (published) ... E (this project's protocol)."""
    known = (status != "unknown").to_numpy()
    y_known = (status[known] == "yes").astype(int).to_numpy()
    rows = {
        "A. Published protocol: unknown = no, identifiers, ROS before split": repeat(published_protocol, X, y, seeds=seeds),
        "A'. Same as A with RANDOMLY SHUFFLED labels": repeat(published_protocol, X, y, seeds=seeds, shuffle_labels=True),
        "B. = A, but ROS after the split (training rows only)": repeat(corrected_protocol, X, y, seeds=seeds),
        "C. = B, identifier columns removed": repeat(corrected_protocol, X_noid, y, seeds=seeds),
        "D. = C, unknown outcomes removed instead of set to 'no'":
            repeat(corrected_protocol, X_noid[known].reset_index(drop=True), y_known, seeds=seeds),
    }
    if groups is not None:
        rows["E. = D, variant-grouped split (this project's protocol)"] = repeat(
            corrected_protocol, X_noid[known].reset_index(drop=True), y_known, seeds=seeds,
            groups=np.asarray(groups)[known])
    return pd.DataFrame(rows).T


def identifiers_only(X, y, id_cols, seeds=range(5)):
    """Published protocol fed ONLY identifier columns - no biology at all."""
    return repeat(published_protocol, X[id_cols], y, seeds=seeds)


def five_fold_published(X, y, seed=0):
    """Variant of the published protocol with 5-fold CV after ROS (also used in the literature)."""
    rng = np.random.default_rng(seed)
    Xr, yr = _ros(X, np.asarray(y), rng)
    out = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xr, yr):
        m = _rf(seed).fit(Xr.iloc[tr], yr[tr])
        out.append(_score(yr[te], m.predict_proba(Xr.iloc[te])[:, 1], _copied(Xr.iloc[tr], Xr.iloc[te])))
    return pd.DataFrame(out).mean()


def label_audit(status, name):
    s = pd.Series(status)
    n, yes, no, unk = len(s), int((s == "yes").sum()), int((s == "no").sum()), int((s == "unknown").sum())
    return {"dataset": name, "rows": n, "recorded yes": yes, "recorded no": no, "outcome not recorded": unk,
            "share not recorded": unk / n,
            "prevalence if unknown = no (published)": yes / n,
            "prevalence on recorded outcomes": yes / (yes + no),
            "'no' labels invented by unknown = no": unk,
            "share of all 'no' labels that are invented": unk / (no + unk),
            "majority-class accuracy, unknown = no": 1 - yes / n,
            "majority-class accuracy, recorded only": 1 - yes / (yes + no)}
