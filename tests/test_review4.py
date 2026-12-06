"""Tests for the Review-3 follow-up work (run from the project root:  python -m pytest -q).

Models        - single models decide with their own predict(); the baseline over-samples training rows only
Leakage       - the published protocol leaks (it 'learns' random labels); the corrected protocol does not
All rows      - the 10,064-row loader keeps every row and marks which labels were invented
Explanations  - SHAP of a single model adds up to its prediction
Dashboard     - every model listed in models/app/registry.json loads and predicts
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.explain import ModelShap  # noqa: E402
from src.full_data import load_all_reports  # noqa: E402
from src.literature import (CHAMP_PATH, champ_label_status, corrected_protocol, load_champ,  # noqa: E402
                            published_protocol)
from src.models import (LiteratureBaseline, InhibitorModel, class_weights, default_metrics,  # noqa: E402
                        grouped_splits, make_model)
from src.pipeline import build_features, load_reports  # noqa: E402
from src.registry import APP_DIR, load_app_model, load_legacy, read_registry  # noqa: E402


@pytest.fixture(scope="module")
def data():
    df, _ = load_reports()
    num, cat = build_features(df)
    return df, num, cat, df["y"].astype(int).to_numpy()


@pytest.fixture(scope="module")
def small_split(data):
    df, num, cat, y = data
    _, _, tr, te = next(grouped_splits(y, df["variant_key"].to_numpy(), 1, 5))
    return tr[:1500], te[:400]


# ---------------------------------------------------------------- models
def test_class_weights():
    y = np.array([0, 0, 0, 0, 1])
    assert np.allclose(class_weights(y, 1.0), [1, 1, 1, 1, 4])
    assert np.allclose(class_weights(y, 0.5), [1, 1, 1, 1, 2])
    assert np.allclose(class_weights(y, 0.0), 1)


@pytest.mark.parametrize("name", ["Logistic regression", "LightGBM", "XGBoost"])
def test_single_model_predict_is_its_own_decision(data, small_split, name):
    df, num, cat, y = data
    tr, te = small_split
    m = InhibitorModel(name).fit(num.iloc[tr], cat.iloc[tr], y[tr])
    X = pd.concat([num, cat], axis=1).iloc[te]
    p, d = m.predict_proba(X), m.predict(X)
    assert p.shape == d.shape == (len(te),)
    assert set(np.unique(d)) <= {0, 1}
    assert np.all((d == (p >= 0.5)) | np.isclose(p, 0.5))  # no hidden threshold (exact ties may go either way)
    assert 0 < d.mean() < 0.6                               # class weights make the 0.5 decision usable


def test_unknown_model_name_rejected():
    with pytest.raises(KeyError):
        InhibitorModel("Neural magic")


def test_baseline_oversamples_training_rows_only(data, small_split):
    df, num, cat, y = data
    tr, te = small_split
    b = LiteratureBaseline(n_estimators=20).fit(num.iloc[tr], cat.iloc[tr], y[tr])
    assert b.prevalence_ == pytest.approx(y[tr].mean())     # prevalence recorded before over-sampling
    assert b.rf.n_features_in_ == 24                        # the 24 original inputs
    X = pd.concat([num, cat], axis=1).iloc[te]
    assert b.predict(X).shape == (len(te),)


def test_default_metrics_confusion_counts():
    m = default_metrics(np.array([0, 0, 1, 1]), np.array([.1, .6, .4, .9]), np.array([0, 1, 0, 1]))
    assert (m["TP"], m["FP"], m["TN"], m["FN"]) == (1, 1, 1, 1)
    assert m["Accuracy"] == 0.5 and m["ROC-AUC"] == 0.75


def test_grouped_splits_never_share_a_variant(data):
    df, _, _, y = data
    g = df["variant_key"].to_numpy()
    for _, _, tr, te in grouped_splits(y, g, 1, 5):
        assert not set(g[tr]) & set(g[te])


# ---------------------------------------------------------------- leakage
def _random_label_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"row_id": np.arange(n), "noise": rng.normal(size=n)})
    y = (rng.random(n) < 0.15).astype(int)                  # labels independent of X
    return X, y


def test_published_protocol_learns_random_labels():
    """Over-sampling before the split lets the forest 'predict' labels that carry no information."""
    X, y = _random_label_data()
    leaky = published_protocol(X, y, seed=0)
    assert leaky["inhibitor test rows identical to a training row"] > 0.9
    assert leaky["accuracy on copied test rows"] == 1.0
    assert leaky["Accuracy"] > 0.8                          # far above the 0.5 random labels allow on balanced data


def test_corrected_protocol_does_not():
    X, y = _random_label_data()
    fair = corrected_protocol(X, y, seed=0)
    assert fair["test rows identical to a training row"] == 0.0
    assert fair["ROC-AUC"] < 0.65                           # chance level on random labels


@pytest.mark.skipif(not CHAMP_PATH.exists(), reason="CHAMP file not present")
def test_champ_label_and_identifier_audit():
    champ = load_champ()
    assert len(champ) == 4038
    assert champ["HGVS cDNA"].is_unique                     # a row identifier, not a feature
    st = pd.Series(champ_label_status(champ)).value_counts()
    assert st["yes"] == 461 and st["unknown"] == 1742


# ---------------------------------------------------------------- all rows
def test_all_rows_loader_keeps_every_row():
    d = load_all_reports()
    assert len(d) == 10064
    assert int(d["y"].sum()) == 836
    assert int(d["y_recorded"].notna().sum()) == 4962       # the cleaned dataset is exactly the recorded rows
    assert (d.loc[d["label_status"] == "population", "y"] == 0).all()
    assert d["label_status"].value_counts()["population"] == 1289


# ---------------------------------------------------------------- explanations
@pytest.mark.parametrize("name", ["LightGBM", "Logistic regression"])
def test_model_shap_adds_up(data, small_split, name):
    df, num, cat, y = data
    tr, te = small_split
    m = InhibitorModel(name).fit(num.iloc[tr], cat.iloc[tr], y[tr])
    X = pd.concat([num, cat], axis=1)
    e = ModelShap(m, X.iloc[tr[:100]])(X.iloc[te[:5]])
    total = e.base_values + e.values.sum(1)
    p = m.predict_proba(X.iloc[te[:5]])
    if e.units == "log-odds":
        p = np.log(p / (1 - p))
    assert np.allclose(total, p, atol=1e-3)
    assert e.values.shape == (5, len(m.feature_names))


def test_baseline_shap_adds_up(data, small_split):
    df, num, cat, y = data
    tr, te = small_split
    m = LiteratureBaseline(n_estimators=20).fit(num.iloc[tr], cat.iloc[tr], y[tr])
    X = pd.concat([num, cat], axis=1)
    e = ModelShap(m, X.iloc[tr[:100]])(X.iloc[te[:5]])
    assert np.allclose(e.base_values + e.values.sum(1), m.predict_proba(X.iloc[te[:5]]), atol=1e-6)


# ---------------------------------------------------------------- dashboard models
REG = read_registry()


@pytest.mark.skipif(not REG.get("models"), reason="run notebook 06 to create models/app/")
def test_registry_has_final_and_baseline():
    roles = {e["role"] for e in REG["models"]}
    assert {"final", "baseline"} <= roles
    assert REG["final"] in {e["name"] for e in REG["models"]}


@pytest.mark.skipif(not REG.get("models"), reason="run notebook 06 to create models/app/")
@pytest.mark.parametrize("entry", REG.get("models", []), ids=lambda e: e["name"])
def test_every_dashboard_model_loads_and_predicts(data, entry):
    df, num, cat, y = data
    b = load_app_model(entry)
    X = pd.concat([num, cat], axis=1).iloc[:50]
    m = b["model"]
    p, d = m.predict_proba(X), m.predict(X)
    assert p.shape == d.shape == (50,)
    assert np.all((d == (p >= 0.5)) | np.isclose(p, 0.5))
    assert "cv_5x5_grouped" in b["meta"]


def test_legacy_model_uses_its_threshold(data):
    leg = load_legacy()
    if leg is None:
        pytest.skip("Review-3 model not present")
    df, num, cat, y = data
    X = pd.concat([num, cat], axis=1).iloc[:50]
    m = leg["model"]
    assert np.array_equal(m.predict(X), (m.predict_proba(X) >= m.threshold).astype(int))
