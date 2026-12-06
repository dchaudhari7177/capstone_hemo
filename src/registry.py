"""The models the dashboard can switch between (written by notebooks 06 and 07, read by app/app.py).

models/app/registry.json lists them; each <slug>.joblib holds {"model", "background", "meta"}.
The Review-3 ensemble (models/final_inhibitor_ensemble.joblib, decided at its tuned threshold) is added as a legacy entry.
"""
import json
import re

import joblib

from .pipeline import PROJECT_ROOT

APP_DIR = PROJECT_ROOT / "models" / "app"
LEGACY_PATH = PROJECT_ROOT / "models" / "final_inhibitor_ensemble.joblib"
LEGACY_NAME = "Review-3 model (average of 4 + threshold 0.258)"


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def save_app_model(model, background, meta, directory=APP_DIR):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{slug(meta['name'])}.joblib"
    joblib.dump({"model": model, "background": background[list(model.feature_names)], "meta": meta}, path, compress=3)
    return path


def read_registry(directory=APP_DIR):
    path = directory / "registry.json"
    return json.loads(path.read_text()) if path.exists() else {"models": []}


class ThresholdModel:
    """Wraps the Review-3 ensemble so it answers predict() the way it was used at Review 3 (p >= tuned threshold)."""

    def __init__(self, bundle):
        self.inner, self.threshold = bundle["model"], float(bundle["threshold"])
        self.num_cols, self.cat_cols = self.inner.num_cols, self.inner.cat_cols
        self.feature_names = self.inner.feature_names

    def predict_proba(self, X):
        return self.inner.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X) >= self.threshold).astype(int)


def load_app_model(entry, directory=APP_DIR):
    """{'model', 'background', 'meta', 'explainer'} for one registry entry (explainer built lazily by the caller)."""
    return joblib.load(directory / entry["file"])


def load_legacy():
    if not LEGACY_PATH.exists():
        return None
    b = joblib.load(LEGACY_PATH)
    return {"model": ThresholdModel(b), "background": b["background"], "bundle": b,
            "meta": {"name": LEGACY_NAME, "role": "legacy",
                     "description": "The model shown at Review 3: mean probability of LightGBM, XGBoost, CatBoost and "
                                    "random forest (no class weights), flagged when the mean is >= 0.258.",
                     "trained_on": "4,962 reports with a recorded outcome", "prevalence": float(b["prevalence"]),
                     "decision": f"probability >= tuned threshold {float(b['threshold']):.3f}",
                     "cv_5x5_grouped": {"ROC-AUC": 0.768, "PR-AUC": 0.457, "MCC": 0.337, "F1": 0.452,
                                        "Balanced accuracy": 0.687}}}


def model_choices(directory=APP_DIR):
    """Ordered display names: final, baseline, the other single models, the all-rows model, then the legacy model."""
    reg = read_registry(directory)
    order = {"final": 0, "baseline": 1, "comparison": 2, "all_rows": 3}
    entries = sorted(reg.get("models", []), key=lambda e: order.get(e["role"], 9))
    return reg, entries


def as_probability_note(meta):
    p = meta.get("class_weight_power")
    if p is None or meta.get("role") == "legacy":
        return ""
    return ("Trained with class weights, so the score is shifted upwards and is not the population frequency of "
            "inhibitors; it is the model's own risk score and decision.")


__all__ = ["APP_DIR", "LEGACY_NAME", "ThresholdModel", "as_probability_note", "load_app_model", "load_legacy",
           "model_choices", "read_registry", "save_app_model", "slug"]
