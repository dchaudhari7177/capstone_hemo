"""FVIII inhibitor risk explorer - demo application for PW26_DN_03.

Run from the project root:   streamlit run app/app.py
The sidebar chooses the model: the final single model, the literature baseline, every other single model, the model
trained on all 10,064 rows, or the Review-3 ensemble (models written by notebooks 06 and 07, see src/registry.py).
Research decision-support prototype - not a clinical tool.
"""
import os
import sys
from pathlib import Path

os.environ["TQDM_DISABLE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.explain import EnsembleShap, LimeView, ModelShap, row_explanation
from src.pipeline import base_columns, build_features, load_reports
from src.registry import (LEGACY_NAME, as_probability_note, load_app_model, load_legacy, model_choices)

st.set_page_config(page_title="FVIII Inhibitor Risk Explorer", page_icon="🩸", layout="wide")

FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
EDITABLE = [  # (raw column, label, kind)
    ("mut_effect", "Variant effect", "choice"), ("mut_type", "Variant type", "choice"),
    ("d_id", "Protein domain", "choice"), ("location", "Location", "choice"),
    ("cli_phe", "Clinical severity", "choice"), ("clotting", "FVIII activity (%) e.g. <1, 3, 5 to 10", "text"),
    ("antigen", "FVIII antigen (%)", "text"), ("type", "CRM type (I / II)", "text"),
    ("e_i_numb", "Exon number", "text"), ("aa_numb", "Amino-acid position", "text"),
    ("nuc_numb", "cDNA position", "text"), ("ntchange", "Nucleotide change (e.g. C>T)", "text"),
    ("aa_first", "Reference amino acid (e.g. Arg)", "text"), ("aa_last", "New amino acid (e.g. Cys, Ter)", "text"),
    ("n_bp", "Length of variant (bp)", "text"),
]
CV_SHOWN = ["ROC-AUC", "PR-AUC", "MCC", "F1", "Balanced accuracy", "Accuracy"]


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading data ...")
def load_data():
    df, flow = load_reports()
    num, cat = build_features(df)
    X = pd.concat([num, cat], axis=1)
    return df, flow, X, base_columns(df)


@st.cache_resource(show_spinner=False)
def load_catalogue():
    """{display name: registry entry or 'legacy'} in menu order, and the final model's name."""
    reg, entries = model_choices()
    cat = {}
    for e in entries:
        label = {"final": f"★ {e['name']} — final model", "baseline": f"{e['name']} — baseline",
                 "all_rows": e["name"]}.get(e["role"], e["name"])
        cat[label] = e
    if load_legacy() is not None:
        cat[LEGACY_NAME + " — Review 3"] = "legacy"
    return cat, reg.get("final")


@st.cache_resource(show_spinner="Loading the selected model and its explainers ...")
def load_model(label):
    entry = CATALOGUE[label]
    if entry == "legacy":
        b = load_legacy()
        model, bg, meta = b["model"], b["background"], b["meta"]
        explainer = EnsembleShap(b["bundle"]["model"], bg)
        units = "probability"
    else:
        b = load_app_model(entry)
        model, bg, meta = b["model"], b["background"], b["meta"]
        explainer = ModelShap(model, bg)
        units = explainer.units
    lime_view = LimeView(model, X_ALL[model.feature_names], X_ALL[model.feature_names])
    return model, meta, explainer, units, lime_view


@st.cache_data(show_spinner="Computing global SHAP importance for this model (first time only) ...")
def global_importance(label, n=200):
    model, meta, explainer, units, _ = load_model(label)
    rows = X_ALL.sample(n, random_state=1)
    exp = explainer(rows)
    imp = pd.Series(np.abs(exp.values).mean(0), index=exp.feature_names).sort_values(ascending=False)
    return imp, units


@st.cache_data(show_spinner=False)
def table(name):
    p = TAB / name
    return pd.read_csv(p) if p.exists() else None


def show_fig(name, caption=None):
    p = FIG / name
    if p.exists():
        st.image(str(p), width="stretch", caption=caption)
    else:
        st.info(f"{name} not found — run the notebooks in notebooks/ first.")


df, flow, X_ALL, BASE = load_data()
CATALOGUE, FINAL_NAME = load_catalogue()
if not CATALOGUE:
    st.error("No models found. Run notebooks/06_baseline_and_model_comparison.ipynb to create models/app/.")
    st.stop()
LABELS = list(CATALOGUE)


@st.cache_resource(show_spinner=False)
def reference_scores():
    """Scores of the final model on all reports, only to pick stable example patients."""
    m = load_model(LABELS[0])[0]
    return m.predict_proba(X_ALL[m.feature_names])


P_REF = reference_scores()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### PW26_DN_03")
    st.markdown("**Explainable Inhibitor Risk Classification for Haemophilia A Using Fused Genomic–Clinical Data**")
    st.caption("PES University · Dept. of CSE · Capstone Phase 3")
    st.divider()
    choice_label = st.selectbox("**Choose the model**", LABELS, index=0,
                                help="Every model is trained on the same data and evaluated with the same "
                                     "variant-grouped 5×5 cross-validation.")
    model, META, EXPLAINER, UNITS, LIME = load_model(choice_label)
    st.markdown(META.get("description", ""))
    st.markdown(f"**Trained on:** {META.get('trained_on', '')}")
    st.markdown(f"**Decision:** {META.get('decision', '')}")
    cv = META.get("cv_5x5_grouped", {})
    if cv:
        st.markdown("**Cross-validated scores (unseen variants)**" + (f" — {META['cv_note']}" if META.get("cv_note") else ""))
        st.dataframe(pd.DataFrame({"metric": [k for k in CV_SHOWN if k in cv],
                                   "value": [round(cv[k], 3) for k in CV_SHOWN if k in cv]}),
                     hide_index=True, width="stretch")
    st.divider()
    st.caption("Research prototype for decision support. Inhibitor risk also depends on treatment exposure, product "
               "type and immune genetics, which no model here sees.")

st.title("FVIII Inhibitor Risk Explorer")
st.caption(f"Model in use: **{choice_label}** · predicts whether a person with haemophilia A develops FVIII inhibitors "
           "from their F8 variant and baseline clinical data, and explains the prediction with SHAP and LIME.")

tab_pred, tab_cmp, tab_leak, tab_all, tab_global, tab_data = st.tabs(
    ["1 · Predict and explain", "2 · Baseline vs models", "3 · Leakage in earlier research",
     "4 · All 10,064 rows", "5 · What the model learnt", "6 · Data and pipeline"])

# ---------------------------------------------------------------- tab 1
with tab_pred:
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        st.subheader("Patient")
        b = BASE
        def pick(mask, highest=True):
            idx = np.where(mask.to_numpy())[0]
            return int(idx[np.argmax(P_REF[idx])] if highest else idx[np.argmin(P_REF[idx])])
        examples = {
            "Large deletion · severe · FVIII <1 %": pick((b["effect"] == "large_deletion") & (b["severity"] == "severe") & (df["y"] == 1)),
            "Nonsense · severe": pick((b["effect"] == "nonsense") & (b["severity"] == "severe")),
            "Missense · mild": pick((b["effect"] == "missense") & (b["severity"] == "mild") & (df["y"] == 0), highest=False),
            "Missense · severe · C2 domain": pick((b["effect"] == "missense") & (b["severity"] == "severe") & (b["domain"] == "c2")),
        }
        choice = st.selectbox("Start from an example report", list(examples) + ["Pick any report by row number"])
        if choice == "Pick any report by row number":
            idx = int(st.number_input(f"Row number (0 – {len(df) - 1})", 0, len(df) - 1, 0))
        else:
            idx = int(examples[choice])
        base = df.iloc[idx]
        st.caption(f"Report {idx}: {base['mut_syn'] or 'variant name not given'} · recorded outcome: "
                   f"**{'inhibitor' if base['y'] == 1 else 'no inhibitor'}** (the model never sees this)")
        with st.form("patient"):
            st.markdown("Edit any value, then press **Predict**.")
            values = {}
            c1, c2 = st.columns(2)
            for i, (col, label, kind) in enumerate(EDITABLE):
                box = c1 if i % 2 == 0 else c2
                current = str(base[col]).strip() if pd.notna(base[col]) else ""
                if kind == "choice":
                    opts = sorted(set(df[col].dropna().astype(str).str.strip()) - {""})
                    values[col] = box.selectbox(label, opts, index=opts.index(current) if current in opts else 0, key=f"{col}_{idx}")
                else:
                    values[col] = box.text_input(label, current, key=f"{col}_{idx}")
            st.form_submit_button("Predict", type="primary", width="stretch")

    with right:
        record = base.drop(labels=["y"]).copy()
        for col, v in values.items():
            record[col] = v
        raw = pd.DataFrame([record])
        num1, cat1 = build_features(raw)
        Xi = pd.concat([num1, cat1], axis=1)
        p = float(model.predict_proba(Xi)[0])
        flagged = bool(model.predict(Xi)[0] == 1)
        cut = getattr(model, "threshold", 0.5)
        st.subheader("Prediction")
        m1, m2, m3 = st.columns(3)
        m1.metric("Model risk score", f"{p:.1%}")
        m2.metric("Decision", "High risk" if flagged else "Low risk",
                  help="The model's own predict()" if META.get("role") != "legacy" else f"probability ≥ {cut:.3f}")
        m3.metric("Cohort prevalence", f"{df['y'].mean():.1%}")
        (st.error if flagged else st.success)(
            f"{'Flagged for closer monitoring' if flagged else 'Not flagged'} by {META.get('name', choice_label)}.")
        note = as_probability_note(META)
        if note:
            st.caption(note)
        fig, ax = plt.subplots(figsize=(7, 0.9))
        ax.barh([0], [1], color="#eeeeee"); ax.barh([0], [p], color="#c0392b" if flagged else "#2e86c1")
        ax.axvline(cut, color="k", ls="--", lw=1)
        ax.text(cut, 0.55, f" decision boundary {cut:.2f}" + (" (tuned threshold)" if META.get("role") == "legacy" else ""),
                fontsize=8)
        ax.set(xlim=(0, 1), yticks=[]); ax.set_xticks([0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"])
        for s in ax.spines.values():
            s.set_visible(False)
        st.pyplot(fig, width="stretch"); plt.close(fig)

        st.subheader("Why — SHAP (contribution of each input)")
        exp = EXPLAINER(Xi)
        shap.plots.waterfall(row_explanation(exp, 0), max_display=10, show=False)
        fig = plt.gcf(); fig.set_size_inches(7, 4.6)
        st.pyplot(fig, width="stretch"); plt.close(fig)
        st.caption("Starts at the model's average output (bottom) and adds each input's contribution. Red raises the "
                   "risk, blue lowers it." + (" Logistic regression is explained in log-odds units." if UNITS == "log-odds" else ""))

        with st.expander("Cross-check with LIME (local surrogate model)", expanded=False):
            le = LIME.explain(Xi, num_features=8, num_samples=3000, seed=0)
            lst = le.as_list(label=1)[::-1]
            fig, ax = plt.subplots(figsize=(7, 3.6))
            ax.barh([n[:55] for n, _ in lst], [w for _, w in lst], color=["#c0392b" if w > 0 else "#2e86c1" for _, w in lst])
            ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("LIME weight (red raises risk)")
            st.pyplot(fig, width="stretch"); plt.close(fig)
            st.caption(f"LIME fits a simple linear model to 3,000 perturbed copies of this patient "
                       f"(local fit R² = {le.score:.2f}). It should broadly agree with SHAP.")

        with st.expander("Compare every model on this patient", expanded=False):
            rows = []
            for lab in LABELS:
                m_, meta_ = load_model(lab)[:2]
                rows.append({"model": lab, "risk score": round(float(m_.predict_proba(Xi)[0]), 3),
                             "decision": "High risk" if m_.predict(Xi)[0] == 1 else "Low risk",
                             "decided by": meta_.get("decision", "")})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("Scores from class-weighted models sit higher than the Review-3 model's probabilities; compare "
                       "the decisions, not the raw scores.")

# ---------------------------------------------------------------- tab 2
with tab_cmp:
    st.subheader("Literature baseline vs every single model — no tuned threshold")
    st.markdown("All models: 4,962 recorded reports, 5×5 cross-validation grouped by variant (test variants never seen "
                "in training). Each model decides with its **own `predict()`**. The baseline is the published method "
                "(label-encoded inputs + over-sampling + random forest) run without its leakage.")
    t = table("review4_model_comparison.csv")
    if t is not None:
        st.dataframe(t.rename(columns={t.columns[0]: "model"}), hide_index=True, width="stretch")
    show_fig("14_model_comparison_vs_baseline.png")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Folds (of 25) in which each model beats the baseline**")
        t = table("review4_folds_beating_baseline.csv")
        if t is not None:
            st.dataframe(t.rename(columns={t.columns[0]: "model"}), hide_index=True, width="stretch")
    with c2:
        st.markdown("**'Ensemble of ensembles': averaging 4 tree ensembles vs the best single model**")
        t = table("review4_ensemble_vs_single.csv")
        if t is not None:
            st.dataframe(t.rename(columns={t.columns[0]: "metric"}).round(4), hide_index=True, width="stretch")
    st.subheader("Held-out split: final model vs baseline (95 % variant-bootstrap intervals)")
    t = table("review4_holdout_final_vs_baseline_ci.csv")
    if t is not None:
        st.dataframe(t.rename(columns={t.columns[0]: "metric"}), hide_index=True, width="stretch")
    show_fig("16_holdout_final_vs_baseline.png")
    st.subheader("Class-weight strength (replaces the tuned threshold)")
    show_fig("15_class_weight_sweep.png")
    st.subheader("F1 score — every variant, reported honestly (notebook 08)")
    st.markdown("**Inhibitor-class F1** is the clinically relevant one. Macro and weighted F1, F1 at another prevalence, "
                "and selective F1 (only confident patients decided, the rest referred) are higher but answer different "
                "questions, so each is shown with its name and coverage.")
    t = table("f1_report.csv")
    if t is not None:
        st.dataframe(t.round(3), hide_index=True, width="stretch")
    show_fig("19_f1_selective_prediction.png")

# ---------------------------------------------------------------- tab 3
with tab_leak:
    st.subheader("Proof of over-sampling and data leakage in the published 97.37 % result")
    t = table("leakage_summary.csv")
    if t is not None:
        st.dataframe(t.rename(columns={t.columns[0]: "experiment"}), hide_index=True, width="stretch")
    show_fig("12_leakage_shuffled_labels.png",
             "With randomly shuffled labels the published protocol still scores ~95 % — only possible through leakage.")
    show_fig("13_leakage_ladder.png", "Removing one leak at a time (A = published protocol).")
    show_fig("11_leakage_labels.png", "Unrecorded outcomes turned into 'no inhibitor'.")
    for name, title in [("leakage_ladder_champ.csv", "CHAMP (the paper's dataset)"),
                        ("leakage_ladder_eahad.csv", "EAHAD (this project's dataset)")]:
        t = table(name)
        if t is not None:
            st.markdown(f"**{title}**")
            st.dataframe(t.rename(columns={t.columns[0]: "experiment"}).round(3), hide_index=True, width="stretch")

# ---------------------------------------------------------------- tab 4
with tab_all:
    st.subheader("Training on all 10,064 rows without cleaning")
    st.markdown("Every MMC3 row kept, labelled the literature way (Yes = 1, everything else = 0). Only 4,962 rows have "
                "a recorded outcome; 3,804 were never reported and 1,289 are gnomAD population-database controls.")
    show_fig("17_all_rows_vs_recorded.png")
    t = table("all_rows_summary.csv")
    if t is not None:
        st.dataframe(t, hide_index=True, width="stretch")
    show_fig("18_unknown_rows_scores.png")

# ---------------------------------------------------------------- tab 5
with tab_global:
    st.subheader(f"Global explanation — {choice_label}")
    if st.toggle("Compute global SHAP importance for this model (a few seconds; up to ~40 s for the forests)",
                 key=f"glob_{choice_label}"):
        imp, units = global_importance(choice_label)
        top = imp.head(15)[::-1]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(top.index, top.values, color="#2e86c1")
        ax.set_xlabel(f"mean |SHAP| over 200 reports ({units})")
        st.pyplot(fig, width="stretch"); plt.close(fig)
    with st.expander("Review-3 model: detailed SHAP and LIME analysis (notebook 03)"):
        show_fig("02_shap_global_importance.png")
        c1, c2 = st.columns(2)
        c1.image(str(FIG / "03_shap_beeswarm.png"), width="stretch")
        with c2:
            st.markdown("**Does the model follow known biology?**")
            t = table("shap_biology_checks.csv")
            if t is not None:
                st.dataframe(t, hide_index=True, width="stretch")
            ag = table("shap_lime_agreement.csv")
            if ag is not None:
                st.write(f"SHAP vs LIME, shared top-5 inputs: **{ag['top5_overlap'].mean():.2f} of 5** (chance 0.49) · "
                         f"direction agreement **{ag['sign_agreement_top5'].mean():.1%}**")
        show_fig("04_shap_biology_check.png")

# ---------------------------------------------------------------- tab 6
with tab_data:
    st.subheader("From two source tables to one modelling dataset")
    st.dataframe(flow, hide_index=True, width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.metric("Labelled patient reports", f"{len(df):,}")
    c2.metric("With inhibitor", f"{int(df['y'].sum())} ({df['y'].mean():.1%})")
    c3.metric("Variant groups (never split)", f"{df['variant_key'].nunique():,}")
    st.markdown("**Pipeline modules**: `load_reports()` cleans MMC3 and joins MMC2 → `build_features()` makes 51 "
                "row-wise inputs → one model from `src/models.py` (chosen in the sidebar) → `ModelShap` / `LimeView` "
                "explain → this app shows the result. `src/literature.py` reproduces the published protocol; "
                "`src/full_data.py` loads all 10,064 rows.")
    st.dataframe(X_ALL.head(20), width="stretch")
