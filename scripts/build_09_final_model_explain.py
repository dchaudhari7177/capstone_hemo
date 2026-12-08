"""Builds and runs notebooks/09_final_model_explainability.ipynb (~4 min): SHAP and LIME for the final CatBoost model."""
from nbtools import SETUP, build

cells = [
("md", r'''
# 09 · Explaining the final model (single CatBoost, no threshold)

**Project:** Explainable Inhibitor Risk Classification for Haemophilia A Using Fused Genomic–Clinical Data · **PW26_DN_03**

Notebook 03 explained the Review-3 model (an average of four tree models with a tuned threshold). After Review 3 the
final model became a **single class-weighted CatBoost** that decides with its own `predict()` (notebook 06). This
notebook repeats the explainability checks on that final model, on the same held-out split as notebooks 02, 03 and 06
(979 reports, 505 variants the model never saw):

1. SHAP values for every held-out patient, and a check that they add up to the model's score;
2. global importance and the share of each feature family (genomic vs clinical);
3. the five published risk factors the model should reproduce;
4. whether the explanation changed when the model changed (CatBoost vs the Review-3 ensemble);
5. LIME as an independent cross-check on 60 held-out patients.
'''),
("code", SETUP + r'''
import shap
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold
from src.pipeline import load_reports, build_features
from src.models import InhibitorModel, default_metrics
from src.explain import ModelShap, LimeView, row_explanation
df, flow = load_reports()
num, cat = build_features(df)
X = pd.concat([num, cat], axis=1)
y, groups = df["y"].astype(int).to_numpy(), df["variant_key"].to_numpy()
tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=2026).split(num, y, groups))
X_tr, X_te, y_te = X.iloc[tr], X.iloc[te], y[te]
model = InhibitorModel("CatBoost").fit(num.iloc[tr], cat.iloc[tr], y[tr])
p_te, d_te = model.predict_proba(X_te), model.predict(X_te)
m = default_metrics(y_te, p_te, d_te)
print(f"held-out: {len(te)} reports, {y_te.sum()} with inhibitor, {len(set(groups[te]))} unseen variants")
print({k: round(v, 3) for k, v in m.items() if k in ["ROC-AUC", "PR-AUC", "MCC", "F1", "Sensitivity", "Specificity", "Accuracy"]})
'''),
("md", r'''
## 1 · SHAP values and additivity

Interventional TreeSHAP in probability space against 100 training reports. One-hot columns are summed back to the raw
input they came from, so every patient gets one contribution per input (51 inputs).
'''),
("code", r'''
t = time.time()
explainer = ModelShap(model, X_tr.sample(100, random_state=0))
E = explainer(X_te)
SV = pd.DataFrame(E.values, columns=E.feature_names, index=X_te.index)
gap = np.abs(E.base_values + E.values.sum(1) - p_te)
add = pd.Series({"mean |gap|": gap.mean(), "99th percentile": np.quantile(gap, 0.99), "max": gap.max(),
                 "patients within 0.001": (gap <= 1e-3).mean()})
add.to_csv(f"{TAB}/final_shap_additivity.csv")
print(f"SHAP for {len(X_te)} patients in {time.time() - t:.0f} s; base value {explainer.base_value:.4f}")
display(add.to_frame("base + sum(SHAP) vs model score"))
'''),
("code", r'''
FAMILY = {
    "Clinical phenotype": ["log_fviii_activity", "log_fviii_antigen", "severity", "severity_ordinal", "crm_type",
                           "fviii_activity_kind", "fviii_antigen_kind", "fviii_below_1", "fviii_measured"],
    "Genotype x clinical": ["null_x_severe", "missense_x_mild", "effect_x_severity"],
    "Variant class": ["mut_type", "effect", "is_null_variant", "is_large_deletion", "log_n_bp", "truncation_fraction",
                      "nmd_escape", "aa_alt_class", "location"],
    "Position / protein structure": ["cdna_position", "aa_position", "exon_intron_number", "domain", "relative_pos",
                                     "is_light_chain", "epitope_distance", "log_epitope_distance", "in_epitope",
                                     "functional_site_distance", "is_exon14_B_domain", "missense_x_C_domain",
                                     "missense_x_A2", "effect_x_domain"],
    "Nucleotide / residue chemistry": ["nt_change", "aa_ref", "hydropathy_change", "charge_change", "cys_gained",
                                       "cys_lost", "arg_lost", "ref_codon_has_cpg", "is_transition", "cpg_signature",
                                       "grantham", "blosum62", "delta_volume", "delta_polarity", "aromatic_change",
                                       "pro_gly_involved"],
}
FAM_OF = {f: fam for fam, fs in FAMILY.items() for f in fs}
assert sorted(FAM_OF) == sorted(X.columns)
FAM_COLOR = dict(zip(FAMILY, ["#2a9d8f", "#e9c46a", "#e76f51", "#264653", "#8d99ae"]))
GENOMIC = ["Variant class", "Position / protein structure", "Nucleotide / residue chemistry"]

imp = SV.abs().mean().sort_values(ascending=False)
fam_share = (imp.groupby(imp.index.map(FAM_OF)).sum() / imp.sum()).sort_values(ascending=False)
imp.rename("mean_abs_shap").to_frame().assign(family=imp.index.map(FAM_OF)).to_csv(f"{TAB}/final_shap_global_importance.csv")
fam_share.rename("share").to_csv(f"{TAB}/final_shap_family_share.csv")

fig, ax = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.6, 1]})
top = imp.head(20)[::-1]
ax[0].barh(top.index, top.values, color=[FAM_COLOR[FAM_OF[f]] for f in top.index])
ax[0].set(xlabel="mean |SHAP value| (change in risk score)", title="Final CatBoost: top 20 inputs, held-out patients")
from matplotlib.patches import Patch
ax[0].legend(handles=[Patch(color=c, label=f) for f, c in FAM_COLOR.items()], fontsize=8, loc="lower right")
ax[1].barh(fam_share.index[::-1], fam_share.values[::-1], color=[FAM_COLOR[f] for f in fam_share.index[::-1]])
for i, v in enumerate(fam_share.values[::-1]):
    ax[1].text(v + 0.005, i, f"{v:.0%}", va="center")
ax[1].set(xlabel="share of total |SHAP|", title="Attribution by feature family", xlim=(0, fam_share.max() * 1.25))
plt.tight_layout(); plt.savefig(f"{FIG}/20_final_shap_global.png", dpi=150, bbox_inches="tight"); plt.show()
print(f"genomic {fam_share[GENOMIC].sum():.1%} | clinical {fam_share['Clinical phenotype']:.1%} | "
      f"interactions {fam_share['Genotype x clinical']:.1%}")
'''),
("md", r'''
## 2 · Does the model reproduce what is known about inhibitors?

The model is never told any of these facts; they are checked on its held-out SHAP values.
'''),
("code", r'''
def mean_shap_by(col, min_n=15):
    d = pd.DataFrame({"category": X_te[col].astype(str).values, "shap": SV[col].values})
    g = d.groupby("category")["shap"].agg(["mean", "count"])
    return g[g["count"] >= min_n]

eff, sev = mean_shap_by("effect"), mean_shap_by("severity")
miss = X_te["effect"].eq("missense").to_numpy()
miss_dom = pd.DataFrame({"d": X_te["domain"].values[miss], "s": SV["domain"].values[miss] + SV["effect_x_domain"].values[miss]})
hot = miss_dom["d"].isin(["a2", "c1", "c2"])
act = X_te["log_fviii_activity"].to_numpy(dtype=float); ok = ~np.isnan(act)
rho_act = spearmanr(act[ok], SV["log_fviii_activity"].values[ok])[0]
null_pts = X_te["is_null_variant"].eq(1).to_numpy()
vclass = SV[FAMILY["Variant class"]].sum(1).to_numpy()
rank_ld = list(eff.sort_values("mean", ascending=False).index).index("large_deletion") + 1
checks = pd.DataFrame([
    ["Null variants raise risk (Gouw 2012)", f"{vclass[null_pts].mean():+.3f} vs {vclass[~null_pts].mean():+.3f}",
     vclass[null_pts].mean() > vclass[~null_pts].mean()],
    ["Large deletions highest of all effects", f"rank {rank_ld} of {len(eff)}", rank_ld == 1],
    ["Severe > moderate > mild", " / ".join(f"{k} {sev.loc[k, 'mean']:+.3f}" for k in ["mild", "moderate", "severe"]),
     sev.loc["severe", "mean"] > sev.loc["moderate", "mean"] > sev.loc["mild", "mean"]],
    ["Lower FVIII activity raises risk", f"Spearman {rho_act:+.2f}", rho_act < 0],
    ["Missense in A2/C1/C2 riskier (Eckhardt 2013)", f"{miss_dom.loc[hot, 's'].mean():+.4f} vs {miss_dom.loc[~hot, 's'].mean():+.4f}",
     miss_dom.loc[hot, "s"].mean() > miss_dom.loc[~hot, "s"].mean()],
], columns=["literature expectation", "final CatBoost (held-out SHAP)", "agrees"]).set_index("literature expectation")
checks.to_csv(f"{TAB}/final_shap_biology_checks.csv")
display(checks)
'''),
("md", r'''
## 3 · Did the explanation change when the model changed?

The Review-3 ensemble's held-out SHAP importances (notebook 03) against the final CatBoost's, same patients.
'''),
("code", r'''
old = pd.read_csv(f"{TAB}/shap_global_importance.csv", index_col=0)["mean_abs_shap"]
old_fam = pd.read_csv(f"{TAB}/shap_family_share.csv", index_col=0)["share"]
rho = spearmanr(old[imp.index], imp)[0]
top10 = len(set(old.nlargest(10).index) & set(imp.nlargest(10).index))
cmp_fam = pd.DataFrame({"Review-3 ensemble": old_fam, "final CatBoost": fam_share}).loc[fam_share.index]
consistency = pd.Series({"Spearman of mean |SHAP| over 51 inputs": rho, "shared inputs in the two top-10 lists": top10})
consistency.to_csv(f"{TAB}/final_shap_vs_review3.csv")
cmp_fam.to_csv(f"{TAB}/final_shap_family_vs_review3.csv")
display(consistency.to_frame("value")); display(cmp_fam.round(3))
'''),
("md", r'''
## 4 · Four held-out patients

Chosen by rule: the most confident correct "yes", the most confident correct "no", the missed inhibitor with the lowest
score and the false alarm with the highest score.
'''),
("code", r'''
pos = np.arange(len(te))
CASES = {"A: correct high-risk": pos[y_te == 1][np.argmax(p_te[y_te == 1])],
         "B: correct low-risk": pos[y_te == 0][np.argmin(p_te[y_te == 0])],
         "C: missed inhibitor": pos[y_te == 1][np.argmin(p_te[y_te == 1])],
         "D: false alarm": pos[y_te == 0][np.argmax(p_te[y_te == 0])]}
show = {"mut_syn": "cDNA variant", "mut_effect": "effect", "d_id": "domain", "cli_phe": "severity", "clotting": "FVIII activity (%)"}
cases = pd.DataFrame({k: {**{lab: df.iloc[te[i]][c] for c, lab in show.items()}, "actual": "inhibitor" if y_te[i] else "no",
                          "risk score": round(float(p_te[i]), 3), "model decision": "inhibitor" if d_te[i] else "no"}
                      for k, i in CASES.items()})
cases.to_csv(f"{TAB}/final_shap_cases.csv"); display(cases)
fig, ax = plt.subplots(2, 2, figsize=(15, 9))
for a, (k, i) in zip(ax.ravel(), CASES.items()):
    s = SV.iloc[i]; s = s[s.abs().sort_values(ascending=False).index[:8]][::-1]
    fmt = lambda v: "missing" if pd.isna(v) else (f"{v:.3g}" if isinstance(v, (float, np.floating)) else str(v))
    a.barh([f"{f} = {fmt(X_te.iloc[i][f])}"[:46] for f in s.index], s.values, color=np.where(s.values > 0, "#d62728", "#1f77b4"))
    a.axvline(0, c="k", lw=0.8); a.set_title(f"{k} (score {p_te[i]:.2f}, actual {'inhibitor' if y_te[i] else 'no'})", fontsize=10)
for a in ax[1]: a.set_xlabel("SHAP value (red raises risk)")
plt.tight_layout(); plt.savefig(f"{FIG}/21_final_shap_cases.png", dpi=150, bbox_inches="tight"); plt.show()
'''),
("md", r'''
## 5 · LIME cross-check

LIME rests on a different idea (a local linear fit to perturbed patients), so agreement with SHAP means the explanation
reflects the model, not the method. 60 random held-out patients, 5,000 perturbations each.
'''),
("code", r'''
t = time.time()
lime_view = LimeView(model, X_tr, X)
sample = np.random.default_rng(1).choice(len(te), 60, replace=False)
rows = []
for i in sample:
    w = lime_view.weights(lime_view.explain(X_te.iloc[[i]], num_features=X.shape[1], num_samples=5000, seed=0))
    s = SV.iloc[i]; top_s = s.abs().nlargest(5).index
    rows.append({"top5_overlap": len(set(top_s) & set(w.abs().nlargest(5).index)),
                 "spearman_abs": spearmanr(s.abs(), w.reindex(s.index).abs())[0],
                 "sign_agreement_top5": float(np.mean(np.sign(s[top_s]) == np.sign(w.reindex(top_s))))})
ag = pd.DataFrame(rows, index=sample)
summary = pd.Series({"mean shared inputs in SHAP and LIME top 5": ag["top5_overlap"].mean(),
                     "chance level": 25 / 51, "patients with >= 3 shared": (ag["top5_overlap"] >= 3).mean(),
                     "direction agreement on SHAP's top 5": ag["sign_agreement_top5"].mean(),
                     "rank correlation of |attribution|": ag["spearman_abs"].mean()})
summary.to_csv(f"{TAB}/final_shap_lime_agreement.csv")
print(f"LIME on {len(sample)} patients in {time.time() - t:.0f} s"); display(summary.round(3).to_frame("value"))
'''),
("md", r'''
## Summary

The final single CatBoost is explained the same way as the Review-3 model and tells the same story: both the genomic and
the clinical blocks carry weight, four of the five published risk factors come out of the data on their own (severe disease clearly raises risk, but mild
and moderate are not separated), the importance ranking
barely moves between the two models, and LIME agrees with SHAP far above chance. Removing the ensemble and the tuned
threshold made the model simpler without changing what it has learnt.
'''),
]

if __name__ == "__main__":
    build("09_final_model_explainability.ipynb", cells)
