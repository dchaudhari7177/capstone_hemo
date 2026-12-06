"""All 10,064 MMC3 reports, with no cleaning - the guide's "train on the whole dataset" experiment (notebook 07).

`pipeline.load_reports()` keeps the 4,962 reports whose inhibitor outcome was actually recorded. This module keeps
every row of MMC3 and labels it the way the earlier literature did: 1 if the report says "Yes", otherwise 0. Each row
also carries `label_status`, which says where that 0 came from, so the experiment can score a model trained on all
rows against the outcomes that were really recorded:

    yes         inhibitor recorded                                   -> 1
    no          "no inhibitor" recorded                              -> 0
    unknown     "Not reported" / "Not" / blank - outcome never given -> 0 (invented)
    population  gnomAD v2.1.1 rows: population-database carriers, not patients -> 0 (invented)
    other       shifted-column rows (2) and non-F8 / unmatched variants -> 0
"""
import numpy as np
import pandas as pd

from .pipeline import MMC2, MMC3, VARIANT_COLS, variant_key


def load_all_reports():
    m2 = pd.read_csv(MMC2, dtype=str, keep_default_na=False)
    m3 = pd.read_csv(MMC3, dtype=str, keep_default_na=False)
    lab = m3["Inhibitors"].str.strip().str.lower()
    gnomad = m3["reference"].str.strip().str.lower() == "gnomad v2.1.1"
    f8 = m2[m2["g_name"].str.strip().str.upper() == "F8"]
    in_f8 = m3["mut_id"].isin(set(f8["mut_id"]))
    status = np.select(
        [lab.isin({"mild", "severe", "moderate"}) | ~in_f8, gnomad, lab == "yes", lab == "no"],
        ["other", "population", "yes", "no"], "unknown")
    m3["label_status"] = status
    m3["y"] = (lab == "yes").astype(float)            # the literature's labelling: everything that is not "Yes" is 0
    m3["y_recorded"] = pd.Series(status).map({"yes": 1.0, "no": 0.0}).to_numpy()  # NaN: no recorded outcome
    df = m3.merge(m2[VARIANT_COLS].drop_duplicates("mut_id"), on="mut_id", how="left").reset_index(drop=True)
    keys = variant_key(f8)
    df["variant_key"] = [keys.get(m, "m" + m) for m in df["mut_id"]]
    return df


def status_table(df):
    t = df["label_status"].value_counts().rename("rows").to_frame()
    t["label used when training on all rows"] = ["1 (inhibitor)" if s == "yes" else "0 (no inhibitor)" for s in t.index]
    t["is that label a recorded outcome?"] = ["yes" if s in ("yes", "no") else "NO - invented" for s in t.index]
    t["share of rows"] = t["rows"] / len(df)
    return t
