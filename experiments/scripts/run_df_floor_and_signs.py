#!/usr/bin/env python
"""Two quantities behind the fidelity tables.

(1) Sign counts: how many paired differences favour each method.
(2) DF floor proportion: DF truncates at 0 because KL is unbounded above, so an instance whose
    KL exceeds log K is recorded at the floor. Where that proportion is high, the SHAP mean is
    a lower bound on the gap and not a measurement of it.

Writes results/df_floor_and_signs_seed42.csv."""
import os

import pandas as pd
from scipy.stats import wilcoxon

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_GEN = os.path.dirname(_SCRIPTS)
RES = os.path.join(_GEN, "results")

rows = []
for ds in ("cicids", "simargl"):
    src = os.path.join(RES, f"fidelity_paired_{ds}_seed42.csv")
    if not os.path.exists(src):
        raise SystemExit(f"missing {src}")
    d = pd.read_csv(src)
    for model, g in d.groupby("model"):
        rec = {"dataset": ds, "model": model, "n": len(g)}
        for axis, cs, cl in (("nf", "shap", "lime"), ("df", "shap_df", "lime_df")):
            diff = (g[cl] - g[cs]).values
            n_lime, n_shap = int((diff > 0).sum()), int((diff < 0).sum())
            rec[f"{axis}_lime_wins"] = n_lime
            rec[f"{axis}_shap_wins"] = n_shap
            rec[f"{axis}_decided"] = n_lime + n_shap
            rec[f"{axis}_winner"] = "LIME" if n_lime > n_shap else "SHAP"
            rec[f"{axis}_mean_winner"] = "LIME" if diff.mean() > 0 else "SHAP"
            rec[f"{axis}_mean_adv"] = round(float(diff.mean()), 6)
            rec[f"{axis}_p"] = float(wilcoxon(diff).pvalue)
        # Truncation is one-sided: only the SHAP column reaches it in practice, but
        # record both so the claim that LIME is unaffected is checkable rather than
        # asserted.
        rec["df_shap_floor_pct"] = round(float((g.shap_df <= 0).mean() * 100), 1)
        rec["df_lime_floor_pct"] = round(float((g.lime_df <= 0).mean() * 100), 1)
        rows.append(rec)

out = pd.DataFrame(rows)
dst = os.path.join(RES, "df_floor_and_signs_seed42.csv")
out.to_csv(dst, index=False)

disagree = out[out.nf_winner != out.nf_mean_winner]
disagree_df = out[out.df_winner != out.df_mean_winner]
print(out.to_string(index=False))
print(f"\nwrote {dst}")
print(f"cells where sign test and mean disagree -- NF: {len(disagree)}, DF: {len(disagree_df)}")
print("NF LIME wins %d of %d; DF LIME wins %d of %d"
      % ((out.nf_winner == "LIME").sum(), len(out),
         (out.df_winner == "LIME").sum(), len(out)))
