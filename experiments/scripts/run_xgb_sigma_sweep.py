#!/usr/bin/env python
"""XGBoost sensitivity across perturbation magnitudes."""
import subprocess, sys, os, json, pandas as pd
_S=os.path.dirname(os.path.abspath(__file__)); _G=os.path.dirname(_S)
rows=[]
for ds in ("cicids","simargl"):
    for sig in (0.005,0.01,0.02,0.05):
        out=subprocess.run([sys.executable, os.path.join(_S,"run_xgb_sens_robust.py"),
                            "--dataset",ds,"--sigma",str(sig),"--n-sens","100",
                            "--n-rob","0","--jobs","9"],capture_output=True,text=True)
        for ln in out.stdout.split("\n"):
            if ln.startswith("{") and '"method"' in ln and '"feature"' not in ln:
                r=json.loads(ln); r["sigma"]=sig; rows.append(r)
                print(f'{ds} sigma={sig} {r["method"]}: CS={r["cs_mean"]:.3f} pass={r["stable_pct"]:.1f}%',flush=True)
p=os.path.join(_G,"results","sigma_sweep_xgb.csv"); pd.DataFrame(rows).to_csv(p,index=False)
print("wrote",p,flush=True)
