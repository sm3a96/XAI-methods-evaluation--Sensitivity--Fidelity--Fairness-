"""What the XGBoost learning rate actually costs on CICIDS-2017.

Compares eta=0.001 with the library default of 0.3 and writes the accuracies that
Appendix A cites to results/xgb_learning_rate_cicids_seed42.csv.
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_fidelity_correction import load
from xgboost import XGBClassifier

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "results", "xgb_learning_rate_cicids_seed42.csv")

CONFIGS = [
    ("earlier_appendix", 100, 0.001),
    ("earlier_notebook", 300, 0.001),
    ("default", 100, 0.3),
]

Xtr, Xte, ytr, yte = load("cicids", 42)
maj = float(pd.Series(yte).value_counts(normalize=True).max())
print(f"majority baseline = {maj:.4f}\n", flush=True)

rows = []
for label, n_est, eta in CONFIGS:
    t = time.time()
    m = XGBClassifier(max_depth=6, objective="multi:softmax", tree_method="hist",
                      random_state=42, verbosity=0,
                      n_estimators=n_est, learning_rate=eta).fit(Xtr, ytr)
    acc = float((m.predict(Xte) == np.asarray(yte)).mean())
    secs = time.time() - t
    print(f"{label:18s} n={n_est:3d} eta={eta:<6g} accuracy = {acc:.4f}   ({secs:.0f}s)",
          flush=True)
    rows.append(dict(dataset="cicids", seed=42, config=label, n_estimators=n_est,
                     learning_rate=eta, accuracy=round(acc, 4),
                     majority_baseline=round(maj, 4), secs=round(secs, 1)))

pd.DataFrame(rows).to_csv(os.path.normpath(OUT), index=False)
print(f"\nwrote {os.path.normpath(OUT)}")
