"""Class counts of the SIMARGL2022 release and of the test split, for the dataset section."""
import glob, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from rev_data import load_raw, GEN, RAW_DIR

REL = os.path.join(RAW_DIR, "Simargl2022", "*.csv")

def one(f):
    a = pd.read_csv(f, usecols=["ALERT"], keep_default_na=False).ALERT
    return a.replace({"None": "Normal", "": "Normal"}).value_counts()

if __name__ == "__main__":
    files = sorted(glob.glob(REL))
    with ProcessPoolExecutor(8) as ex:
        c = pd.concat(list(ex.map(one, files))).groupby(level=0).sum()
    rows = [dict(dataset="simargl", step="release", label=k, n=int(v)) for k, v in c.items()]
    rows.append(dict(dataset="simargl", step="release", label="TOTAL", n=int(c.sum())))
    rows.append(dict(dataset="simargl", step="release", label="FILES", n=len(files)))
    for ds in ("cicids", "simargl"):
        Xtr, Xte, ytr, yte, names = load_raw(ds, 42)
        rows += [dict(dataset=ds, step=s, label="TOTAL", n=len(y)) for s, y in (("used", np.r_[ytr, yte]), ("train", ytr), ("test", yte))]
        for s, y in (("used", np.r_[ytr, yte]), ("test", yte)):
            rows += [dict(dataset=ds, step=s, label=names[k], n=int((y == k).sum())) for k in range(len(names))]
    pd.DataFrame(rows).to_csv(os.path.join(GEN, "results", "rev_release_counts.csv"), index=False)
    print(pd.DataFrame(rows).to_string())
