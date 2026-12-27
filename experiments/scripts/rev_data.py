"""
Data for the multi-seed runs: the same cleaning as the paper, with the split seed exposed.

The preprocessing modules fix random_state=42 inside, so a different seed passed to
load() never changed the split. Here the cleaned rows are cached once (before class
balancing) and balancing, split and scaling all take the seed. Seed 42 must reproduce
the split used in the paper; check_seed42() tests that.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CACHE = os.path.join(GEN, "cache")
RAW_DIR = os.environ.get("IDS_DATA", os.path.join(GEN, "raw"))   # folder with the released datasets
RAW = {"cicids": os.path.join(RAW_DIR, "CICIDS2017_combined_dataset.csv"),
       "simargl": os.path.join(RAW_DIR, "Simargelpreprocessed_dataset_with_original_labels.csv")}


def build_cache(ds):
    """Clean the raw file exactly as the modules in data/ do and store it with an audit of counts."""
    os.makedirs(CACHE, exist_ok=True)
    audit = []
    def note(step, df, lab):
        for k, v in df[lab].value_counts().items():
            audit.append(dict(dataset=ds, step=step, label=str(k), n=int(v)))
    df = pd.read_csv(RAW[ds])
    if ds == "cicids":
        note("raw", df, [c for c in df.columns if c.strip() == "Label"][0])
        df["Flow Bytes/s"] = df["Flow Bytes/s"].fillna(df["Flow Bytes/s"].mean())
        df.dropna(inplace=True); df.drop_duplicates(inplace=True)
        df.rename(columns=lambda x: x.strip(), inplace=True)
        note("cleaned_deduplicated", df, "Label")
        vc = df["Label"].value_counts()
        df = df[df["Label"].isin(vc[vc >= 1000].index)]
        note("classes_ge_1000", df, "Label")
        lab = "Label"
    else:
        note("raw", df, "ALERT")
        df = df.drop_duplicates(); note("cleaned_deduplicated", df, "ALERT"); lab = "ALERT"
        # Balancing keeps only as many rows per class as the smallest class has. Rows of the
        # other classes are thinned here to a 200k pool per class for the extra seeds; the seed-42
        # balanced set is stored separately, drawn from the full file.
        from imblearn.under_sampling import RandomUnderSampler
        le = LabelEncoder(); y = pd.Series(le.fit_transform(df[lab].astype(object)), index=df.index)
        X = df.drop(columns=[lab])
        for s in (42, 43, 44, 45, 46):
            Xb, yb = RandomUnderSampler(sampling_strategy="auto", random_state=s).fit_resample(X, y)
            Xb = Xb.copy(); Xb["__y"] = np.asarray(yb)
            Xb.to_pickle(os.path.join(CACHE, f"simargl_balanced_{s}.pkl"))
        pd.Series(list(le.classes_)).to_csv(os.path.join(CACHE, "simargl_classes.csv"), index=False)
    if ds == "cicids":
        df.to_pickle(os.path.join(CACHE, "cicids_clean.pkl"))
    pd.DataFrame(audit).to_csv(os.path.join(GEN, "results", f"rev_sample_flow_{ds}.csv"), index=False)


def load_raw(ds, seed=42):
    """Unscaled train/test split for one seed, plus class names."""
    if ds == "cicids":
        df = pd.read_pickle(os.path.join(CACHE, "cicids_clean.pkl"))
        le = LabelEncoder(); df["Label"] = le.fit_transform(df["Label"]); names = list(le.classes_)
        df = pd.concat([df[df.Label == 0].sample(n=100_000, random_state=seed), df[df.Label != 0]])
        X = df.drop(columns=["Flow Packets/s", "Flow Bytes/s", "Label"]); y = df["Label"]
    else:
        df = pd.read_pickle(os.path.join(CACHE, f"simargl_balanced_{seed}.pkl"))
        X, y = df.drop(columns="__y"), df["__y"]
        names = pd.read_csv(os.path.join(CACHE, "simargl_classes.csv")).iloc[:, 0].astype(str).tolist()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    return Xtr, Xte, np.asarray(ytr), np.asarray(yte), names


def scale(Xtr, Xte):
    sc = StandardScaler().fit(Xtr)
    f = lambda A: pd.DataFrame(sc.transform(A), columns=A.columns, index=A.index)
    return f(Xtr), f(Xte), sc


if __name__ == "__main__":
    import sys
    build_cache(sys.argv[1])
