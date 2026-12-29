#!/usr/bin/env python
"""
Consistency check of the paper: the tables against the result files.

  1. every seed-42 table is built again by make_floats.py and compared with the paper, row by row
  2. every row of the tables over several splits equals the output of rev_checks.py and rev_r2_tables.py
  3. every figure the paper includes exists
  4. every \ref has a \label, every \cite has an entry, and no value of the summed-attribution protocol is left
  5. check_prose_numbers.py passes
  6. check_claims.py passes

Usage:  python check_consistency.py [--rebuild]     --rebuild also runs rev_checks.py and rev_r2_tables.py first
Exit code 0 = the text, the tables and the result files agree, 1 = something differs.
"""
import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPTS)
import make_floats
import manuscript

TEX = manuscript.MAIN
TABLES = os.path.join(_SCRIPTS, "..", "tables")
DS = ("cicids", "simargl")

# table label in the paper -> file name of the fresh table
SINGLE = {"tab:threshold_robustness_main": "tab_threshold_robustness"}
for d in DS:
    SINGLE.update({f"tab:sensitivity_{d}": f"tab_sensitivity_{d}", f"tab:fairness_{d}": f"tab_robustness_{d}",
                   f"tab:fidelity_{d}": f"tab_fidelity_{d}", f"tab:df_{d}": f"tab_df_{d}",
                   f"tab:relevance_{d}": f"tab_relevance_{d}", f"tab:statval_sens_{d}": f"tab_statval_sens_{d}",
                   f"tab:statval_fair_{d}": f"tab_statval_rob_{d}"})
# two fresh tables printed side by side: label -> (file name stem, shared leading columns, columns per dataset)
PAIRED = {"tab:cicids_performance": ("tab_performance", 1, 4), "tab:sigma_sweep": ("tab_sigma", 2, 4),
          "tab:statval_fid_cicids": ("tab_statval_fid", 1, 4), "tab:fidelity_sensitivity_cicids": ("tab_grid", 1, 4)}
# tables over several splits: label -> rows file
SPLIT = {"tab:added_checks": "rows_checks", "tab:sources": "rows_sources", "tab:lime_variants": "rows_lime",
         "tab:replacement": "rows_replace", "tab:fidelity_splits": "rows_fid", "tab:class_counts": "rows_class"}
# Values of the summed-attribution fidelity protocol.
SUMMED_VALUES = ["12.68", "4.52", "5.46", "0.986 fidelity", "perfect fidelity", "1.6--10.9", "0.44--5.18", "20.7--"]


def cells(row):
    """The cells of a LaTeX row without fonts, colours, math signs and spaces."""
    row = re.sub(r"\\(?:mathbf|textbf|textit|new|rev|jr|rtwo|quad)\b|[{}$\s]", "", row.strip())
    row = re.sub(r"\\multirow\d+\*", "", row)
    return [c for c in re.sub(r"\\\\$", "", row).split("&")]


def rows(tex):
    """Rows with data: they have cells, a digit, and are not a heading."""
    out = []
    for line in tex.split("\n"):
        s = line.strip()
        if s.startswith("%") or "&" not in s or not s.endswith("\\\\") or "\\multicolumn" in s:
            continue
        if re.search(r"\\textbf\{(?:Model|Setting|Dataset|Feature|Method)\}", s) or s.startswith("& &"):
            continue
        if re.search(r"\d", re.sub(r"\\(?:cmidrule|multirow)\S*", "", s)):
            out.append(cells(s))
    return out


def table(tex, label):
    k = tex.index("\\label{" + label + "}")
    return tex[tex.index("\\begin{tabular}", k):tex.index("\\end{tabular}", k)]


def fresh_tables(folder):
    make_floats.OUT = folder
    make_floats.BASE = folder
    with contextlib.redirect_stdout(io.StringIO()):
        make_floats.main()
    return {f[:-4]: open(os.path.join(folder, f), encoding="utf-8").read() for f in os.listdir(folder)}


def compare(label, paper, fresh, fail):
    if not fresh:
        fail.append(f"{label}: the fresh table is empty")
    elif len(paper) != len(fresh):
        fail.append(f"{label}: {len(paper)} rows in the paper, {len(fresh)} in the fresh table")
    else:
        bad = [(a, b) for a, b in zip(paper, fresh) if a != b]
        for a, b in bad[:3]:
            fail.append(f"{label}: paper {' | '.join(a)}  <>  fresh {' | '.join(b)}")
        if not bad:
            print(f"    ok    {label} ({len(paper)} rows)")
            return
    print(f"    FAIL  {label}")


def main():
    fail = []
    if "--rebuild" in sys.argv:
        for s in ("rev_checks.py", "rev_r2_tables.py"):
            subprocess.run([sys.executable, os.path.join(_SCRIPTS, s)], check=True, cwd=_SCRIPTS)
    raw = manuscript.read(TEX)
    live = "\n".join(l for l in raw.split("\n") if not l.lstrip().startswith("%"))

    print("[1] seed-42 tables equal a fresh build")
    with tempfile.TemporaryDirectory() as tmp:
        new = fresh_tables(tmp)
    for label, name in SINGLE.items():
        compare(label, rows(table(live, label)), rows(new[name]), fail)
    for label, (stem, lead, n) in PAIRED.items():
        a, b = (rows(new[f"{stem}_{d}"]) for d in DS)
        both = [x[:lead + n] + y[lead:lead + n] for x, y in zip(a, b)]
        if len(a) != len(b):
            fail.append(f"{label}: the two datasets have different rows")
        compare(label, rows(table(live, label)), both, fail)

    print("[2] tables over several splits equal the output of their scripts")
    for label, name in SPLIT.items():
        fresh = open(os.path.join(TABLES, name + ".tex"), encoding="utf-8").read()
        compare(label, rows(table(live, label)), rows(fresh), fail)

    print("[3] figures exist")
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", live)
    gone = [f for f in figs if not os.path.exists(os.path.join(os.path.dirname(TEX), f))]
    fail += [f"figure {f} is missing" for f in gone]
    print(f"    {len(figs) - len(gone)} of {len(figs)}")

    print("[4] references, citations and summed-attribution values")
    labels = re.findall(r"\\label\{([^}]+)\}", live)
    fail += [f"label {l} is defined twice" for l in {x for x in labels if labels.count(x) > 1}]
    fail += [f"\\ref{{{r}}} has no label" for r in sorted(set(re.findall(r"\\ref\{([^}]+)\}", live)) - set(labels))]
    bib = "".join(open(os.path.join(os.path.dirname(TEX), f), encoding="utf-8", errors="replace").read()
                  for f in os.listdir(os.path.dirname(TEX)) if f.endswith(".bib"))
    keys = {k.strip() for c in re.findall(r"\\cite[tp]?\{([^}]+)\}", live) for k in c.split(",")}
    entries = set(re.findall(r"@\w+\{\s*([^,\s]+)", bib))
    fail += [f"\\cite{{{k}}} has no entry" for k in sorted(keys - entries)]
    for s in SUMMED_VALUES:
        if re.search(r"(?<![\d.])" + re.escape(s), live):
            fail.append(f"summed-attribution value in the text: {s}")
    print(f"    {len(set(labels))} labels, {len(keys)} cited entries")

    for k, name in ((5, "check_prose_numbers.py"), (6, "check_claims.py")):
        r = subprocess.run([sys.executable, os.path.join(_SCRIPTS, name)], capture_output=True, text=True, cwd=_SCRIPTS)
        last = [l for l in (r.stdout + r.stderr).split("\n") if l.strip()][-1]
        print(f"[{k}] {last}")
        if r.returncode:
            fail.append(f"{name} failed; run it for the list")

    print("=" * 72)
    if fail:
        print(f"CONSISTENCY CHECK FAILED -- {len(fail)} problem(s)")
        for f in fail:
            print("  -", f)
        return 1
    print("CONSISTENCY CHECK PASSED -- the text, the tables and the result files agree.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
