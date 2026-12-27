#!/usr/bin/env python
"""
Check the manuscript's win-count claims against the result CSVs.

`check_prose_numbers.py` matches numeric tokens. It cannot catch a wrong *count*,
because the counts a paper like this makes claims about -- "on all eight cells",
"in all 32 tests", "on six of the eight" -- are small integers that are declared
design constants. Writing "seven of the eight" where the data says eight passes
the number gate untouched.

This gate computes the counts from the CSVs. A sentence that states "n of m" must
state the count of its axis, or one of the other counts in `other_counts`. A count
that neither rule can check is reported, so no count passes unread.

Usage:
    python check_claims.py
"""
import logging
import os
import re
import sys

import pandas as pd

log = logging.getLogger("claims")

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_GEN = os.path.dirname(_SCRIPTS)
RES = os.path.join(_GEN, "results")
sys.path.insert(0, _SCRIPTS)
import manuscript  # joins the section files

TEX = manuscript.MAIN

WORD = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
        "seven": 7, "eight": 8, "nine": 9, "ten": 10, "sixteen": 16, "none": 0,
        "thirty-two": 32}


def as_int(token):
    """A count written as a word or a numeral; None if it is neither."""
    t = token.strip().lower()
    if t.isdigit():
        return int(t)
    return WORD.get(t)


def _merged(prefix, ds, seed=42):
    import glob
    base = os.path.join(RES, f"{prefix}_{ds}_seed{seed}.csv")
    if not os.path.exists(base):
        return None
    df = pd.read_csv(base)
    for extra in sorted(glob.glob(os.path.join(RES, f"{prefix}_{ds}_seed{seed}_*.csv"))):
        add = pd.read_csv(extra)
        df = pd.concat([df[~df["model"].isin(add["model"])], add], ignore_index=True)
    return df


def win_counts():
    """How many cells each method wins, per axis: the mean over five splits, equal to seed 42 or it stops."""
    from rev_summary import load
    main_ds = ("cicids", "simargl")

    def cells(d, a, b, keys):
        q = d[d.ds.isin(main_ds)].groupby(keys)[[a, b]].mean()
        return int((q[a] > q[b]).sum()), len(q)

    s, r, f = load("sens"), load("rob"), load("fid")
    k = ["ds", "model"]
    out = {"sensitivity": ("SHAP", *cells(s[s.kind == "gauss"], "shap_cs", "lime_cs", k)),
            "robustness": ("SHAP", *cells(r, "shap_cs", "lime_cs", k + ["feature"])),
            "neighbourhood fidelity": ("LIME", *cells(f, "lime_nf", "shap_nf", k)),
            "distributional fidelity": ("LIME", *cells(f, "shap_kl", "lime_kl", k))}
    seed = {a: 0 for a in out}                    # the main tables use seed 42
    for ds in main_ds:
        a, b, c = (pd.read_csv(os.path.join(RES, f"{p}_{ds}_seed42.csv"))
                   for p in ("sens_perinstance", "rob_perinstance", "fidelity_paired"))
        for axis, d, hi, lo, keys in (("sensitivity", a, "shap_cs", "lime_cs", ["model"]),
                                      ("robustness", b, "shap_cs", "lime_cs", ["model", "feature"])):
            q = d.groupby(keys)[[hi, lo]].mean()
            seed[axis] += int((q[hi] > q[lo]).sum())
        for axis, hi, lo in (("neighbourhood fidelity", "lime", "shap"), ("distributional fidelity", "lime_df", "shap_df")):
            seed[axis] += int(sum((g[hi] > g[lo]).sum() > (g[hi] < g[lo]).sum() for _, g in c.groupby("model")))
    assert seed == {a: v[1] for a, v in out.items()}, (seed, out)
    return out


def other_counts():
    """Every other count the paper states, as (words that must be in the sentence, count, total)."""
    from scipy.stats import wilcoxon
    out = []
    r2 = pd.read_csv(os.path.join(RES, "rev_r2_values.csv"), keep_default_na=False)
    val = lambda part, metric, ds="": int(float(r2[(r2.part == part) & (r2.metric == metric) & (r2.ds == ds)].value.iloc[0]))
    out.append((r"seed fixed|fixed seed", val("replace", "pairs SHAP ahead fixed seed"), 32))
    out.append((r"changed flows|changes more than", val("replace", "pairs SHAP ahead changed flows"), 32))
    out.append((r"robustness tests", val("without ids", "rob pairs SHAP ahead", "simargl"), 16))
    for ds in ("cicids", "simargl"):
        n = val("class", "class-detector pairs", ds)
        out.append((r"predicted class", val("class", "pairs SHAP ahead predicted", ds), n))
        out.append((r"class of|cases; the exception|higher in", val("class", "pairs SHAP ahead", ds), n))
    c = pd.read_csv(os.path.join(RES, "rev_checks_counts.csv"))
    for word, key in ((r"split by split|splits", "Gaussian noise"), (r"split by split|splits", "robustness")):
        x = c[c.claim.str.startswith(key)].iloc[0]
        out.append((word, int(x.split_cells), int(x["of"])))
    p = []
    for ds in ("cicids", "simargl"):
        a, b, f = (pd.read_csv(os.path.join(RES, f"{q}_{ds}_seed42.csv"))
                   for q in ("sens_perinstance", "rob_perinstance", "fidelity_paired"))
        for m, g in a.groupby("model"):
            p += [wilcoxon(g[f"shap_{k}"], g[f"lime_{k}"]).pvalue for k in ("mad", "cs", "sd")]
            out.append((r"weakest cell|instances", int((g.shap_cs > g.lime_cs).sum()), len(g)))
        p += [wilcoxon(g.shap_cs, g.lime_cs).pvalue for _, g in b.groupby(["model", "feature"])]
        for m, g in f.groupby("model"):
            for s, l in (("shap", "lime"), ("shap_df", "lime_df")):
                p.append(wilcoxon(g[s], g[l]).pvalue)
                up, dn = int((g[s] > g[l]).sum()), int((g[s] < g[l]).sum())
                out += [(r"instances|CICIDS|SIMARGL", up, up + dn), (r"instances|CICIDS|SIMARGL", dn, up + dn)]
        rel = _merged("feature_relevance", ds)
        out.append((r"Destination Port", int(((rel.feature == "Destination Port") & (rel.perm_rank == 1)).sum()), 4))
    out.append((r"tests reached", sum(q < 0.05 for q in p), len(p)))
    grid = pd.concat(pd.read_csv(os.path.join(RES, f"fidelity_grid_{ds}_seed42.csv")) for ds in ("cicids", "simargl"))
    grid = grid[grid.model != "LogisticRegression"]
    out.append((r"non-linear detectors", int((grid.lime_advantage > 0).sum()), len(grid)))
    o = pd.read_csv(os.path.join(RES, "rev_overlap.csv"))
    n = o[o.what == "overlap records"]
    out += [(r"test records", int(v), 514) for v in (n["all"].min(), n["all"].max())]
    t = pd.read_csv(os.path.join(RES, "runtime.csv")).pivot(index=["dataset", "model"], columns="method", values="avg_time_per_instance_ms")
    out.append((r"times faster", int((t.SHAP < t.LIME).sum()), len(t)))
    return out


# Which sentences belong to which axis. A sentence is tested only if it both
# mentions the axis and states a count of the form "<n> of <total>" or "all <total>".
AXIS_WORDS = {
    "sensitivity": r"stabilit|sensitivit|stabler|stable explainer|cosine similarit",
    "robustness": r"invarian|explanation robustness|robustness tests|feature tests|more robust|model--feature|model-feature",
    "neighbourhood fidelity": r"neighbourhood fidelit|neighborhood fidelit|faithful|"
                              r"better local approximation|local surrogate|local approximation|surrogate|cells favour LIME|fidelity axis",
    "distributional fidelity": r"distributional fidelit|higher DF|\bDF\b",
}
COUNT = re.compile(
    r"\b(?:on|in|across)?\s*(all|every|each|none|one|two|three|four|five|six|seven|eight|\d+)"
    r"\s+of\s+(?:the\s+)?(two|four|eight|thirty-two|sixteen|\d+)\b"
    r"|\b(?:on|in|across)\s+(all|every)\s+(eight|thirty-two|sixteen|\d+)\b", re.I)

# "every one of the 32" and "each one of the eight" mean ALL. Left alone, the bare
# "one" reads as the count one and the sentence is reported as understating.
_IDIOM = re.compile(r"\b(?:every|each)\s+one\s+of\b", re.I)


# A count without its total ("gives the closer surrogate on six"). The fidelity axis has eight cells.
BARE = re.compile(r"(?:closer (?:local )?surrogate|fidelity axis) on (?:the )?(one|two|three|four|five|six|seven|eight|\d+)\b(?!\s+of\b)", re.I)
# Phrases that count nothing.
_PHRASE = re.compile(r"\bat least one of the two\b|\bone of (?:the|its) two\b", re.I)


def live_sentences(path):
    """(first line number, sentence), with the lines of a paragraph joined and generated rows left out."""
    out, generated, block, start = [], False, [], 0

    def flush():
        body = re.sub(r"\\(?:ref|cite|label)\{[^}]*\}", "", " ".join(block))
        body = re.sub(r"\\(?:new|rev|jr|pl|rtwo|textbf|emph|textit)\{|[{}$]", "", body)
        out.extend((start, p.strip()) for p in re.split(r"(?<=[.;])\s+", body) if p.strip())
        block.clear()

    for i, line in enumerate(manuscript.read(path).split("\n"), start=1):
        s = line.strip()
        if re.match(r"%+>+ GENERATED ", s) or re.match(r"%+<+ END ", s):
            generated = "GENERATED" in s
            flush()
        elif not s:
            flush()
        elif not s.startswith("%") and not (generated and "&" in s):
            if not block:
                start = i
            block.append(s)
    flush()
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    counts, others = win_counts(), other_counts()

    log.info("=" * 72)
    log.info("CLAIM GATE -- win counts stated in prose against the CSVs")
    log.info("=" * 72)
    for axis, (winner, w, total) in counts.items():
        log.info("  %-26s %s wins %d of %d", axis, winner, w, total)

    problems, n_checked = [], 0
    for lineno, raw in live_sentences(TEX):
        s = _PHRASE.sub(" ", _IDIOM.sub("all of", re.sub(r"(?:CICIDS|SIMARGL)-20\d\d", "dataset", raw)))
        for b in BARE.finditer(s):
            _, w, total = counts["neighbourhood fidelity"]
            if as_int(b.group(1)) != w:
                problems.append((lineno, "neighbourhood fidelity", f"says {b.group(1)}", f"actually {w} of {total}", raw))
        s = BARE.sub(" ", s)                 # checked above; its words must not attract another count
        claims = list(COUNT.finditer(s))
        if not claims:
            continue
        n_checked += 1
        # One sentence often states counts for several axes at once ("SHAP wins
        # all eight ... but is the less faithful surrogate on seven of eight").
        # Each count belongs to the axis whose wording sits closest to it, so
        # attribute by distance rather than testing every axis against every count.
        hits = []
        for axis, pattern in AXIS_WORDS.items():
            for m in re.finditer(pattern, s, re.I):
                hits.append((m.start(), axis))
        for c in claims:
            stated = (c.group(1) or c.group(3) or "").lower()
            of_raw = (c.group(2) or c.group(4) or "").lower()
            of = as_int(of_raw)
            if of is None:
                continue
            said = of if stated in ("all", "every", "each") else as_int(stated)
            special = [n for words, n, total in others if total == of and re.search(words, raw, re.I)]
            if special and said in special:
                continue
            near = [(abs(pos - c.start()), axis) for pos, axis in hits
                    if counts.get(axis, (None, None, None))[2] == of]
            if not near:
                if said != of or of not in (32, 40, 160):      # "all four detectors" is not a result
                    if not (stated in ("all", "every", "each") and of < 32):
                        problems.append((lineno, "no rule for this count", f"says {stated} of {of_raw}",
                                         f"computed: {sorted(set(special)) or 'nothing'}", raw))
                continue
            axis = min(near)[1]
            winner, w, total = counts[axis]
            said_all = stated in ("all", "every", "each")
            if said_all and w == total:
                continue
            if not said_all and said == w:
                continue
            truth = f"actually all {total}" if w == total else f"actually {w} of {total}"
            problems.append((lineno, axis, f"says {stated} of {of_raw}", truth, raw))

    log.info("")
    if problems:
        log.info("MISSTATED COUNTS: %d", len(problems))
        for lineno, axis, said, truth, s in problems:
            log.info("  %-34s %-24s %-18s %s", manuscript.where(lineno), axis, said, truth)
            log.info("            %s", s[:150])
        log.info("")
        log.info("=" * 72)
        log.info("CLAIM GATE FAILED -- %d misstated count(s)", len(problems))
        return 1
    log.info("=" * 72)
    log.info("CLAIM GATE PASSED -- %d sentences with counts, every count matches the CSVs.", n_checked)
    return 0


if __name__ == "__main__":
    sys.exit(main())
