#!/usr/bin/env python
"""
Match every numeric token in the manuscript's prose against the CSVs.

A number in the live text is a
failure unless it either rounds to a value in `prose_registry` at the precision
it was printed, or appears in `prose_exemptions` with a stated reason.

Generated table blocks are skipped -- `make_floats.py` owns those, and
`check_consistency.py` already proves they came from the CSVs. What is checked
is everything a human typed: prose, captions outside generated blocks, and the
hand-written tables.

Usage:
    python check_prose_numbers.py            # report and exit 1 on any failure
    python check_prose_numbers.py --summary  # counts only
"""
import argparse
import logging
import os
import re
import sys

import numpy as np

import prose_exemptions as EX
import prose_registry

log = logging.getLogger("prose")

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_GEN = os.path.dirname(_SCRIPTS)
sys.path.insert(0, _SCRIPTS)
import manuscript  # joins the section files

TEX = manuscript.MAIN

# A p-value with an exponent below this cannot come from the sample sizes this
# study uses.
P_EXPONENT_FLOOR = -16

# Comma-grouped integers must be matched whole: "132,000" tokenised as "132" and
# "000" is both a false failure and a way for a wrong total to slip through.
_NUMBER = re.compile(r"(?<![\w.\\])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)")
_SCI = re.compile(r"(\d+(?:\.\d+)?)\s*\\times\s*10\^\{(-?\d+)\}")
_POW = re.compile(r"10\^\{(-?\d+)\}")

# LaTeX fragments whose numbers are never claims.
_STRIP = [
    re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}"),
    re.compile(r"\\(?:cite|ref|eqref|autoref|label|url|href|input|bibliography)\{[^}]*\}"),
    re.compile(r"\\(?:multirow|multicolumn)\{[^}]*\}(?:\{[^}]*\})*"),
    re.compile(r"\\(?:cline|cmidrule)(?:\([^)]*\))?\{[^}]*\}"),
    re.compile(r"\\(?:vspace|hspace|resizebox|scalebox|setlength|arraystretch)"
               r"(?:\{[^}]*\})*(?:\[[^\]]*\])?"),
    re.compile(r"\\begin\{tabular\}\{[^}]*\}"),
    re.compile(r"\d*\.?\d*\\(?:linewidth|textwidth|columnwidth|baselineskip|mm|cm|pt|em|ex)"),
    re.compile(r"CICIDS-?2017|SIMARGL-?2022|CICIoV-?2024|CICIoT-?2023|5G-NIDD"),
    re.compile(r"\\label\[[^\]]*\]"),
]


def load_live_lines(path):
    """
    Manuscript lines a human is responsible for, with original line numbers.

    Drops comment lines and the rows between the GENERATED markers, because
    `check_consistency.py` compares those rows with a fresh build. The captions
    inside the blocks are written by hand, so they stay.
    """
    raw = manuscript.read(path).split("\n")
    out, in_generated, in_caption = [], False, False
    for i, line in enumerate(raw, start=1):
        stripped = line.lstrip()
        if re.match(r"%+>+ GENERATED ", stripped):
            in_generated = True
            continue
        if re.match(r"%+<+ END ", stripped):
            in_generated = False
            continue
        if stripped.startswith("%"):
            continue
        if in_generated:
            in_caption = (in_caption or "\\caption{" in line) and "\\label{" not in line
            if not in_caption:
                continue
        out.append((i, line))
    return out


def strip_latex(line):
    for pat in _STRIP:
        line = pat.sub(" ", line)
    return line


def context_exempt(line):
    for pattern, reason in EX.CONTEXT_RULES:
        if re.search(pattern, line):
            return reason
    return None


# What a sentence is talking about -> which registry labels may satisfy it.
#
# Without this, matching is far too generous: the registry holds a thousand values
# and any two-decimal percentage will hit one of them by chance. A mutation test
# proved it -- changing a reported accuracy from 99.89% to 99.99% passed, because
# 99.99 matched a cosine similarity of 0.9999. A number claimed about accuracy has
# to be matched against accuracy.
TOPICS = [
    (r"\baccurac|\baccurate\b", ["accuracy", "permutation"]),
    (r"\bprecision\b", ["precision"]),
    (r"\brecall\b", ["recall"]),
    (r"\bF1\b|F1 Score", ["f1"]),
    (r"cosine similarit|\bCS\b|\\mathrm\{CS\}", ["CS", "floor", "stable", "pass%"]),
    (r"\bMAD\b|absolute deviation", ["MAD"]),
    (r"standard deviation|\bSD\b", ["SD", "sd"]),
    (r"distributional fidelit|\bDF\b", ["DF"]),
    (r"\bfidelit|surrogate|neighbourhood fidelit|neighborhood fidelit|\bTVF\b|\bKL\b", ["NF", "fidelity", "DF", "TVF", "KL"]),
    (r"stabilit|\bstable\b", ["stable", "CS", "pass%"]),
    (r"effect size|Cohen|\bd_z\b|d_\{z\}", ["d_z"]),
    (r"Spearman|correlat", ["rho"]),
    (r"permutation importance|\brank(?:s|ed|ing)?\b", ["rank", "permutation"]),
    (r"reproducibility floor|self-similarit", ["floor"]),
    (r"advantage", ["advantage", "adv"]),
    (r"drop|importance", ["permutation", "single-feature"]),
    (r"points on average|predicted probability|probability by", ["moves"]),
    (r"of (?:these|the|its) (?:\w+ )*predictions|changes more than", ["changed predictions", "moves"]),
    (r"negative output|below zero", ["negative output"]),
    (r"truncat", ["truncated"]),
    (r"\bMB\b|peak memory", ["peak memory"]),
    (r"overlap|also occur|identical feature values", ["overlap", "top5"]),
    (r"times faster|\bms\b", ["runtime"]),
]

# Labels that answer a question about scale rather than about a metric, so they
# stay claimable whatever the sentence is discussing.
NEUTRAL = re.compile(r"\bn\b|\bn per|\bK\b|\bcount|\bsize\b|\bsigma\b|\blevel\b|evaluations|test-set|baseline|"
                     r"settings|TOTAL|total|raw|release|cleaned|used|\btest\b|feature count")


# Registry labels are prefixed by dataset. A sentence that names one capture may
# not be satisfied by the other capture's value -- without this, swapping
# CICIDS-2017's decision-tree accuracy for SIMARGL-2022's passes, because both are
# real accuracies.
DATASET_WORDS = {"cicids": r"CICIDS-?\s?2017", "simargl": r"SIMARGL-?\s?2022"}

# Same idea one level down: a claim about Random Forest may not be satisfied by
# the Decision Tree's value. The patterns are deliberately generous -- naming a
# model the sentence does not really discuss only weakens the filter, whereas
# missing one the sentence does discuss would fail a correct number.
MODEL_WORDS = {
    "DT": r"\bDTs?\b|tree[- ](?:based|models?)|\btrees\b|decision[- ]tree|single tree",
    "LR": r"\bLR\b|logistic regression|linear (?:model|detector|regression)",
    "RF": r"\bRF\b|tree[- ](?:based|models?)|\btrees\b|random forest|tree ensemble",
    "XGB": r"\bXGB\b|tree[- ](?:based|models?)|\btrees\b|XGBoost|gradient[- ]boost",
}
_LABEL_MODEL = re.compile(r"^[a-z]+/(DT|LR|RF|XGB)\b")


def topics_for(sentence):
    """Label fragments a number in this sentence is allowed to match."""
    allowed = []
    for pattern, labels in TOPICS:
        if re.search(pattern, sentence, re.I):
            allowed.extend(labels)
    return allowed


def datasets_for(sentence):
    """Which captures this sentence is about; empty means it does not say."""
    return [ds for ds, pattern in DATASET_WORDS.items()
            if re.search(pattern, sentence, re.I)]


def models_for(sentence):
    """Which detectors this sentence is about; empty means it does not say."""
    return [m for m, pattern in MODEL_WORDS.items()
            if re.search(pattern, sentence, re.I)]


def _constants():
    """
    Declared constants, keyed at both scales.

    A threshold stated as 0.85 in one sentence is stated as 85% in the next, so a
    constant is claimable in either form or the gate reports the same declared
    value as a defect half the time it appears.
    """
    out = {}
    for v, reason in EX.DESIGN_CONSTANTS:
        out[round(float(v), 6)] = reason
        out[round(float(v) * 100, 6)] = reason + " (as %)"
    return out


def check_pvalues(lines, registry):
    """p-values no test here could produce, and p-values that match no computed one at their printed precision."""
    known = [p for p, _, _ in registry._pvalues]
    problems = []
    for lineno, line in lines:
        clean = strip_latex(line)
        exps = [int(e) for _, e in _SCI.findall(clean)]
        exps += [int(e) for e in _POW.findall(clean)]
        for e in exps:
            if e < P_EXPONENT_FLOOR:
                problems.append((lineno, e, line.strip()))
        for mant, e in _SCI.findall(clean):
            half = 0.5 * 10 ** -(len(mant.split(".")[1]) if "." in mant else 0)
            if not any(abs(p / 10 ** int(e) - float(mant)) <= half + 1e-9 for p in known):
                problems.append((lineno, int(e), f"{mant}e{e} matches no computed p-value: " + line.strip()))
    return problems


def check_numbers(lines, registry, constants):
    """Every numeric token that no CSV can account for."""
    problems = []
    for lineno, line in lines:
        reason = context_exempt(line)
        if reason:
            continue
        clean = strip_latex(line)
        clean = _SCI.sub(" ", clean)
        clean = _POW.sub(" ", clean)
        for match in _NUMBER.finditer(clean):
            text = match.group(1)
            value = float(text.replace(",", ""))
            decimals = len(text.split(".")[1]) if "." in text else 0
            if round(value, 6) in constants:
                continue
            if any(value == v and sub in line for v, sub, _ in EX.LINE_EXEMPTIONS):
                continue
            hits = registry.match(value, decimals)
            sentence = sentence_of(line, text)
            allowed = topics_for(sentence)
            if allowed:
                hits = [h for h in hits
                        if any(a in h[1] for a in allowed)
                        or NEUTRAL.search(h[1])]
            named = datasets_for(sentence)
            if named:
                hits = [h for h in hits
                        if any(h[1].startswith(ds) for ds in named)
                        or not any(h[1].startswith(d) for d in DATASET_WORDS)]
            models = models_for(sentence)
            if models:
                hits = [h for h in hits
                        if (_LABEL_MODEL.match(h[1]) or [None])[0] is None
                        or _LABEL_MODEL.match(h[1]).group(1) in models]
            if hits:
                continue
            problems.append((lineno, text, value, line.strip(), registry.nearest(value)))
    return problems


def sentence_of(line, token):
    """The clause around a token, for a readable report."""
    body = re.sub(r"\\new\{|\\rev\{|\\textbf\{|\\emph\{|\\mathbf\{|[{}$]", "", line).strip()
    parts = re.split(r"(?<=[.;])\s+", body)
    for part in parts:
        if token in part:
            return part.strip()
    return body[:160]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", action="store_true", help="counts only")
    ap.add_argument("--tex", default=TEX)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    registry = prose_registry.build()
    constants = _constants()
    lines = load_live_lines(args.tex)

    log.info("=" * 72)
    log.info("PROSE NUMBER GATE")
    log.info("=" * 72)
    log.info("manuscript : %s", os.path.basename(args.tex))
    log.info("live lines : %d (comments and generated blocks excluded)", len(lines))
    log.info("registry   : %d claimable values from %s/results",
             len(registry), os.path.basename(_GEN))

    bad_p = check_pvalues(lines, registry)
    bad_n = check_numbers(lines, registry, constants)

    log.info("")
    log.info("[A] p-values below 10^%d or without a computed value behind them: %d",
             P_EXPONENT_FLOOR, len(bad_p))
    if bad_p and not args.summary:
        for lineno, e, text in bad_p:
            log.info("    %-34s  10^%-5d  %s", manuscript.where(lineno, args.tex), e, text[:110])

    log.info("")
    log.info("[B] numeric tokens with no CSV behind them: %d", len(bad_n))
    if bad_n and not args.summary:
        current = None
        for lineno, text, value, line, near in bad_n:
            if lineno != current:
                log.info("")
                log.info("  %s: %s", manuscript.where(lineno, args.tex), sentence_of(line, text)[:150])
                current = lineno
            near_s = "; ".join(f"{c:.4g} = {lab}" for c, lab, _ in near)
            log.info("      %-10s  nearest claimable: %s", text, near_s or "(nothing close)")

    log.info("")
    log.info("=" * 72)
    total = len(bad_p) + len(bad_n)
    if total:
        log.info("GATE FAILED -- %d problem(s): %d wrong p-values, %d untraceable numbers",
                 total, len(bad_p), len(bad_n))
        return 1
    log.info("GATE PASSED -- every prose number traces to a CSV or a declared constant.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
