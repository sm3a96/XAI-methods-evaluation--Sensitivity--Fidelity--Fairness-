#!/usr/bin/env python
"""
Numbers the manuscript may state without a CSV behind them, each with a reason.

This is the only escape hatch in `check_prose_numbers.py`. Every entry is a
design constant, a declared threshold or a piece of LaTeX arithmetic -- never a
result. A result that cannot be traced to a CSV is a defect, not an exemption,
so nothing gets added here to silence a failing check.
"""

# Values allowed anywhere in the manuscript. (value, reason)
DESIGN_CONSTANTS = [
    # --- declared evaluation thresholds (Section 4.3) ---
    (0.05, "MAD stability threshold, and the fidelity perturbation sigma"),
    (0.90, "CS stability threshold"),
    (0.02, "SD stability threshold"),
    (0.85, "fidelity acceptance criterion under discussion"),
    (0.92, "strict CS cut-off in the +-20% threshold-robustness check"),
    (0.88, "relaxed CS cut-off in the +-20% threshold-robustness check"),
    (0.01, "sensitivity perturbation sigma"),
    (0.95, "confidence level for intervals"),
    (0.001, "significance level quoted in the statistics sections"),
    (0.04, "strict MAD cut-off, 0.05 less 20%"),
    (0.06, "relaxed MAD cut-off, 0.05 plus 20%"),
    (0.016, "strict SD cut-off, 0.02 less 20%"),
    (0.024, "relaxed SD cut-off, 0.02 plus 20%"),
    (0.00156, "Bonferroni threshold, 0.05 over 32 tests"),
    # --- Cohen's d interpretation scale ---
    (0.2, "Cohen's d scale boundary, negligible/small"),
    (0.5, "Cohen's d scale boundary, small/medium"),
    (0.8, "Cohen's d scale boundary, medium/large"),
    (1.2, "Cohen's d scale boundary, large/very large"),
    # --- protocol constants ---
    (42, "random seed"),
    (50, "perturbations per instance in the sensitivity protocol"),
    (100, "fit and evaluation neighbourhood size; also the rare-class cut-off"),
    (70, "train split percentage"),
    (30, "test split percentage"),
    (20, "+-20% threshold variation"),
    (5, "top-5 features reported"),
    (10, "top-10 features reported"),
    (0.75, "LIME kernel-width multiplier under discussion"),
    # --- study design counts ---
    (2, "two datasets; also two XAI methods"),
    (3, "three evaluation dimensions; also SIMARGL class count"),
    (4, "four detectors"),
    (8, "eight model-dataset cells"),
    (11, "CICIDS-2017 class count"),
    (16, "exponent bound on reported Wilcoxon p-values"),
    (32, "model-feature robustness tests (4 models x 4 features x 2 datasets)"),
    (1, "ordinal and unit references"),
    (0, "zero"),
]

# (regular expression on the surrounding text, reason). A match exempts EVERY
# number on that line, so these rules must only ever fire on lines that carry no
# results at all. Anything narrower -- a citation key, a dataset name, a
# \multirow span -- is removed by the strip patterns in check_prose_numbers.py
# instead, which leaves the rest of the line under the gate.
CONTEXT_RULES = [
    (r"^\s*\\(?:documentclass|usepackage|newcommand|renewcommand|definecolor|geometry|"
     r"journal|biboptions|bibliographystyle|setcounter|pagestyle|makeatletter|makeatother)",
     "preamble"),
    (r"^\s*\\(?:section|subsection|subsubsection|paragraph)\*?\{", "section heading"),
]

# Exact one-off allowances: (value, substring that must appear on the line, reason).
# The only numbers in the paper that are neither a design constant nor a result.
LINE_EXEMPTIONS = [
    (78, "features we exclude", "CICIDS-2017 released feature count"),
    (22.04, "Ubuntu", "operating system version"),
    (156, "hardware", "RAM in GB"),
    (10900, "hardware", "CPU model"),
    (3, "15 instances per class", "splits of the per-class run, rev_extra.py"),
    (15, "15 instances per class", "instances per class, rev_extra.py"),
]
