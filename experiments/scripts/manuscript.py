"""Read the LaTeX source of the paper as one text, joining any section files it inputs."""
import os
import re

# the LaTeX source is not part of this repository; point MANUSCRIPT at it
MAIN = os.path.abspath(os.environ.get("MANUSCRIPT", "manuscript.tex"))
PAPER = os.path.dirname(MAIN)
_INPUT = re.compile(r"^\s*\\input\{(sections/[^}]+)\}\s*$")


def section_files(path=MAIN):
    """The section files the main file uses, in order. A missing file raises."""
    folder = os.path.dirname(os.path.abspath(path))
    names = [m.group(1) for m in map(_INPUT.match, _lines(path)) if m]
    return [os.path.join(folder, n if n.endswith(".tex") else n + ".tex") for n in names]


def _lines(path):
    text = open(path, encoding="utf-8").read()
    return text.split("\n")


def _joined(path):
    sections = iter(section_files(path))
    out = []
    for i, line in enumerate(_lines(path), start=1):
        if not _INPUT.match(line):
            out.append((line, f"{os.path.basename(path)}:{i}"))
            continue
        sec = next(sections)
        body = _lines(sec)
        if body[-1] == "":            # the newline that ends the file is not a line
            body.pop()
        out += [(l, f"sections/{os.path.basename(sec)}:{j}")
                for j, l in enumerate(body, start=1)]
    return out


def read(path=MAIN):
    return "\n".join(line for line, _ in _joined(path))


def where(lineno, path=MAIN):
    """'sections/4_evaluation.tex:120' for a 1-based line of the joined text."""
    return _joined(path)[lineno - 1][1]
