#!/usr/bin/env python3
"""The bar chart of the five controllers (Figure 5.3 of the thesis).

Draws figures/11_arrived_bars.pdf: the drones that arrived, in %, for each
number of drones in the maze, in Gazebo and in MuJoCo. The numbers are the
ones of tables 23 and 25 of make_tables.py.

It is drawn with LaTeX (TikZ) and not with matplotlib like the other figures,
so that its letters are the ones of the thesis. It needs a LaTeX compiler,
pdflatex or tectonic, with the fonts of the thesis (newpx).

Usage:
  python3 results/make_arrived_figure.py                     # pdflatex
  python3 results/make_arrived_figure.py --latex tectonic
"""

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import make_tables as data  # noqa: E402

NAME = "11_arrived_bars"
# The colours of make_figures.py, the names of the thesis, and the width of
# each name in the legend (cm).
CONTROLLERS = {
    "flying straight": ("2A78D6", "Flying straight", 2.6),
    "single-drone policy": ("EB6834", "Single-drone policy", 3.35),
    "final policy": ("1BAF7A", "Final policy", 2.4),
    "with safety layer": ("EDA100", "With safety layer", 3.1),
    "full system": ("E87BA4", "Full system", 2.0),
}
WIDTH = 13.9       # cm, the text width of the thesis
LEFT = 0.95        # cm, room for the numbers of the y axis
HEIGHT = 2.8       # cm, 0 to 100%


def shares():
    """({controller: {drones: % arrived}} for Gazebo, the same for MuJoCo)."""
    gazebo = {name: [(d["k"], d["outcome"]) for d in drones.values()]
              for name, drones in data.five_gazebo().items()}
    out = []
    for flights in (gazebo, data.five_mujoco()):
        share = {}
        for name, fs in flights.items():
            flown = Counter(k for k, _ in fs)
            reached = Counter(k for k, outcome in fs if outcome == "reached")
            share[name] = {k: 100 * reached[k] / flown[k] for k in flown}
        out.append(share)
    return out


def panel(share, y0, title, bar, gap, labels):
    """One chart as TikZ lines, its x axis at height y0 (cm)."""
    counts = sorted({k for by_k in share.values() for k in by_k})
    group = (WIDTH - LEFT) / len(counts)
    above = 0.32 if labels else 0.1
    out = [rf"\node[anchor=south west,ink,font=\small] at "
           rf"({LEFT - 0.12},{y0 + HEIGHT + above}) {{{title}}};"]
    for tick in (0, 25, 50, 75, 100):
        y = y0 + HEIGHT * tick / 100
        color, line = ("axis", 0.6) if tick == 0 else ("grid", 0.4)
        out.append(rf"\draw[{color},line width={line}pt] ({LEFT},{y:.4f}) -- ({WIDTH},{y:.4f});")
        out.append(rf"\node[anchor=east,inkb,font=\footnotesize] at "
                   rf"({LEFT - 0.02},{y:.4f}) {{{tick}}};")
    out.append(rf"\node[rotate=90,inkb,font=\footnotesize] at "
               rf"(0.2,{y0 + HEIGHT / 2}) {{arrived (\%)}};")
    for i, k in enumerate(counts):
        here = [c for c in CONTROLLERS if k in share[c]]
        x = LEFT + group * (i + 0.5) - (len(here) * bar + (len(here) - 1) * gap) / 2
        for c in here:
            value = share[c][k]
            y = y0 + HEIGHT * value / 100
            color = CONTROLLERS[c][0]
            out.append(rf"\fill[c{color}] ({x:.4f},{y0}) rectangle ({x + bar:.4f},{y:.4f});")
            if labels:
                out.append(rf"\node[anchor=south,inner sep=1.2pt,ink,"
                           rf"font=\fontsize{{6.5}}{{7}}\selectfont] at "
                           rf"({x + bar / 2:.4f},{y:.4f}) {{{math.floor(value + 0.5)}}};")
            x += bar + gap
        out.append(rf"\node[anchor=north,inkb,font=\footnotesize] at "
                   rf"({LEFT + group * (i + 0.5):.4f},{y0 - 0.02}) {{{k}}};")
    out.append(rf"\node[anchor=north,inkb,font=\footnotesize] at "
               rf"({(LEFT + WIDTH) / 2},{y0 - 0.36}) {{drones in the maze}};")
    return out


def latex_source():
    gazebo, mujoco = shares()
    upper = HEIGHT + 1.45
    lines = panel(mujoco, 0, "MuJoCo", 0.21, 0.03, labels=False)
    lines += panel(gazebo, upper, "Gazebo", 0.5, 0.05, labels=True)
    y, x = upper + HEIGHT + 1.0, 0.2
    for color, name, width in CONTROLLERS.values():
        lines.append(rf"\fill[c{color}] ({x},{y - 0.09}) rectangle ({x + 0.28},{y + 0.11});")
        lines.append(rf"\node[anchor=west,ink,font=\footnotesize,inner sep=2.5pt] at "
                     rf"({x + 0.28},{y}) {{{name}}};")
        x += width
    bottom, top = -0.82, y + 0.48
    colors = "\n".join(rf"\definecolor{{c{c}}}{{HTML}}{{{c}}}"
                       for c, _, _ in CONTROLLERS.values())
    return rf"""\documentclass[11pt]{{book}}
\usepackage[utf8]{{inputenc}}\usepackage{{tikz}}\usepackage{{newpxtext,newpxmath}}
\usepackage[paperwidth={WIDTH:.3f}cm,paperheight={top - bottom:.3f}cm,margin=0cm]{{geometry}}
{colors}
\definecolor{{ink}}{{HTML}}{{0B0B0B}}\definecolor{{inkb}}{{HTML}}{{52514E}}
\definecolor{{grid}}{{HTML}}{{E1E0D9}}\definecolor{{axis}}{{HTML}}{{8F8D84}}
\pagestyle{{empty}}\parindent=0pt\topskip=0pt
\begin{{document}}%
\begin{{tikzpicture}}[remember picture,overlay,shift={{(current page.south west)}},yshift={-bottom:.3f}cm]
{chr(10).join(lines)}
\end{{tikzpicture}}
\end{{document}}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--latex", default="pdflatex",
                    help="the compiler, pdflatex (default) or tectonic")
    args = ap.parse_args()
    if not shutil.which(args.latex):
        raise SystemExit(f"{args.latex} not found, see --latex")
    tectonic = Path(args.latex).name == "tectonic"
    with tempfile.TemporaryDirectory() as tmp:
        tex = Path(tmp) / f"{NAME}.tex"
        tex.write_text(latex_source())
        command = [args.latex] + ([] if tectonic else ["-interaction=nonstopmode"])
        # The place of the page is only known in the second run of pdflatex;
        # tectonic repeats by itself.
        for _ in range(1 if tectonic else 2):
            done = subprocess.run(command + [tex.name], cwd=tmp, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if not tex.with_suffix(".pdf").exists():
            raise SystemExit(done.stdout[-2000:])
        out = HERE / "figures" / f"{NAME}.pdf"
        shutil.copy(tex.with_suffix(".pdf"), out)
    print(f"-> {out}")
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-r", "200", "-png", "-singlefile", str(out),
                        str(out.with_suffix(""))], check=True)
        print(f"-> {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
