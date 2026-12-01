"""Regenerate results.pdf with Python 3 and Matplotlib from saved pair scores."""

from collections import Counter
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "reports" / "results" / "scenes"
if not DATA.is_dir():
    DATA = HERE.parents[1] / "results" / "scenes"
OUTCOMES = ("wins", "ties", "losses")
COLORS = ("#176462", "#DADDDD", "#BA694A")
# Order from global and detected features to the renderer-supplied box control.
METHODS = (
    ("SigLIP2", "Whole image", "fasterrcnn", "siglip2"),
    ("Faster R-CNN", "Independent", "fasterrcnn", "detector_independent"),
    ("", "Shared", "fasterrcnn", "detector_bound"),
    ("OWLv2", "Independent", "owlv2", "detector_independent"),
    ("", "Shared", "owlv2", "detector_bound"),
    ("Renderer boxes", "Independent", "fasterrcnn", "oracle_independent"),
    ("", "Shared", "fasterrcnn", "oracle_bound"),
)


def load_results():
    evidence = {}
    identifiers = None
    for detector in ("fasterrcnn", "owlv2"):
        stem = f"balanced-{detector}"
        rows = [
            json.loads(line)
            for line in (DATA / f"{stem}-pairs.jsonl").read_text().splitlines()
        ]
        row_ids = [r["pair_id"] for r in rows]
        if len(set(row_ids)) != 240 or len(rows) != 240:
            raise ValueError(f"Expected 240 distinct held-out pairs in {stem}")
        if identifiers is not None and set(row_ids) != identifiers:
            raise ValueError("Detector evaluations use different pairs")
        identifiers = set(row_ids)
        summary = json.loads((DATA / f"{stem}.json").read_text())
        evidence[detector] = (rows, summary["overall"]["scores"])

    counts = []
    for _, _, detector, method in METHODS:
        rows, summary = evidence[detector]
        outcomes = Counter()
        for row in rows:
            positive, negative = row[method]
            if positive > negative:
                outcomes["wins"] += 1
            elif positive == negative:
                outcomes["ties"] += 1
            else:
                outcomes["losses"] += 1
        actual = [outcomes[k] for k in OUTCOMES]
        if actual != [summary[method][k] for k in OUTCOMES]:
            raise ValueError(f"Pair outcomes and reported counts differ for {method}")
        counts.append(actual)
    return counts


def main():
    counts = load_results()
    mpl.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}
    )
    fig = plt.figure(figsize=(6.2, 2.15))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(-0.78, 7.55))
    ax.axis("off")

    left, width = 0.385, 0.390
    numeric_columns = (0.815, 0.89, 0.967)
    text_style = {"color": "#222625", "va": "center"}
    title_style = {**text_style, "fontweight": "bold", "fontsize": 7.7}
    ax.text(0.012, 7.15, "Input", **title_style)
    ax.text(0.205, 7.15, "Scoring rule", **title_style)
    ax.text(left, 7.15, "Share of held-out pairs", **title_style)
    for x, name, color in zip(numeric_columns, ("Win", "Tie", "Loss"), COLORS):
        ax.text(x, 7.15, name, ha="center", **title_style)
        ax.plot([x - 0.021, x + 0.021], [6.83, 6.83], lw=2.3, color=color)

    ys = (6.27, 5.28, 4.49, 3.48, 2.69, 1.68, 0.89)
    for (label, rule, _, _), y, totals in zip(METHODS, ys, counts):
        ax.text(0.012, y, label, **text_style)
        ax.text(0.205, y, rule, **text_style)
        pos = left
        for value, x, color in zip(totals, numeric_columns, COLORS):
            extent = width * value / sum(totals)
            ax.barh(y, extent, height=0.49, left=pos, color=color, lw=0)
            ax.text(x, y, str(value), ha="center", **text_style)
            pos += extent

    for y in (5.78, 3.99, 2.18):
        ax.plot([0.01, 0.99], [y, y], lw=0.38, color="#D1D3D2")
    ax.plot([left, left + width], [0.31, 0.31], lw=0.5, color="#979B99")
    for frac in (0, 0.5, 1):
        x = left + width * frac
        ax.plot([x, x], [0.17, 0.31], lw=0.5, color="#979B99")
        ax.text(x, -0.13, f"{frac:.0%}", ha="center", fontsize=7, **text_style)

    fig.savefig(
        HERE / "results.pdf",
        metadata={
            "Title": "Held-out counterfactual pair outcomes",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
