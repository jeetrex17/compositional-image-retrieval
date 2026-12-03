"""Draw the retrieval protocol and decompose the saved top-five SigLIP2 results."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
INK = "#25343C"
TEAL = "#22685F"
GRAY = "#526575"
PALE = "#EEF2F3"
GOLD = "#A96932"

mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})


def reports_path():
    # The source bundle has the figures and reports directories side by side.
    return next(
        p
        for p in (
            HERE.parents[1] / "results/frontier",
            HERE.parent / "reports/results/frontier",
        )
        if p.is_dir()
    )


def draw_person(ax, x, y):
    ax.add_patch(Circle((x, y + 10), 4, facecolor=GRAY, edgecolor="none"))
    ax.add_patch(
        FancyBboxPatch(
            (x - 6, y - 8),
            12,
            12,
            boxstyle="round,pad=0,rounding_size=3",
            facecolor=GRAY,
            edgecolor="none",
        )
    )


def draw_pipeline():
    fig, ax = plt.subplots(figsize=(6.5, 1.20))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 650), ylim=(0, 120), aspect="equal")
    ax.axis("off")
    stages = (
        (76, "Expression"),
        (232, "Rank photos"),
        (386, "Choose a region"),
        (557, "Evaluate"),
    )
    for x, label in stages:
        ax.text(
            x,
            109,
            label,
            ha="center",
            va="center",
            fontsize=9,
            weight="bold",
            color=INK,
        )
    for x in (147, 305, 464):
        ax.annotate(
            "",
            (x + 9, 63),
            (x - 9, 63),
            arrowprops={"arrowstyle": "-|>", "color": GRAY, "lw": 1.0},
        )
    ax.add_patch(
        FancyBboxPatch(
            (9, 41),
            128,
            43,
            boxstyle="round,pad=0,rounding_size=5",
            facecolor=PALE,
            edgecolor="none",
        )
    )
    ax.text(
        73,
        62,
        "“the person on\nthe right”",
        ha="center",
        va="center",
        fontsize=8.7,
        color=INK,
    )
    for i, width in enumerate((77, 62, 47), 1):
        y = 86 - 14 * i
        ax.text(173, y + 2, str(i), fontsize=7.3, ha="right", va="center", color=GRAY)
        ax.add_patch(
            Rectangle((181, y - 1), width, 6, color=TEAL if i == 2 else "#ADB9BF", lw=0)
        )
    ax.add_patch(Rectangle((342, 40), 90, 45, facecolor=PALE, edgecolor=GRAY, lw=0.7))
    for x in (363, 409):
        draw_person(ax, x, 57)
    ax.add_patch(Rectangle((397, 45), 24, 29, fill=False, edgecolor=TEAL, lw=1.5))
    ax.text(486, 72, "Source in top five?", fontsize=8, va="center", color=INK)
    ax.text(
        486, 52, "Box IoU ≥ 0.50?", fontsize=8, va="center", color=TEAL, weight="bold"
    )
    for x, label in zip(
        (76, 232, 386, 557),
        (
            "Example query",
            "Whole-image similarity",
            "Text–crop similarity",
            "Annotated source and box",
        ),
        strict=True,
    ):
        ax.text(x, 15, label, ha="center", va="center", fontsize=7.1, color=GRAY)
    fig.savefig(
        HERE / "retrieval-pipeline.pdf",
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def partition(path):
    result = json.loads(path.read_text())
    counts = [0, 0, 0, 0]
    for row in result["rows"]:
        if row["rank_whole"] > 5:
            outcome = 3
        elif row["crop_iou"] >= 0.50:
            outcome = 0
        elif row["oracle_iou"] >= 0.50:
            outcome = 1
        else:
            outcome = 2
        counts[outcome] += 1
    summary = result["rankings"]["whole"]["5"]
    joint = summary["crop"]["joint_count"]
    covered = summary["oracle"]["joint_count"]
    source = summary["source_count"]
    if counts != [joint, covered - joint, source - covered, result["queries"] - source]:
        raise ValueError(f"Per-query and aggregate outcome counts disagree in {path}.")
    return counts


def draw_outcomes(directory):
    panels = [
        ("RefCOCOg", "grounding-siglip2.json"),
        ("Ref-Adv-s / Open Images", "refadv-grounding-siglip2.json"),
    ]
    labels = (
        "Correct photo and box",
        "Wrong box selected",
        "No matching box retained",
        "Source outside top five",
    )
    colors = [TEAL, GOLD, GOLD, GRAY]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 1.60), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.275, right=0.975, bottom=0.21, top=0.82, wspace=0.17)
    for ax, (title, filename) in zip(axes, panels, strict=True):
        counts = partition(directory / filename)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E1E6E8", linewidth=0.5)
        y = list(range(4))
        ax.barh(y, counts, height=0.56, color=colors)
        for row, count in enumerate(counts):
            ax.text(
                count + 2.4,
                row,
                str(count),
                ha="left",
                va="center",
                fontsize=8.1,
                weight="bold",
                color=INK,
            )
        ax.set(ylim=(3.55, -0.55), xlim=(0, 81), xticks=[0, 20, 40, 60, 80], yticks=y)
        ax.set_yticklabels(labels, fontsize=7.9, color=INK)
        ax.set_title(title, loc="left", fontsize=9, weight="bold", color=INK, pad=4)
        ax.tick_params(axis="both", length=0, pad=4, colors=GRAY)
        ax.tick_params(axis="x", labelsize=7.2)
        ax.spines[:].set_visible(False)
    fig.text(0.625, 0.01, "Number of queries", ha="center", fontsize=7.5, color=GRAY)
    fig.savefig(
        HERE / "gallery-failure-decomposition.pdf",
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    draw_pipeline()
    draw_outcomes(reports_path())
