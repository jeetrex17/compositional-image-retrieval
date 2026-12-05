"""Draw one tile per query from the two frozen SigLIP2 evaluation files."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


HERE = Path(__file__).resolve().parent
OUTCOMES = (
    ("Correct photo and box", "#14625e", ""),
    ("Right box available, other box chosen", "#a5c5c2", ""),
    ("Right box missing from proposals", "#c6c6c6", "////"),
    ("Source outside top five", "white", ""),
)


def outcome(row):
    if row["rank_whole"] > 5:
        return 3
    if row["crop_iou"] >= 0.5:
        return 0
    return 1 if row["oracle_iou"] >= 0.5 else 2


def draw_fixed_rank_chart(folder):
    study = json.loads((folder / "grounding-siglip2.json").read_text())
    top = study["rankings"]["whole"]["5"]
    labels = ("Highest detector confidence", "Highest text–crop score", "Best available box (oracle)")
    counts = [top[key]["joint_count"] for key in ("confidence", "crop", "oracle")]
    fig, ax = plt.subplots(figsize=(7.1, 1.13))
    fig.subplots_adjust(left=.30, right=.94, bottom=.04, top=.96)
    for row, (label, count) in enumerate(zip(labels, counts, strict=True)):
        ax.barh(row, top["source_count"], height=.32, color="#e5e8e8")
        ax.barh(row, count, height=.32, color="#14625e" if row == 1 else "#879696")
        ax.text(count + 1.4, row, str(count), va="center", fontsize=10)
        ax.text(-1.5, row, label, va="center", ha="right", fontsize=9.5)
    ax.set(xlim=(0, 110), ylim=(2.5, -.5))
    ax.set_axis_off()
    fig.savefig(HERE / "fixed-rank-boxes.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    folder = next(base for base in (HERE.parents[1] / "results/frontier",
                                     HERE.parent / "reports/results/frontier")
                  if base.is_dir())
    draw_fixed_rank_chart(folder)
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.85))
    fig.subplots_adjust(left=.008, right=.992, top=.91, bottom=.33, wspace=.12)
    for ax, title, filename in zip(
        axes, ("RefCOCOg", "Ref-Adv-s / Open Images"),
        ("grounding-siglip2.json", "refadv-grounding-siglip2.json"), strict=True
    ):
        rows = json.loads((folder / filename).read_text())["rows"]
        if len(rows) != 128:
            raise ValueError("The fixed layout requires 128 queries per gallery.")
        statuses = sorted(map(outcome, rows))
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
        for number, status in enumerate(statuses):
            y, x = divmod(number, 16)
            _, color, pattern = OUTCOMES[status]
            ax.add_patch(Rectangle((x, y), .84, .84, facecolor=color,
                                   edgecolor="#656565", hatch=pattern, linewidth=.35))
        ax.set(xlim=(-.12, 16), ylim=(8, -.15), aspect="equal")
        ax.set_axis_off()
        for i, (label, color, pattern) in enumerate(OUTCOMES):
            y = -.15 - i * .17
            ax.add_patch(Rectangle((0, y), .035, .073, transform=ax.transAxes,
                                   facecolor=color, hatch=pattern, edgecolor="#656565",
                                   linewidth=.45, clip_on=False))
            ax.text(.06, y + .035, label, transform=ax.transAxes, va="center", fontsize=8.7)
            ax.text(.99, y + .035, str(statuses.count(i)), transform=ax.transAxes,
                    va="center", ha="right", fontsize=10, fontweight="bold")
    fig.savefig(HERE / "gallery-tiles.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
