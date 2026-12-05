"""Draw two schematic scenes with the same detections and different spatial bindings."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

INK = "#202626"
TEAL = "#216666"
GRAY = "#596261"
LIGHT = "#b3bcb9"
FONT = "DejaVu Sans"


def draw_object(ax, name, x):
    """Small line drawings identify object classes independently of the labels."""
    def line(points, width=1.8, color=INK):
        xx, yy = zip(*[(x + a, 0.06 + b) for a, b in points])
        ax.plot(xx, yy, color=color, lw=width, solid_capstyle="round",
                solid_joinstyle="round", zorder=3)

    if name.startswith("Person"):
        ax.add_patch(Circle((x, .50), .10, color=INK))
        line([(0, .29), (0, -.04)], 3.2)
        line([(-.19, .09), (-.09, .27), (.08, .27), (.18, .10)])
        line([(-.14, -.30), (0, -.03), (.14, -.30)], 2.3)
    elif name == "Bicycle":
        for dx in (-.27, .28):
            ax.add_patch(Circle((x + dx, -.05), .15, fill=False, ec=INK, lw=1.3))
        line([(-.27, -.11), (-.11, .12), (0, -.11), (-.27, -.11)], 1.3)
        line([(0, -.11), (.18, .14), (-.11, .12), (-.16, .22)], 1.3)
        line([(.28, -.11), (.15, .26), (.26, .26)], 1.3)
        line([(-.23, .22), (-.10, .22)], 1.3)
    else:
        outline = [(-.36, .10), (-.20, .04), (-.03, .07), (.11, .11),
                   (.15, .28), (.22, .22), (.34, .20), (.40, .12),
                   (.29, .075), (.20, .085), (.18, -.08), (.13, -.12),
                   (.13, -.28), (.07, -.28), (.045, -.10),
                   (-.11, -.11), (-.20, -.26), (-.27, -.26),
                   (-.23, -.07), (-.29, -.04), (-.36, .00), (-.44, .17)]
        ax.add_patch(Polygon([(x + a, .1 + b) for a, b in outline],
                             closed=True, facecolor=INK, edgecolor="none"))


def relation(ax, start, end, top):
    y_base, y_rail = (.69, .94) if top else (-.56, -.82)
    color = TEAL if top else INK
    ax.plot([start, start, end], [y_base, y_rail, y_rail], lw=1.3, color=color)
    ax.add_patch(FancyArrowPatch((end, y_rail), (end, y_base),
                                 arrowstyle="-|>", mutation_scale=8,
                                 lw=1.3, color=color, shrinkA=0, shrinkB=0))
    ax.text((start + end) / 2, y_rail + (.08 if top else -.09), "left of",
            ha="center", va="bottom" if top else "top", color=color, fontsize=8)


def scene(ax, labels, title, finding, shared):
    positions = {label: index * 1.14 for index, label in enumerate(labels)}
    ax.set(xlim=(-.60, 4.00), ylim=(-1.74, 1.72), aspect="equal")
    ax.axis("off")
    ax.text(-.56, 1.62, title, fontsize=12, weight="bold", ha="left", va="top")
    for label, x in positions.items():
        ax.add_patch(Rectangle((x - .49, -.52), .98, 1.17,
                               linewidth=.8, edgecolor=LIGHT, facecolor="#f6f8f7"))
        draw_object(ax, label, x)
        ax.text(x, -.38, label, fontsize=7.8, ha="center", va="center")
    person_for_dog = "Person A" if shared else "Person B"
    relation(ax, positions["Dog"], positions[person_for_dog], top=True)
    relation(ax, positions["Person A"], positions["Bicycle"], top=False)
    ax.text(-.56, -1.23, finding, va="top", fontsize=9, color=INK)
    ax.text(-.56, -1.53, f"Independent score  1     Shared score  {int(shared)}",
            va="top", fontsize=8.4, color=INK, weight="bold")


def main():
    plt.rcParams.update({"font.family": FONT, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.25))
    fig.subplots_adjust(left=.018, right=.987, top=.96, bottom=.12, wspace=.14)
    scene(axes[0], ["Dog", "Person A", "Bicycle", "Person B"], "One person fits both clues",
          "A is right of the dog and left of the bicycle.", True)
    scene(axes[1], ["Person A", "Bicycle", "Dog", "Person B"], "Each clue picks a different person",
          "B is right of the dog. A is left of the bicycle.", False)
    fig.text(.026, .03, "Schematic detections. Each box has unit confidence; horizontal extents do not overlap.",
             ha="left", fontsize=8.6, color=GRAY)
    fig.savefig(Path(__file__).with_name("spatial-binding.pdf"),
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
