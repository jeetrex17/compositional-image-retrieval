"""Rebuild the figure from both returned-box audits."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
BUNDLED = HERE.parent / "reports" / "results" / "transfer"
DATA = BUNDLED if BUNDLED.exists() else HERE.parents[1] / "results" / "transfer"
STATES = (
    ("selected_confirmed", "Displayed boxes confirmed", "#176462"),
    ("alternative_only", "Other retained boxes confirmed", "#e4b178"),
    ("no_compatible_retained", "No confirmed assignment", "#dadede"),
)


def main():
    fig, ax = plt.subplots(figsize=(6.1, 1.78), layout="constrained")
    for row, gallery in enumerate(("coco", "voc")):
        path = DATA / f"witness-alternatives-{gallery}.json"
        counts = json.loads(path.read_text())["counts"]
        positive = json.loads((DATA / f"witness-{gallery}.json").read_text())["overall"]["counts"]["positive"]
        if positive != sum(counts.values()):
            raise ValueError(f"Inconsistent positive count for {gallery}")
        offset = 0
        for key, _, color in STATES:
            width = counts[key]
            ax.barh(row, width, left=offset, color=color, height=.62)
            ax.text(offset + width / 2, row, str(width), va="center", ha="center",
                    color="white" if key == "selected_confirmed" else "#1c2929", size=9)
            offset += width
    ax.set(yticks=[0, 1], yticklabels=["COCO", "VOC"], xlim=(0, 116), xticks=[0, 25, 50, 75, 100],
           xlabel="Annotation-positive results in the top ten")
    ax.invert_yaxis()
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(length=0, pad=4, labelsize=8)
    ax.xaxis.label.set_size(8)
    fig.legend(handles=[Patch(color=c, label=s) for _, s, c in STATES], loc="outside upper center",
               ncols=3, frameon=False, fontsize=7.1, columnspacing=.85, handlelength=1)
    fig.savefig(HERE / "witness.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
