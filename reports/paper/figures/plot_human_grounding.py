"""Plot the paired changes in similarity when each of two objects is hidden."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    here = Path(__file__).resolve().parent
    results = next(path for path in (
        here.parents[1] / "results" / "frontier",
        here.parent / "reports" / "results" / "frontier",
    ) if path.is_dir())
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.65), sharex=True, sharey=True)
    for ax, encoder in zip(axes, ("tinyclip", "siglip2"), strict=True):
        data = json.loads((results / f"intervention-{encoder}.json").read_text())
        scores = np.asarray(data["methods"]["grey"]["score_matrices"])
        x = scores[:, 0, 1] - scores[:, 0, 0]
        y = scores[:, 1, 0] - scores[:, 1, 1]
        ax.axhline(0, color=".5", linewidth=.6)
        ax.axvline(0, color=".5", linewidth=.6)
        ax.axline((0, 0), slope=-1, color=".42", linestyle=":", linewidth=.9)
        ax.scatter(x, y, c=np.where((x > 0) & (y > 0), "#176462", "#BA694A"),
                   s=11, alpha=.8, linewidths=0)
        ax.set_title({"siglip2": "SigLIP2", "tinyclip": "TinyCLIP"}[encoder], fontsize=10)
        ax.set_xlabel("Score change for expression A", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Score change for expression B", fontsize=9)
    fig.tight_layout()
    fig.savefig(here / "human-grounding.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
