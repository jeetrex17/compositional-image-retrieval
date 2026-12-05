"""Render paired differences from three frozen spatial-retrieval experiments."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    results = next(d for d in (HERE.parents[1] / "results", HERE.parent / "reports/results")
                   if (d / "scenes/real-validation.json").exists())
    panels = []
    for file in ("scenes/real-validation.json", "transfer/transfer-fasterrcnn.json",
                 "transfer/transfer-literal.json"):
        data = json.loads((results / file).read_text())
        panels.append(data.get("auc_estimable", data)["bound_minus_independent"])
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.15), sharex=True, sharey=True)
    fig.subplots_adjust(left=.29, right=.98, bottom=.26, top=.8, wspace=.11)
    for ax, (metric, title) in zip(axes, (("foil_auc", "Positive versus foil (AUC)"),
                                          ("ndcg@10", "Top-ten quality (nDCG)")), strict=True):
        ax.axvline(0, color=".55", lw=1, ls=":")
        for row, panel in enumerate(panels):
            effect = panel[metric]
            mean = effect["difference"]
            low, high = effect["ci95"]
            ax.errorbar(mean, row, xerr=[[mean-low], [high-mean]], fmt="o",
                        color="#14625e", capsize=4, lw=1.5, markersize=5)
        ax.set_title(title, fontsize=10, weight="bold")
        ax.set(xlim=(-.2,.5), ylim=(2.45,-.45), xticks=[-.2,0,.2,.4],
               yticks=range(3), yticklabels=["COCO validation", "VOC, new queries", "VOC, original queries"])
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.text(.61,.02,"Difference in score: shared minus independent", ha="center", fontsize=9)
    fig.savefig(HERE / "ranking-transfer.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
