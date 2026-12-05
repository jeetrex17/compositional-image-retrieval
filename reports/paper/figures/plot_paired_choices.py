"""Rebuild the paired-choice chart directly from per-photo experiment records."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TEAL = "#226c69"
INK = "#242b2c"
METHODS = ("independent", "distinct", "contrastive")


def counts():
    root = next(p for p in (HERE.parents[1], HERE.parent / "reports")
                if (p / "results/frontier").is_dir())

    def load(name):
        return json.loads((root / "results/frontier" / f"{name}.json").read_text())

    decoders = load("swap-decoders")
    owl = load("owl-twins")["rows"]
    ids = {row["image_id"] for row in owl}
    assert len(ids) == len(owl) == 128
    proposals, crops = [], []
    for model in ("tinyclip", "siglip2"):
        rows = decoders[model]["rows"]
        gold = load(f"swap-{model}")["rows"]
        for panel in (rows, gold):
            assert len(panel) == 128 and {r["image_id"] for r in panel} == ids
        proposals.append([sum(r["methods"][m]["both"] for r in rows) for m in METHODS])
        crops.append([sum(r["gold_both"] for r in gold),
                      sum(r["gold_assignment"] > 0 for r in gold)])
    proposals.append([sum(r[m]["both"] for r in owl) for m in METHODS])
    rows = load("qwen-twins")["rows"]
    assert len(rows) == 128 and {r["image_id"] for r in rows} == ids
    crops.append([sum(r["margin"]["both_independent"] for r in rows),
                  sum(r["margin"]["assignment"] > 0 for r in rows)])
    return proposals, crops


def panel(ax, values, models, methods, title):
    ax.set_xlim(-1.6, len(methods) - .02)
    ax.set_ylim(-.75, 3.28)
    ax.axis("off")
    ax.text(-1.55, 3.04, title, size=15, weight="bold", color=INK)
    for col, method in enumerate(methods):
        ax.text(col, 2.47, method, size=10.5, color=INK)
    for row, (model, scores) in enumerate(zip(models, values, strict=True)):
        y = 1.82 - row * .92
        ax.text(-1.55, y, model, va="center", size=11.5, color=INK)
        for col, score in enumerate(scores):
            ax.text(col, y+.03, str(score), size=13, weight="bold", color=INK)
            ax.barh(y-.17, .78, left=col, color="#e7eceb", height=.10)
            ax.barh(y-.17, .78 * score / 128, left=col, color=TEAL, height=.10)


def main():
    proposals, crops = counts()
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.85))
    fig.subplots_adjust(left=.015, right=.995, top=.99, bottom=.01, hspace=.12)
    panel(axes[0], proposals, ("TinyCLIP", "SigLIP2", "OWLv2"),
          ("Independent", "Distinct, sum", "Distinct, contrast"),
          "Choosing regions from detector proposals")
    panel(axes[1], crops, ("TinyCLIP", "SigLIP2", "Qwen3-VL Reranker 2B"),
          ("Independent", "One-to-one assignment"),
          "Choosing between two supplied target crops")
    fig.savefig(HERE / "paired-choices.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
