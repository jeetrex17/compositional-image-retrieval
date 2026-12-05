"""Rebuild the packed-record diagram and top-ten latency plot from timing JSON."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator, ScalarFormatter

HERE = Path(__file__).resolve().parent


def load_timings():
    directory = next(
        root / "results/scenes" for root in (HERE.parents[1], HERE.parent / "reports")
        if (root / "results/scenes/scale-expanded.json").is_file()
    )
    runs = [
        json.loads((directory / f"scale-{split}.json").read_text())
        for split in ("validation", "expanded")
    ]
    for report in runs:
        if report["storage"]["region_bytes"] != 96 * report["images"]:
            raise ValueError("This figure expects 16 six-byte slots per image.")
    return runs


def main():
    runs = load_timings()
    fig = plt.figure(figsize=(7.1, 3.3))
    record = fig.add_axes((.015, .73, .97, .23))
    record.set(xlim=(0, 8), ylim=(0, 1))
    record.axis("off")
    record.text(0, .97, "A stored detection", va="top", weight="bold", fontsize=12)
    for index, name in enumerate(("class", "confidence", "left", "top", "right", "bottom")):
        x = index * .93
        record.add_patch(Rectangle((x, .06), .91, .46,
                                   facecolor="#e5efed" if index < 2 else "#f4f4f4",
                                   edgecolor="#a3adab", linewidth=.65))
        record.text(x + .455, .29, name, ha="center", va="center", fontsize=8.5)
    record.text(5.76, .30, "6 bytes × 16 slots", va="center", weight="bold", fontsize=10)

    fig.text(.015, .637, "Time to return the top ten", weight="bold", fontsize=12)
    fig.text(.985, .637, "● median     ○ 95th percentile", ha="right", fontsize=9)
    ax = fig.add_axes((.295, .155, .66, .412))
    for j, run in enumerate(runs):
        for k, (method, label) in enumerate((("pruned", "Pruned"), ("exhaustive", "Exhaustive"))):
            y = (2 - 2*j) - .82*k
            stats = run["timings"][method]
            median, p95 = stats["median_ms"], stats["p95_ms"]
            color = "#176462" if k == 0 else "#606767"
            ax.plot([median, p95], [y, y], "-", color=color, linewidth=1.5)
            for x, filled in ((median, True), (p95, False)):
                ax.plot(x, y, "o", markeredgecolor=color, markerfacecolor=color if filled else "white",
                        markersize=5)
                ax.annotate(f"{x:.2f}", (x, y), (0, 5), textcoords="offset points",
                            ha="center", color=color, fontsize=8)
            ax.text(-.04, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9)
        ax.text(-.42, 1.6-2*j, f'{run["images"]:,}\nphotos',
                transform=ax.get_yaxis_transform(), fontsize=9, va="center", weight="bold")
    ax.set(xscale="log", xlim=(.64, 420), ylim=(-1.22, 2.7), yticks=[],
           xticks=[1, 3, 10, 30, 100, 300], xlabel="Warm CPU search time (ms, logarithmic scale)")
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=8, length=0)
    ax.grid(axis="x", alpha=.23)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#a3adab")
    fig.savefig(HERE / "index-cost.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
