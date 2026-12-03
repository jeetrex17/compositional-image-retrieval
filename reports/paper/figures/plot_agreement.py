"""Plot finite-panel localization errors from the frozen agreement audit."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    here = Path(__file__).resolve().parent
    report = next(
        parent / "results/frontier/consensus-results.json"
        for parent in (here.parents[1], here.parent / "reports")
        if (parent / "results/frontier/consensus-results.json").is_file()
    )
    rows = json.loads(report.read_text())["selective"]["prefixes"]
    sizes = [row["prefix"] for row in rows]
    fig, ax = plt.subplots(figsize=(6.2, 1.6), layout="constrained")
    for key, marker, color, label in (
        ("upper_errors", "o", "#226566", "Simultaneous upper bound"),
        ("actual_remaining_errors", "x", "#444444", "Observed after unblinding"),
    ):
        ax.plot(sizes, [row[key] / row["remaining"] for row in rows],
                marker=marker, color=color, linewidth=1.2, label=label)
    ax.axhline(.2, color="#81573e", linestyle="--", linewidth=1,
               label="Maximum acceptable error")
    ax.set(xticks=sizes, ylim=(0, .82), xlabel="Photos retained in order of agreement",
           ylabel="Error rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False, fontsize=8)
    fig.savefig(here / "agreement.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
