"""Charts for the slide deck. Numbers come from reports/results/*.json and the study reports."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEAL, GRAY, LIGHT, INK = "#1F5A96", "#A6A6A6", "#D9D9D9", "#1c1c1c"  # TEAL = primary blue
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#666", "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

def save(fig, name):
    fig.tight_layout(); fig.savefig(name, bbox_inches="tight"); plt.close(fig)

# 1. BiVLC text-to-image accuracy by edit type (TinyCLIP, all 2,933 test trials)
cats = [("Replace object", 825, 1200), ("Replace attribute", 184, 437), ("Add object", 155, 399),
        ("Replace relation", 104, 462), ("Add attribute", 16, 76), ("Swap objects", 8, 81),
        ("Swap attributes", 24, 278)]
fig, ax = plt.subplots(figsize=(6.4, 3.3))
for i, (n, c, t) in enumerate(cats):
    a = 100 * c / t
    col = TEAL if i == 0 else ("#7FA7CE" if a > 30 else "#C0504D")
    ax.barh(i, a, color=col, height=.62)
    ax.text(a + 1, i, f"{a:.1f}%  ({c}/{t})", va="center", fontsize=9.5)
ax.axvline(25, ls="--", color="#444", lw=1); ax.text(25.8, -0.62, "chance 25%", fontsize=8.5, color="#444")
ax.set_yticks(range(len(cats))); ax.set_yticklabels([c[0] for c in cats]); ax.set_ylim(6.5, -0.9)
ax.set_xlim(0, 100); ax.set_xlabel("Text-to-image accuracy (both captions must pick their own image)")
save(fig, "bivlc-categories.pdf")

# 2. Dense retrieval: gallery size and reranking
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
ks = ["R@1", "R@5", "R@10"]; small = [41.26, 71.88, 84.15]; big = [23.35, 46.11, 58.52]
x = range(3); w = .36
axs[0].bar([i - w/2 for i in x], small, w, color=GRAY, label="1,000 photos")
axs[0].bar([i + w/2 for i in x], big, w, color=TEAL, label="5,000 photos")
for i in x:
    axs[0].text(i - w/2, small[i] + 1.5, f"{small[i]:.1f}", ha="center", fontsize=9)
    axs[0].text(i + w/2, big[i] + 1.5, f"{big[i]:.1f}", ha="center", fontsize=9)
axs[0].set_xticks(list(x)); axs[0].set_xticklabels(ks); axs[0].set_ylim(0, 100); axs[0].set_ylabel("% captions, source found")
axs[0].set_title("TinyCLIP: same 5,003 captions, bigger gallery", fontsize=10.5); axs[0].legend(frameon=False, fontsize=9)
tc = [28.91, 46.09, 62.50]; bl = [46.09, 59.38, 62.50]
axs[1].bar([i - w/2 for i in x], tc, w, color=GRAY, label="TinyCLIP")
axs[1].bar([i + w/2 for i in x], bl, w, color=TEAL, label="+ BLIP rerank top 10")
for i in x:
    axs[1].text(i - w/2, tc[i] + 1.5, f"{tc[i]:.1f}", ha="center", fontsize=9)
    axs[1].text(i + w/2, bl[i] + 1.5, f"{bl[i]:.1f}", ha="center", fontsize=9)
axs[1].set_xticks(list(x)); axs[1].set_xticklabels(["Top 1", "Top 5", "Top 10"]); axs[1].set_ylim(0, 100)
axs[1].set_title("128 queries, 5,000 photos", fontsize=10.5); axs[1].legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "dense-recall.pdf")

# 3. Instance binding: independent vs shared, four galleries
gal = ["COCO val\n5,000", "COCO val+train\n123,287", "VOC 2007\nnew queries", "VOC 2007\nCOCO queries"]
auc_i = [.510, .500, .435, .572]; auc_s = [.688, .694, .794, .651]
nd_i = [.457, .540, .374, .336]; nd_s = [.492, .640, .499, .265]
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.1))
for ax, a, b, title in [(axs[0], auc_i, auc_s, "Foil AUC (match beats near-miss)"), (axs[1], nd_i, nd_s, "nDCG@10 (top-ten quality)")]:
    xs = range(4)
    ax.bar([i - w/2 for i in xs], a, w, color=GRAY, label="Independent clues")
    ax.bar([i + w/2 for i in xs], b, w, color=TEAL, label="Shared object (ours)")
    for i in xs:
        ax.text(i - w/2, a[i] + .015, f"{a[i]:.3f}".lstrip("0"), ha="center", fontsize=8.5)
        ax.text(i + w/2, b[i] + .015, f"{b[i]:.3f}".lstrip("0"), ha="center", fontsize=8.5, color=TEAL, fontweight="bold")
    ax.set_xticks(list(xs)); ax.set_xticklabels(gal, fontsize=8.5); ax.set_ylim(0, 1); ax.set_title(title, fontsize=10.5)
axs[0].axhline(.5, ls="--", color="#444", lw=.8); axs[0].legend(frameon=False, fontsize=8.5, loc="upper left")
save(fig, "binding-results.pdf")

# 4. Two-object relation search on COCO (34 directed queries)
reps = ["TinyCLIP global", "SigLIP2 global", "Objects, no position", "8 stored pairs", "16 boxes + geometry"]
nd = [.038, .082, .229, .434, .441]; au = [.509, .502, .500, .784, .873]
fig, ax = plt.subplots(figsize=(6.6, 2.9))
ys = range(len(reps))
ax.barh([y - .19 for y in ys], au, .36, color=TEAL, label="Reversal AUC")
ax.barh([y + .19 for y in ys], nd, .36, color=GRAY, label="nDCG@10")
for y in ys:
    ax.text(au[y] + .01, y - .19, f"{au[y]:.3f}", va="center", fontsize=8.5)
    ax.text(nd[y] + .01, y + .19, f"{nd[y]:.3f}", va="center", fontsize=8.5)
ax.set_yticks(list(ys)); ax.set_yticklabels(reps); ax.invert_yaxis(); ax.set_xlim(0, 1.05)
ax.axvline(.5, ls="--", color="#444", lw=.8); ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
save(fig, "relation-coco.pdf")

# 5. Grounding outcomes for sources in the top five (SigLIP2, 128 queries per gallery)
segs = [("Correct photo and box", TEAL), ("Box available, other chosen", "#E08A3C"),
        ("No usable box", "#C0504D"), ("Photo not in top 5", LIGHT)]
vals = {"RefCOCOg": [71, 30, 4, 23], "Ref-Adv-s\n(Open Images)": [18, 43, 46, 21]}
fig, ax = plt.subplots(figsize=(6.4, 2.4))
for y, (g, v) in enumerate(vals.items()):
    left = 0
    for (name, col), n in zip(segs, v):
        ax.barh(y, n, left=left, color=col, height=.55, label=name if y == 0 else None)
        ax.text(left + n / 2, y, str(n), ha="center", va="center", fontsize=10,
                color="white" if col not in (LIGHT,) else INK, fontweight="bold")
        left += n
ax.set_yticks([0, 1]); ax.set_yticklabels(list(vals)); ax.invert_yaxis(); ax.set_xlim(0, 128)
ax.set_xlabel("Queries (128 per gallery)")
ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
save(fig, "grounding-outcomes.pdf")
print("ok")
