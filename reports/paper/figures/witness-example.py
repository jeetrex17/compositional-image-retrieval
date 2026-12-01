"""Rebuild the two-panel COCO witness exhibit using its licensed source image."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.patches import Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent if (HERE.parent / "reports/results/transfer").exists() else HERE.parents[2]
COLORS = ("#f6a526", "#35d9e0", "#ec74bd")


def rectangle(ax, coords, color, reference=False):
    x1, y1, x2, y2 = coords
    width = 1.15 if reference else 1.7
    patch = Rectangle((x1, y1), x2 - x1, y2 - y1, facecolor="none",
                      edgecolor=color, linewidth=width,
                      linestyle=(0, (3, 2)) if reference else "solid")
    patch.set_path_effects([patheffects.withStroke(linewidth=width + 1.25,
                                                  foreground="#162128")])
    ax.add_patch(patch)


def draw_panel(ax, image, result, assigned):
    ax.imshow(image, extent=(0, 1, 1, 0), aspect="auto", interpolation="none")
    for num, (role, color) in enumerate(zip("abc", COLORS, strict=True), start=1):
        box = assigned[role]["box_xyxy"]
        rectangle(ax, box, color)
        ax.annotate(str(num), (box[0], box[1]), xytext=(0, 2), textcoords="offset points",
                    ha="left", va="bottom", fontsize=7.3, fontweight="bold", color="#151c20",
                    bbox=dict(boxstyle="square,pad=0.13", fc=color, ec="#172025", lw=0.65))
    rectangle(ax, result["matched_reference"]["a"]["box_xyxy"], "white", reference=True)
    ax.set(xlim=(0, 1), ylim=(1, 0))
    ax.set_axis_off()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "reports/results/transfer/witness-example.json")
    parser.add_argument("--image", type=Path, help="COCO validation JPEG named in the metadata")
    parser.add_argument("--output", type=Path, default=HERE / "witness-example.pdf")
    args = parser.parse_args()
    result = json.loads(args.data.read_text())
    path = args.image or REPO / "data/local/coco/val2017" / result["file_name"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != result["jpeg_sha256"]:
        raise ValueError("Source JPEG must match the recorded COCO image.")
    with Image.open(path) as source:
        image = source.convert("RGB")

    fig = plt.figure(figsize=(6.65, 3.59), facecolor="white")
    for x, title, field in [(0.014, "Returned assignment", "returned"),
                            (0.515, "Annotation-compatible alternative", "audit_alternative")]:
        ax = fig.add_axes((x, .212, .469, .652))
        draw_panel(ax, image, result, result[field])
        fig.text(x, .894, title, fontsize=10, fontweight="bold", color="#17212a")
        match = result[field]["a"]["best_iou_any_eligible_same_class"]
        fig.text(x, .154, f"Best chair IoU  {match:.2f}", fontsize=8.7, color="#17212a")
    for x, number, label, color in zip((.014, .178, .343), "123", result["query_key"][:3], COLORS, strict=True):
        fig.text(x, .085, number, ha="left", va="center", fontsize=7, fontweight="bold",
                 bbox=dict(boxstyle="square,pad=.14", fc=color, ec="#17212a", lw=.6))
        fig.text(x + .027, .085, label, va="center", fontsize=8)
    fig.text(.515, .085, "Dashed white box: reference chair", va="center", fontsize=8)
    credit = result["photo_source"]
    fig.text(.014, .014, f'Photo: “{credit["title"]}” by {credit["photographer"]} (CC BY 2.0). Boxes and labels added.',
             color="#39464a", fontsize=6.5)
    fig.savefig(args.output, metadata={"Title": "Grounding two assignments in the same retrieved image",
                                       "Subject": result["caption"], "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
