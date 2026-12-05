"""Inspect the three indexed roles in the credited COCO photograph on the cover."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image


HERE = Path(__file__).resolve().parent


def rect(ax, box, color, style):
    x, y, x2, y2 = box
    ax.add_patch(Rectangle((x, y), x2-x, y2-y, fill=False, edgecolor=color,
                           linewidth=1.8, linestyle=style))


def main():
    root = next(p for p in (HERE.parents[2], HERE.parent)
                if (p / "reports/results/transfer/witness-example.json").exists())
    evidence = json.loads((root / "reports/results/transfer/witness-example.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path,
                        default=root / "data/local/coco/val2017" / evidence["file_name"])
    path = parser.parse_args().image
    if hashlib.sha256(path.read_bytes()).hexdigest() != evidence["jpeg_sha256"]:
        raise ValueError("Supply the original COCO JPEG recorded in witness-example.json.")
    with Image.open(path) as source:
        im = source.convert("RGB")
    fig, axes = plt.subplots(1, 4, figsize=(8, 2.65))
    fig.subplots_adjust(left=.01, right=.99, bottom=.12, top=.84, wspace=.07)
    for ax, (title, group, role) in zip(axes, (
        ("Returned chair", "returned", "a"), ("Alternative chair", "audit_alternative", "a"),
        ("Person", "returned", "b"), ("Dining table", "returned", "c")
    ), strict=True):
        region = evidence[group][role]
        predicted = region["box_xyxy"]
        target = evidence["matched_reference"][role]["box_xyxy"]
        focus = predicted
        pixel_w, pixel_h = im.size
        cx, cy = (focus[0]+focus[2])/2, (focus[1]+focus[3])/2
        half = .66 * max((focus[2]-focus[0])*pixel_w, (focus[3]-focus[1])*pixel_h)
        dx, dy = half/pixel_w, half/pixel_h
        ax.imshow(im, extent=(0, 1, 1, 0), aspect="auto")
        rect(ax, predicted, "#30ddd5", "-")
        rect(ax, target, "white", "--")
        ax.set(xlim=(max(0, cx-dx), min(1, cx+dx)), ylim=(min(1, cy+dy), max(0, cy-dy)))
        ax.set_aspect(pixel_h/pixel_w)
        ax.set_axis_off()
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.text(.5, -.07, f'IoU  {region["iou_to_matched_reference"]:.3f}',
                ha="center", va="top", transform=ax.transAxes, fontsize=10)
    fig.savefig(HERE / "chair-evidence.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
