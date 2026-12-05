"""Draw four scored RefCOCOg cases on checksum-verified COCO train2017 JPEGs."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
BUNDLED = HERE.parent / "predictions/human"
CASES = (
    (464744, "Couch", "Photo and box correct"),
    (31411, "Giraffe", "Right photo, wrong box"),
    (496374, "Pizza", "Right photo, wrong box"),
    (225124, "Person", "Right box, source ranked 16th"),
)


def read(path):
    return json.loads(path.read_text())


def outline(ax, box, color, pattern):
    left, top, right, bottom = box
    patch = Rectangle((left, top), right - left, bottom - top, fill=False,
                      lw=1.55, ec=color, ls=pattern)
    patch.set_path_effects([patheffects.withStroke(linewidth=3.25, foreground="#262928")])
    ax.add_patch(patch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = BUNDLED if BUNDLED.is_dir() else HERE.parents[2] / "data/local/frontier"
    root = HERE.parent if BUNDLED.is_dir() else HERE.parents[2]
    parser.add_argument("--images", type=Path, default=data / "images",
                        help="Directory containing the four COCO originals as twelve-digit filenames.")
    args = parser.parse_args()
    public = root / "reports/results/frontier"
    panel = {r["image_id"]: r for r in read(data / "panel.json")}
    records = {r["image_id"]: r for r in read(public / "grounding-siglip2.json")["rows"]}
    hashes = {r["image_id"]: r["sha256"] for r in read(public / "refcocog-photos.json")["images"]}
    fig = plt.figure(figsize=(7.15, 4.76))
    with np.load(data / "siglip2.npz", allow_pickle=False) as mat:
        by_id = {int(v): j for j, v in enumerate(mat["image_ids"])}
        for k, (image_id, noun, outcome) in enumerate(CASES):
            x, y = (k % 2) * .507 + .006, .56 - (k // 2) * .51
            fig.text(x, y + .40, noun, weight="bold", fontsize=11)
            fig.text(x + .476, y + .40, outcome, ha="right", fontsize=8.2, color="#374746")
            ax = fig.add_axes([x, y + .044, .486, .334], facecolor="#f4f4f2")
            path = args.images / f"{image_id:012d}.jpg"
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[image_id]:
                raise ValueError(f"Unexpected original for COCO {image_id}")
            with Image.open(path) as original:
                w, h = original.size
                ax.imshow(original.convert("RGB"), extent=(0, 1, 1, 0), aspect=h / w)
            row = records[image_id]
            box = mat["boxes"][by_id[image_id], row["crop_slot"]]
            if panel[image_id]["sent_id"] != row["sent_id"]:
                raise ValueError("Caption and score rows are misaligned")
            outline(ax, box, "#3fd3c6", "-")
            outline(ax, panel[image_id]["target_box"], "#ffffff", (0, (2.1, 2.3)))
            ax.set(xlim=(0, 1), ylim=(1, 0))
            ax.set_axis_off()
            fig.text(x, y, f'Source rank {row["rank_whole"]}   ·   Selected IoU {row["crop_iou"]:.2f}'
                     f'   ·   Best stored {row["oracle_iou"]:.2f}', fontsize=8.1)
    fig.savefig(HERE / "gallery-examples.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
