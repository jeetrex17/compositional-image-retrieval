"""Render two attributed COCO examples from the study's exact edited RGB inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image


HERE = Path(__file__).resolve().parent
IMAGE_IDS = (468836, 43664)


def render(report, images, output):
    data = json.loads(report.read_text())
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.63))
    fig.subplots_adjust(left=.01, right=.99, bottom=.015, top=.91, wspace=.023, hspace=.13)
    for ax, title in zip(axes[0], ("Original targets", "Hide A", "Hide B"), strict=True):
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")

    for panels, image_id in zip(axes, IMAGE_IDS, strict=True):
        record = next(row for row in data["cases"] if row["image_id"] == image_id)
        path = images / f"{image_id:012d}.jpg"
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["jpeg_sha256"]:
            raise ValueError(f"Wrong source JPEG for {image_id}")
        with Image.open(path) as source:
            original = source.convert("RGB")
        boxes = record["pixel_boxes"]
        for col, ax in enumerate(panels):
            view = original.copy()
            if col:
                view.paste((128, 128, 128), tuple(boxes[col - 1]))
            ax.imshow(view, interpolation="antialiased")
            if col == 0:
                for label, (x1, y1, x2, y2) in zip("AB", boxes, strict=True):
                    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                                           fill=False, edgecolor="white", linewidth=1.6))
                    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                                           fill=False, edgecolor="#202222", linewidth=.55))
                    ax.annotate(label, (x1, y1), xytext=(2, -2),
                                textcoords="offset points", va="top", fontsize=7.5,
                                fontweight="bold", color="white",
                                bbox={"boxstyle": "square,pad=.17", "fc": "#202222", "lw": 0})
            ax.set_axis_off()
    fig.savefig(output, dpi=180, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    bundled = HERE.parent / "reports/results/frontier"
    local = HERE.parents[1] / "results/frontier"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=(bundled if bundled.is_dir() else local)
                        / "intervention-siglip2.json")
    parser.add_argument("--images", type=Path, default=HERE.parents[2]
                        / "data/local/frontier/images", help="Directory of original COCO JPEGs")
    parser.add_argument("--output", type=Path, default=HERE / "mask-examples.pdf")
    args = parser.parse_args()
    render(args.report, args.images, args.output)


if __name__ == "__main__":
    main()
