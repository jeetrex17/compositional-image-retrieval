"""Paired target occlusions on same-image, same-category human descriptions."""

import argparse
import json
from math import ceil, comb, floor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageFilter

from .frontier_encoders import TINY_WEIGHTS, tiny_scores
from .relation_external import encode_siglip, load_checkpoint
from .scene_transfer_dense import file_hash

POLICY = Path("reports/results/frontier/intervention-policy.json")


def bounds(box, size):
    v = np.asarray(box, dtype=float)
    if v.shape != (4,) or not np.isfinite(v).all():
        raise ValueError("Invalid annotated box")
    x, y, r, b = np.clip(v, 0, 1) * np.tile(size, 2)
    if x >= r or y >= b:
        raise ValueError("Empty annotated box")
    return floor(x), floor(y), ceil(r), ceil(b)


def edits(image, box):
    grey = image.copy()
    grey.paste((128, 128, 128), box)
    blurred = image.filter(ImageFilter.GaussianBlur(max(3, 0.08 * min(image.size))))
    local = image.copy()
    local.paste(blurred.crop(box), box)
    return {"grey": grey, "blur": local}


def geometry(a, b):
    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    both = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return both / (area(a) + area(b) - both), max(area(a), area(b)) / min(
        area(a), area(b)
    )


def summarize(matrices):
    if not len(matrices):
        return None
    u = matrices[:, 0, 1] - matrices[:, 0, 0]
    v = matrices[:, 1, 0] - matrices[:, 1, 1]
    d = u + v
    samples = np.random.default_rng(2026).integers(len(d), size=(2000, len(d)))
    ci = np.quantile(d[samples].mean(axis=1), [0.025, 0.975]).tolist()
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    n = pos + neg
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(pos, neg) + 1)) / (2**n))
    return dict(
        n=len(d),
        mean_D=float(d.mean()),
        mean_D_ci95=ci,
        D_positive=pos,
        D_positive_fraction=pos / len(d),
        D_zero=len(d) - n,
        correct_A=int((u > 0).sum()),
        correct_B=int((v > 0).sum()),
        both_correct=int(((u > 0) & (v > 0)).sum()),
        nonzero_sign_reference=p,
    )


def stage(panel, root, temp):
    paths, texts, info = [], [], []
    for j, (a, b) in enumerate(panel):
        if (
            a["image_id"] != b["image_id"]
            or a["category_id"] != b["category_id"]
            or a["ann_id"] == b["ann_id"]
        ):
            raise ValueError(
                "Expected two distinct same-category targets in the same image"
            )
        original = (root / a["image"]).resolve()
        if not original.is_relative_to(root.resolve()) or a["image"] != b["image"]:
            raise ValueError("Invalid photo path")
        with Image.open(original) as image:
            rgb = image.convert("RGB")
        boxes = [bounds(row["target_box"], rgb.size) for row in (a, b)]
        iou, ratio = geometry(*boxes)
        info.append(
            dict(
                image_id=a["image_id"],
                sent_ids=[a["sent_id"], b["sent_id"]],
                pixel_boxes=boxes,
                iou=iou,
                area_ratio=ratio,
                jpeg_sha256=file_hash(original),
            )
        )
        for role, box in enumerate(boxes):
            for name, img in edits(rgb, box).items():
                p = temp / f"{j}-{role}-{name}.png"
                img.save(p, compress_level=1)
                paths.append(p)
        texts.extend([a["text"], b["text"]])
    if not info or len({r["image_id"] for r in info}) != len(info):
        raise ValueError("Expected one pair per source photograph")
    return paths, texts, info


def evaluate(matrix, info):
    if matrix.shape != (2 * len(info), 4 * len(info)) or not np.isfinite(matrix).all():
        raise ValueError("Unexpected cosine matrix")
    results = {}
    for offset, name in enumerate(("grey", "blur")):
        blocks = np.stack(
            [
                matrix[2 * j : 2 * j + 2, 4 * j + offset : 4 * j + 4 : 2]
                for j in range(len(info))
            ]
        ).astype(float)
        strata = {"all": np.ones(len(info), dtype=bool)}
        if name == "grey":
            overlaps = np.array([r["iou"] > 0 for r in info])
            imbalanced = np.array([r["area_ratio"] > 2 for r in info])
            strata.update(
                overlap=overlaps,
                disjoint=~overlaps,
                area_ratio_above_two=imbalanced,
                area_ratio_at_most_two=~imbalanced,
            )
        results[name] = {
            "summary": {k: summarize(blocks[idx]) for k, idx in strata.items()},
            "score_matrices": blocks.tolist(),
        }
    return results


def run(a):
    rows = json.loads(a.panel.read_text())
    if a.encoder == "siglip2":
        load_checkpoint("siglip2", a.model)
    elif file_hash(a.model / "model.safetensors") != TINY_WEIGHTS:
        raise ValueError("Unexpected TinyCLIP weights")
    with TemporaryDirectory(prefix="ref-occlusion-") as tmp:
        paths, texts, info = stage(rows, a.panel.parent, Path(tmp))
        forward = encode_siglip if a.encoder == "siglip2" else tiny_scores
        print(f"Encoding {len(paths)} matched edits for {len(info)} photos", flush=True)
        scores = forward(paths, texts, a.model, a.device, 8)
    result = dict(
        encoder=a.encoder,
        panel_sha256=file_hash(a.panel),
        policy_sha256=file_hash(POLICY),
        device=a.device,
        weight_sha256=file_hash(a.model / "model.safetensors"),
        cases=info,
        methods=evaluate(scores, info),
    )
    with a.out.open("x") as f:
        f.write(json.dumps(result, indent=2) + "\n")


def association(crop, masked):
    by_id = {row["image_id"]: row for row in crop["rows"]}
    cases = masked["cases"]
    if len(by_id) != len(cases) or len({r["image_id"] for r in cases}) != len(cases):
        raise ValueError("Different cohorts")
    flags, available = [], []
    for case in cases:
        row = by_id[case["image_id"]]
        if row["sent_ids"] != case["sent_ids"]:
            raise ValueError("Human descriptions differ or have a different order")
        flags.append(row["both_grounded"])
        available.append(row["available"])
    flags = np.array(flags)
    out = {}
    for name, scores in masked["methods"].items():
        x = np.asarray(scores["score_matrices"])
        success = (x[:, 0, 1] > x[:, 0, 0]) & (x[:, 1, 0] > x[:, 1, 1])
        strata = {}
        for strata_name, subset in [
            ("all", np.ones(len(x), dtype=bool)),
            ("both_targets_available", np.array(available)),
        ]:
            counts = {}
            for label, bucket in [("crop_confirmed", flags), ("crop_missed", ~flags)]:
                rows = success[bucket & subset]
                counts[label] = dict(
                    n=len(rows),
                    both_expected=int(rows.sum()),
                    rate=float(rows.mean()) if len(rows) else None,
                )
            rates = [counts[k]["rate"] for k in ("crop_confirmed", "crop_missed")]
            counts["rate_difference"] = (
                rates[0] - rates[1] if None not in rates else None
            )
            strata[strata_name] = counts
        out[name] = strata
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=("siglip2", "tinyclip"), required=True)
    for n in ("model", "panel", "out"):
        parser.add_argument("--" + n, type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    a = parser.parse_args()
    if a.out.exists():
        parser.error("Choose a fresh output path")
    run(a)


if __name__ == "__main__":
    main()
