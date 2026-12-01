"""Check whether each returned three-box explanation matches an annotated spatial chain."""

import argparse
import hashlib
from itertools import product
import json
from math import fsum
from pathlib import Path

import numpy as np

from .scene_eval import id_digest, program, records
from .scene_index import SceneIndex, SceneQuery
from .voc_transfer import AnnotationBox, DESIGN, read_regions


def iou(a, b):
    x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = x * y
    union = fsum(
        ((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]), -intersection)
    )
    return intersection / union if union > 0 else 0.0


def match_witness(key, predicted, gold):
    """Return one valid injective gold assignment for the exact reported detections."""
    axis = {"horizontal": 0, "vertical": 1}[key[3]]
    matches = [
        [
            i
            for i, box in enumerate(gold)
            if box.label == label and iou(predicted[role], box.box) >= 0.50
        ]
        for label, role in zip(key[:3], "abc", strict=True)
    ]
    for assignment in product(*matches):
        if len(set(assignment)) != 3:
            continue
        a, b, c = (gold[i].center[axis] for i in assignment)
        if a - b <= -0.05 and c - b >= 0.05:
            return assignment
    return None


def coco_regions(annotations, split="val", only=None):
    """Preserve original COCO judgement centers while clipping boxes to the image for IoU."""
    with records(annotations, split, "images") as images:
        dims = {
            r["id"]: (r["width"], r["height"])
            for r in images
            if only is None or r["id"] in only
        }
    with records(annotations, split, "categories") as rows:
        classes = {r["id"]: r["name"] for r in rows}
    boxes = {i: [] for i in dims}
    with records(annotations, split, "annotations") as rows:
        for r in rows:
            i = r["image_id"]
            if only is not None and i not in only:
                continue
            w, h = dims[i]
            x, y, bw, bh = r["bbox"]
            if r["iscrowd"] or r["area"] < 0.005 * w * h or min(bw, bh) <= 0:
                continue
            boxes[i].append(
                AnnotationBox(
                    classes[r["category_id"]],
                    (
                        max(0, x / w),
                        max(0, y / h),
                        min(1, (x + bw) / w),
                        min(1, (y + bh) / h),
                    ),
                    ((x + bw / 2) / w, (y + bh / 2) / h),
                )
            )
    return boxes


def summarize(rows):
    q = len(rows)
    counts = [row["counts"] for row in rows]
    returned, positive, confirmed = (
        sum(x[k] for x in counts) for k in ("returned", "positive", "confirmed")
    )
    valid = [x for x in counts if x["positive"]]
    return {
        "counts": {
            "queries": q,
            "slots": 10 * q,
            "returned": returned,
            "positive": positive,
            "confirmed": confirmed,
            "positive_unconfirmed": positive - confirmed,
            "nonpositive_returned": returned - positive,
        },
        "pooled": {
            "image_p@10": positive / (10 * q) if q else None,
            "witness_p@10": confirmed / (10 * q) if q else None,
            "witness_given_positive": confirmed / positive if positive else None,
        },
        "macro": {
            "image_p@10": float(np.mean([x["positive"] / 10 for x in counts]))
            if q
            else None,
            "witness_p@10": float(np.mean([x["confirmed"] / 10 for x in counts]))
            if q
            else None,
            "witness_given_positive": float(
                np.mean([x["confirmed"] / x["positive"] for x in valid])
            )
            if valid
            else None,
        },
        "queries_with_positive_return": len(valid),
    }


def audit(index, protocol, regions):
    ids = [int(Path(x).stem) for x in index.image_ids]
    if (
        len(ids) != protocol["validation_images"]
        or id_digest(ids) != protocol["validation_id_sha256"]
    ):
        raise ValueError("Index differs from the frozen photo cohort")
    out = []
    for q in protocol["queries"]:
        key = q["key"]
        hits = index.search(SceneQuery.from_dict(program(key)), limit=10)
        positive = set(q["positive"])
        trials = []
        for rank, hit in enumerate(hits, start=1):
            i = int(Path(hit.image_id).stem)
            assignment = match_witness(key, hit.boxes, regions[i])
            if assignment is not None and i not in positive:
                raise ValueError(
                    f"Witness labels contradict frozen judgments: {key}, {i}"
                )
            trials.append(
                {
                    "id": i,
                    "rank": rank,
                    "positive": i in positive,
                    "confirmed": assignment is not None,
                    "score": hit.score,
                    "predicted_boxes": hit.boxes,
                    "matched_gold_boxes": None
                    if assignment is None
                    else {
                        role: regions[i][j].box
                        for role, j in zip("abc", assignment, strict=True)
                    },
                }
            )
        counts = {
            "returned": len(trials),
            "positive": sum(x["positive"] for x in trials),
            "confirmed": sum(x["confirmed"] for x in trials),
        }
        out.append({"key": key, "counts": counts, "hits": trials})
    return {
        "overall": summarize(out),
        "by_outer_roles": {
            "repeated": summarize([r for r in out if r["key"][0] == r["key"][2]]),
            "distinct": summarize([r for r in out if r["key"][0] != r["key"][2]]),
        },
        "queries": out,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True, type=Path)
    p.add_argument("--protocol", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--voc", type=Path)
    group.add_argument("--coco-annotations", type=Path)
    args = p.parse_args()
    protocol = json.loads(args.protocol.read_text())
    if args.voc:
        regions = {
            i: read_regions(args.voc / "Annotations" / f"{i:06}.xml", i)[1]
            for i in protocol["gallery_ids"]
        }
    else:
        regions = coco_regions(args.coco_annotations)
    report = audit(SceneIndex.load(args.index), protocol, regions)
    design = DESIGN.with_name("witness-design.json")
    report.update(
        policy_sha256=hashlib.sha256(design.read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
        index_sha256=hashlib.sha256(args.index.read_bytes()).hexdigest(),
    )
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report["overall"]))


if __name__ == "__main__":
    main()
