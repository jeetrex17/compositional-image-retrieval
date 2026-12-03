"""Evaluate closed-gallery source retrieval and human-target grounding on fixed ranks."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def swaps(ids, categories):
    groups = defaultdict(list)
    for j, category in enumerate(categories):
        groups[category].append(j)
    partners = [None] * len(ids)
    for group in groups.values():
        if len(group) > 1:
            order = sorted(group, key=lambda j: ids[j])
            for first, second in zip(order, order[1:] + order[:1], strict=True):
                partners[first] = second
    return partners


def overlap(boxes, target):
    widths = np.minimum(boxes[:, 2:], target[2:]) - np.maximum(boxes[:, :2], target[:2])
    intersect = np.maximum(0, widths).prod(axis=1)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    union = area + (target[2:] - target[:2]).prod() - intersect
    return np.divide(intersect, union, out=np.zeros(len(boxes)), where=union > 0)


def rank(values, ids, index):
    source = values[index]
    return 1 + int(
        ((values > source) | ((values == source) & (ids < ids[index]))).sum()
    )


def change(first, second):
    diff = np.asarray(first, dtype=int) - np.asarray(second, dtype=int)
    if not len(diff):
        return None
    sample = np.random.default_rng(2026).choice(
        diff, size=(2000, len(diff)), replace=True
    )
    return {
        "n": len(diff),
        "corrected": int((diff > 0).sum()),
        "lost": int((diff < 0).sum()),
        "gained_fraction": float(diff.mean()),
        "ci95": np.quantile(sample.mean(axis=1), [0.025, 0.975]).tolist(),
    }


def inspect_hit(panel, scores, slot_indices, partner, j):
    ids = scores["image_ids"]
    whole, crop = scores["whole_scores"], scores["crop_scores"]
    choices = slot_indices[j]
    target = np.asarray(panel[j]["target_box"], dtype=float)
    if (
        target.shape != (4,)
        or not np.isfinite(target).all()
        or (target[2:] <= target[:2]).any()
    ):
        raise ValueError("Invalid target box")
    ious = overlap(scores["boxes"][j], target)

    def best(vector):
        return int(choices[np.argmax(vector[choices])]) if len(choices) else None

    slots = {
        "confidence": best(scores["confidences"][j]),
        "crop": best(crop[j, j]),
        "oracle": best(ious),
    }
    if partner is not None:
        slots["swapped"] = best(crop[partner, j])
    row = {
        k: panel[j][k] for k in ("image_id", "sent_id", "category_id") if k in panel[j]
    }
    row.update(
        rank_whole=rank(whole[j], ids, j),
        rank_crop=rank(crop[j].max(axis=1), ids, j),
        swapped_sent_id=None if partner is None else panel[partner]["sent_id"],
    )
    for method, slot in slots.items():
        row[method + "_slot"] = slot
        row[method + "_iou"] = float(ious[slot]) if slot is not None else 0.0
    return row


def ranking_summary(rows, name):
    output = {}
    ranks = np.array([r["rank_" + name] for r in rows])
    for k in [1, 5, 10]:
        retrieved = ranks <= k
        count = int(retrieved.sum())
        summary = {"source_count": count, "source_recall": count / len(rows)}
        for method in ["confidence", "crop", "oracle"]:
            good = np.array([r[method + "_iou"] >= 0.5 for r in rows])
            hits = int((retrieved & good).sum())
            summary[method] = {
                "joint_count": hits,
                "joint_recall": hits / len(rows),
                "conditional": hits / count if count else None,
            }
        output[str(k)] = summary
    return output


def evaluate(panel, scores):
    ids = scores["image_ids"]
    n = len(panel)
    if (
        n == 0
        or len(set(ids)) != n
        or not np.array_equal(ids, [r["image_id"] for r in panel])
        or not np.array_equal(scores["sent_ids"], [r["sent_id"] for r in panel])
    ):
        raise ValueError("Panel and prediction identities must match in order")
    conf, crops, boxes = (scores[k] for k in ("confidences", "crop_scores", "boxes"))
    if (
        conf.ndim != 2
        or conf.shape[0] != n
        or conf.shape[1] == 0
        or crops.shape != (n, *conf.shape)
        or boxes.shape != (*conf.shape, 4)
        or scores["whole_scores"].shape != (n, n)
    ):
        raise ValueError("Incompatible prediction dimensions")
    live = conf > 0
    if (
        not np.isfinite(scores["whole_scores"]).all()
        or not np.isfinite(conf).all()
        or not np.isfinite(boxes[live]).all()
        or not np.isfinite(crops[:, live]).all()
        or not np.isneginf(crops[:, ~live]).all()
    ):
        raise ValueError("Invalid scores or missing slot representation")
    choices = [np.flatnonzero(mask) for mask in live]
    category_count = sum("category_id" in row for row in panel)
    if category_count not in (0, n):
        raise ValueError("Manifest contains partial category information")
    partners = (
        swaps(ids, [r["category_id"] for r in panel]) if category_count else [None] * n
    )
    rows = [inspect_hit(panel, scores, choices, p, j) for j, p in enumerate(partners)]

    def wins(method):
        return np.array([r[method + "_iou"] >= 0.5 for r in rows])

    top5 = np.array([r["rank_whole"] <= 5 for r in rows])
    control_rows = [r for r in rows if r["swapped_sent_id"] is not None]
    matched = [r["crop_iou"] >= 0.5 for r in control_rows]
    shuffled = [r["swapped_iou"] >= 0.5 for r in control_rows]
    return {
        "queries": n,
        "rankings": {s: ranking_summary(rows, s) for s in ("whole", "crop")},
        "primary": change(wins("crop") & top5, wins("confidence") & top5),
        "source_grounding": {
            s: int(wins(s).sum()) for s in ("confidence", "crop", "oracle")
        },
        "control": {
            "eligible": len(matched),
            "matched": sum(matched),
            "swapped": sum(shuffled),
            "difference": change(matched, shuffled),
        },
        "rows": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("panel", "scores", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--protocol",
        type=Path,
        default=Path("reports/results/frontier/grounding-protocol.json"),
    )
    args = p.parse_args()
    panel = json.loads(args.panel.read_text())
    with np.load(args.scores, allow_pickle=False) as archive:
        scores = {
            key: archive[key]
            for key in (
                "image_ids",
                "sent_ids",
                "whole_scores",
                "crop_scores",
                "boxes",
                "confidences",
            )
        }
    result = evaluate(panel, scores)
    for key, path in [
        ("scores", args.scores),
        ("panel", args.panel),
        (
            "evaluation_protocol",
            args.protocol,
        ),
    ]:
        result[key + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
