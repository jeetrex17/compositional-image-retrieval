"""Score simultaneous assignments for distinct human-referred targets on retained crops."""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from .ref_swap import interval, overlap, write


def decode(scores, boxes):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (2, len(boxes)) or not np.isfinite(scores).all():
        raise ValueError("Expected two finite score rows over the shared boxes")
    none = (-1, -1)
    first = tuple(map(int, np.argmax(scores, axis=1))) if boxes else none
    pairs = np.array(
        [
            (i, j)
            for i, a in enumerate(boxes)
            for j, b in enumerate(boxes)
            if i != j
            and a[2] > a[0]
            and a[3] > a[1]
            and b[2] > b[0]
            and b[3] > b[1]
            and overlap(a, b) < 0.50
        ],
        int,
    )
    if not len(pairs):
        return {"independent": first, "distinct": none, "contrastive": none}
    i, j = pairs.T
    absolute = scores[0, i] + scores[1, j]
    differential = (scores[0, i] - scores[1, i]) + (scores[1, j] - scores[0, j])
    return {
        "independent": first,
        "distinct": tuple(map(int, pairs[absolute.argmax()])),
        "contrastive": tuple(map(int, pairs[differential.argmax()])),
    }


def method_outcome(selection, boxes, targets):
    a, b = selection
    if min(selection) < 0:
        return {
            "both": False,
            "individual": 0.0,
            "crossed": False,
            "slots": list(selection),
        }
    distinct = a != b and boxes[a] != boxes[b]
    match = [
        overlap(boxes[x], t) >= 0.50 for x, t in zip(selection, targets, strict=True)
    ]
    crossed = (
        distinct
        and overlap(boxes[a], targets[1]) >= 0.50
        and overlap(boxes[b], targets[0]) >= 0.50
    )
    return {
        "both": bool(distinct and all(match)),
        "individual": sum(match) / 2,
        "crossed": bool(crossed),
        "slots": list(selection),
    }


def report(inputs, pairs, by_id):
    if len(inputs) != len(pairs):
        raise ValueError("Pair counts differ")
    rows = []
    for raw, (a, b) in zip(inputs, pairs, strict=True):
        photo = a["image_id"]
        if raw["image_id"] != photo or raw["sent_ids"] != [a["sent_id"], b["sent_id"]]:
            raise ValueError("Mismatched human pair")
        boxes = by_id[photo]
        methods = {
            k: method_outcome(v, boxes, [a["target_box"], b["target_box"]])
            for k, v in decode(raw["box_scores"], boxes).items()
        }
        if methods["independent"]["both"] != raw["both_grounded"]:
            raise ValueError(
                "Unexplained discrepancy against original independent scores"
            )
        rows.append({"image_id": photo, "methods": methods})
    stats = {
        m: {
            k: interval([r["methods"][m][k] for r in rows])
            for k in ("both", "individual", "crossed")
        }
        for m in ("independent", "distinct", "contrastive")
    }
    comparisons = {}
    for old, new in [("independent", "distinct"), ("distinct", "contrastive")]:
        d = np.array(
            [
                int(r["methods"][new]["both"]) - int(r["methods"][old]["both"])
                for r in rows
            ]
        )
        comparisons[f"{new}_minus_{old}"] = {
            **interval(d),
            "corrected": int(sum(d > 0)),
            "lost": int(sum(d < 0)),
        }
    partition = {}
    for method in ("independent", "distinct", "contrastive"):
        states = [r["methods"][method] for r in rows]
        correct = sum(x["both"] for x in states)
        crossed_only = sum(x["crossed"] and not x["both"] for x in states)
        partition[method] = {
            "correct_order": correct,
            "opposite_order_only": crossed_only,
            "misses_unordered_targets": len(states) - correct - crossed_only,
        }
    return {
        "summary": stats,
        "contrasts": comparisons,
        "error_partition": partition,
        "rows": rows,
    }


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--panel", type=Path, default=Path("data/local/frontier/swap-panel.json")
    )
    p.add_argument(
        "--index", type=Path, default=Path("data/local/whole-scenes/expanded.npz")
    )
    p.add_argument("--out", type=Path, default=Path("reports/results/frontier"))
    args = p.parse_args()
    pairs = json.loads(args.panel.read_text())
    with np.load(args.index) as index:
        mapping = {int(Path(str(s)).stem): i for i, s in enumerate(index["image_ids"])}
        regions = index["regions"]
    by_id = {}
    for a, _ in pairs:
        image = a["image_id"]
        slots = regions[mapping[image]]
        by_id[image] = (slots[slots[:, 0] > 0, 2:].astype(float) / 255).tolist()
    results = {}
    for model in ("tinyclip", "siglip2"):
        for suffix in ("", "-context"):
            name = model + suffix
            data = json.loads((args.out / f"swap-{name}.json").read_text())
            results[name] = report(data["rows"], pairs, by_id)
    write(args.out / "swap-decoders.json", results)


if __name__ == "__main__":
    main()
