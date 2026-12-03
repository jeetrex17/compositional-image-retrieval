"""Paired referring expressions with identical image and target category."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .frontier_owl import forward, load_owl, normalized_boxes
from .ref_swap import interval
from .witness_audit import iou


def assignment(scores, boxes):
    """Exact max-sum ordered pair with nonoverlapping-enough predicted regions."""
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    valid = areas > 0
    if valid.sum() < 2:
        return None
    a, b = scores.T
    best_score = -np.inf
    best = None
    max_b = b[valid].max()
    for i in np.argsort(-a, kind="stable"):
        if a[i] + max_b < best_score:
            break
        if not valid[i]:
            continue
        intersect = np.maximum(
            0,
            np.minimum(boxes[i, 2:], boxes[:, 2:])
            - np.maximum(boxes[i, :2], boxes[:, :2]),
        ).prod(axis=1)
        feasible = valid & (intersect < 0.5 * (areas[i] + areas - intersect))
        if not feasible.any():
            continue
        j = int(np.argmax(np.where(feasible, b, -np.inf)))
        pair = (int(i), j)
        value = a[i] + b[j]
        if value > best_score or (value == best_score and pair < best):
            best_score, best = value, pair
    return best


def twin_choices(scores, boxes):
    scores = scores.astype(float)
    margin = scores[:, 0] - scores[:, 1]
    return dict(
        independent=tuple(scores.argmax(axis=0).tolist()),
        distinct=assignment(scores, boxes),
        contrastive=assignment(np.c_[margin, -margin], boxes),
    )


def outcome(choice, boxes, targets):
    selected = np.zeros((2, 4)) if choice is None else boxes[list(choice)]
    ov = np.array([[iou(b, g) for g in targets] for b in selected])
    distinct = choice is not None and not np.array_equal(*selected)
    return dict(
        indices=choice,
        boxes=selected.tolist(),
        ious=ov.tolist(),
        correct=(ov.diagonal() >= 0.5).tolist(),
        both=bool(distinct and np.all(ov.diagonal() >= 0.5)),
        crossed=bool(distinct and min(ov[0, 1], ov[1, 0]) >= 0.5),
    )


def ceiling(boxes, targets):
    """Separate oracle availability from the nonoverlap constraint used in decoding."""
    allowed = []
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    for t in np.asarray(targets):
        inter = np.maximum(
            0, np.minimum(boxes[:, 2:], t[2:]) - np.maximum(boxes[:, :2], t[:2])
        ).prod(axis=1)
        allowed.append(
            np.flatnonzero(inter >= 0.5 * (areas + (t[2:] - t[:2]).prod() - inter))
        )
    distinct = False
    for i in allowed[0]:
        other = boxes[allowed[1]]
        if np.any(np.any(other != boxes[i], axis=1)):
            distinct = True
        inter = np.maximum(
            0,
            np.minimum(other[:, 2:], boxes[i, 2:])
            - np.maximum(other[:, :2], boxes[i, :2]),
        ).prod(axis=1)
        if np.any(inter < 0.5 * (areas[allowed[1]] + areas[i] - inter)):
            return True, True
    return distinct, False


def twin_summary(rows):
    names = ("independent", "distinct", "contrastive")
    both = {m: np.array([int(r[m]["both"]) for r in rows]) for m in names}
    return dict(
        methods={
            m: dict(
                both=int(both[m].sum()),
                individual=sum(sum(r[m]["correct"]) for r in rows),
                crossed=sum(r[m]["crossed"] for r in rows),
                both_rate=interval(both[m]),
            )
            for m in names
        },
        paired={
            f"{x}_minus_{y}": interval(both[x] - both[y])
            for x, y in (
                ("distinct", "independent"),
                ("contrastive", "distinct"),
                ("contrastive", "independent"),
            )
        },
    )


def owl_twins(root, output, model_dir, device):
    import torch

    path = root / "swap-panel.json"
    model, proc, dtype = load_owl(model_dir, device)
    image_ids = []
    patches = []
    patch_logits = []
    with torch.inference_mode():
        for a, b in json.loads(path.read_text()):
            if a["image_id"] != b["image_id"]:
                raise ValueError("Mismatched source images")
            with Image.open(root / a["image"]) as source:
                image = source.convert("RGB")
            raw, coords = forward(
                model, proc, dtype, device, image, [a["text"], b["text"]]
            )
            boxes = normalized_boxes(coords, image.size)
            image_ids.append(a["image_id"])
            patches.append(boxes)
            patch_logits.append(raw)
            if len(image_ids) % 16 == 0:
                print(f"{len(image_ids)} twin images scored", flush=True)
    pred = root / "owl-twin-patches.npz"
    np.savez_compressed(
        pred,
        boxes=patches,
        scores=patch_logits,
        image_ids=image_ids,
    )
    replay(root, output)


def replay(root, output):
    path = root / "swap-panel.json"
    pred = root / "owl-twin-patches.npz"
    pairs = json.loads(path.read_text())
    rows = []
    selected_ranks = {k: [] for k in ("independent", "distinct", "contrastive")}
    with np.load(pred, allow_pickle=False) as data:
        if [a["image_id"] for a, _ in pairs] != data["image_ids"].tolist():
            raise ValueError("Patch source IDs and pair panel differ")
        for (a, b), raw, boxes in zip(
            pairs, data["scores"], data["boxes"], strict=True
        ):
            targets = [a["target_box"], b["target_box"]]
            choices = twin_choices(raw, boxes)
            results = {k: outcome(v, boxes, targets) for k, v in choices.items()}
            for name, choice in choices.items():
                if choice is not None:
                    selected_ranks[name].extend(
                        int(np.sum(raw[:, k] > raw[i, k])) + 1
                        for k, i in enumerate(choice)
                    )
            rows.append(
                dict(
                    image_id=a["image_id"],
                    sent_ids=[a["sent_id"], b["sent_id"]],
                    available=ceiling(boxes, targets),
                    **results,
                )
            )
    output.write_text(
        json.dumps(
            dict(
                rows=rows,
                **twin_summary(rows),
                posthoc_selected_rank={
                    k: dict(
                        top10=sum(x <= 10 for x in ranks),
                        median=float(np.median(ranks)) if ranks else None,
                    )
                    for k, ranks in selected_ranks.items()
                },
                ceiling=dict(
                    distinct=sum(r["available"][0] for r in rows),
                    overlap_constrained=sum(r["available"][1] for r in rows),
                ),
                panel_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                patches_sha256=hashlib.sha256(pred.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/local/frontier"))
    p.add_argument(
        "--output", type=Path, default=Path("reports/results/frontier/owl-twins.json")
    )
    p.add_argument(
        "--model", type=Path, default=Path("data/local/relations/models/owlv2")
    )
    p.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    if args.replay:
        return replay(args.root, args.output)
    owl_twins(args.root, args.output, args.model, args.device)


if __name__ == "__main__":
    main()
