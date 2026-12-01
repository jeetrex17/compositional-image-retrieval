"""Evaluate explicit shared object bindings on held-out matched photo-composites."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SIDES = ("positive", "negative")
SEED = 2026
SIGLIP_MODEL = "google/siglip2-base-patch16-224"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_test(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    blocks = defaultdict(set)
    for row in rows:
        blocks[row["source_block"]].add(row["split"])
        for side in SIDES:
            file = Path(row[side])
            if file.is_absolute() or ".." in file.parts or not file.name:
                raise ValueError("Invalid relative composite image path")
    names = [r[k] for r in rows for k in SIDES]
    if len(set(names)) != len(names) or len({r["pair_id"] for r in rows}) != len(rows):
        raise ValueError("Expected unique images and pair IDs")
    if any(len(parts) != 1 for parts in blocks.values()):
        raise ValueError("A source block occurs in more than one split")
    result = [r for r in rows if r["split"] == "test"]
    if not result:
        raise ValueError("No held-out test pairs")
    return result


def oracle_rows(rows):
    return {
        row[side]: [
            {"label": o["label"], "box": o[side + "_box"], "score": 1.0}
            for o in row["objects"]
        ]
        for row in rows
        for side in SIDES
    }


def read_detections(path, rows):
    required = {r[side] for r in rows for side in SIDES}
    aliases = {Path(image).name: image for image in required}
    if len(aliases) != len(required):
        raise ValueError("Ambiguous composite image basenames")
    data = {}
    with path.open() as source:
        for line in source:
            entry = json.loads(line)
            name = entry["image_id"]
            key = name if name in required else aliases.get(name)
            if key is None:
                continue  # An all-split detection file also includes development photos.
            if key in data:
                raise ValueError(f"Duplicate detector record for {key}")
            data[key] = entry["detections"]
    missing = required - data.keys()
    if missing:
        raise ValueError(f"Missing detector records for {len(missing)} images")
    return data


def objects_localized(reference, predicted):
    """Require a distinct same-class detection at IoU >= 0.5 for every reference box."""
    choices = []
    for target in reference:
        a = np.asarray(target["box"])
        a_area = (a[2:] - a[:2]).prod()
        matching = []
        for i, d in enumerate(predicted):
            if d["label"] != target["label"]:
                continue
            b = np.asarray(d["box"])
            overlap = np.maximum(
                np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0
            ).prod()
            union = a_area + (b[2:] - b[:2]).prod() - overlap
            if union > 0 and overlap / union >= 0.5:
                matching.append(i)
        choices.append(matching)
    choices.sort(key=len)

    def assign(depth, taken):
        return depth == len(choices) or any(
            assign(depth + 1, taken | {slot})
            for slot in choices[depth]
            if slot not in taken
        )

    return assign(0, set())


def score_pairs(rows, data, source):
    from .scene_index import SceneIndex, SceneQuery

    idx = SceneIndex.build(
        [{"image_id": image, "detections": dets} for image, dets in data.items()]
    )
    positions = {image: i for i, image in enumerate(idx.image_ids)}
    cache = {}
    results = []
    for row in rows:
        contents = row["query"]
        key = json.dumps(contents, sort_keys=True)
        if key not in cache:
            query = SceneQuery.from_dict(contents)
            match = {
                hit.image_id: hit
                for hit in idx.search(query, method="bound", limit=None)
            }
            cache[key] = match, idx.scores(query, method="independent")
        bound, independent = cache[key]
        matches = [bound.get(row[side]) for side in SIDES]
        record = {
            source + "_bound": [hit.score if hit else 0.0 for hit in matches],
            source + "_independent": [
                float(independent[positions[row[side]]]) for side in SIDES
            ],
        }
        if source == "detector":
            record["detector_witnesses"] = [hit.boxes if hit else {} for hit in matches]
            record["all_pasted_objects_localized"] = [
                objects_localized(
                    [
                        {"label": o["label"], "box": o[side + "_box"]}
                        for o in row["objects"]
                    ],
                    data[row[side]],
                )
                for side in SIDES
            ]
            required = Counter(contents["objects"].values())
            record["coverage"] = [
                not (required - Counter(d["label"] for d in data[row[s]]))
                for s in SIDES
            ]
        results.append(record)
    return results


def block_interval(values, blocks, seed, draws):
    groups, labels, counts = np.unique(blocks, return_inverse=True, return_counts=True)
    if len(groups) < 2:
        return None
    totals = np.bincount(labels, weights=values)
    rng = np.random.default_rng(seed)
    picks = rng.integers(len(groups), size=(draws, len(groups)))
    sample = totals[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return np.quantile(sample, [0.025, 0.975]).tolist()


def twin_summary(rows, correct, draws):
    if not any("twin_id" in r for r in rows):
        return {}
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row.get("twin_id"), []).append(i)
    if None in groups or any(len(indices) != 2 for indices in groups.values()):
        raise ValueError("Expected exactly two query cases for each group of twins")
    indices = np.asarray(list(groups.values()))
    blocks = [rows[i]["source_block"] for i, _ in indices]
    if any(
        (rows[i]["source_block"], rows[i]["family"])
        != (rows[j]["source_block"], rows[j]["family"])
        for i, j in indices
    ):
        raise ValueError("Both twins must share a family and source block")
    scores = {}
    for name, wins in correct.items():
        both = wins[indices].all(axis=1)
        scores[name] = {
            "wins": int(both.sum()),
            "accuracy": float(both.mean()),
            "ci95": block_interval(both, blocks, SEED, draws),
        }
    return {"twins": {"count": len(indices), "both_correct": scores}}


def coverage_summary(rows, correct):
    result = {}
    for title, key in (
        ("all_query_classes_in_both", "coverage"),
        ("all_pasted_instances_localized_in_both", "all_pasted_objects_localized"),
    ):
        covered = np.asarray([all(row[key]) for row in rows])
        result[title] = {
            name: {
                "pairs": int(mask.sum()),
                "detector_bound_wins": int(correct["detector_bound"][mask].sum()),
                "detector_independent_wins": int(
                    correct["detector_independent"][mask].sum()
                ),
            }
            for name, mask in (("covered", covered), ("uncovered", ~covered))
        }
    return result


def group_summary(rows, draws):
    blocks = [r["source_block"] for r in rows]
    names = [
        "oracle_bound",
        "oracle_independent",
        "detector_bound",
        "detector_independent",
    ]
    if "siglip2" in rows[0]:
        names.append("siglip2")
    scores = {}
    correct = {}
    for name in names:
        positive, negative = np.asarray([r[name] for r in rows], dtype=float).T
        if not np.isfinite([positive, negative]).all():
            raise ValueError("Non-finite score")
        wins = positive > negative
        correct[name] = wins
        scores[name] = {
            "wins": int(wins.sum()),
            "ties": int((positive == negative).sum()),
            "losses": int((positive < negative).sum()),
            "accuracy": float(wins.mean()),
            "ci95": block_interval(wins, blocks, SEED, draws),
        }
    delta = correct["detector_bound"].astype(int) - correct[
        "detector_independent"
    ].astype(int)
    return dict(
        pairs=len(rows),
        source_blocks=len(set(blocks)),
        scores=scores,
        by_detector_coverage=coverage_summary(rows, correct),
        **twin_summary(rows, correct, draws),
        images_with_all_pasted_instances_localized=sum(
            sum(r["all_pasted_objects_localized"]) for r in rows
        ),
        pairs_with_all_pasted_instances_localized=sum(
            all(r["all_pasted_objects_localized"]) for r in rows
        ),
        both_images_have_all_query_classes=sum(all(r["coverage"]) for r in rows),
        paired_bound_minus_independent={
            "delta": float(delta.mean()),
            "wins": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()),
            "ci95": block_interval(delta, blocks, SEED, draws),
        },
    )


def summarize(rows, draws=2000):
    families = sorted({r["family"] for r in rows})
    return {
        "overall": group_summary(rows, draws),
        "by_family": {
            f: group_summary([r for r in rows if r["family"] == f], draws)
            for f in families
        },
        "protocol": f"Test split only. Prefer the positive image strictly over its same-assets counterfactual. Ties fail. All rendered photos retained. {draws:,} paired bootstrap draws over source blocks, seed {SEED}.",
        "coverage": "Class counts use predictions before index truncation. Localization diagnostic requires a distinct same-class detected box at IoU >= 0.5 for every pasted instance, including distractors.",
    }


def read_dense(path, rows, manifest):
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["manifest_sha256"]) != sha(manifest):
            raise ValueError("Dense scores reference another manifest")
        if "model" not in archive or str(archive["model"]) != SIGLIP_MODEL:
            raise ValueError("Unexpected dense score model")
        ids = archive["pair_ids"].tolist()
        scores = archive["scores"]
    if (
        ids != [r["pair_id"] for r in rows]
        or scores.shape != (len(rows), 2)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Dense scores disagree with expected pairs or shape")
    return scores.tolist()


def write_dense(rows, args):
    from .relation_external import encode_siglip, load_checkpoint

    paths = [args.manifest.parent / row[side] for row in rows for side in SIDES]
    captions = sorted({row["caption"] for row in rows})
    lookup = {caption: i for i, caption in enumerate(captions)}
    model = load_checkpoint("siglip2", args.model)
    scores = encode_siglip(paths, captions, model, args.device, args.batch_size)
    positions = np.arange(len(rows))
    selected = scores[[lookup[r["caption"]] for r in rows], positions * 2]
    alternatives = scores[[lookup[r["caption"]] for r in rows], positions * 2 + 1]
    with args.output.open("xb") as out:
        np.savez_compressed(
            out,
            scores=np.column_stack((selected, alternatives)),
            pair_ids=[r["pair_id"] for r in rows],
            manifest_sha256=sha(args.manifest),
            model=SIGLIP_MODEL,
            device=args.device,
        )


def owl_detections(proposals, scores, labels, size):
    """Fixed 80-noun zero-shot detections with within-class IoU suppression."""
    classes = scores.argmax(axis=1)
    conf = scores[np.arange(len(classes)), classes]
    center, size_xy = proposals[:, :2], proposals[:, 2:]
    boxes = np.c_[center - size_xy / 2, center + size_xy / 2]
    scale = max(size) / np.asarray([*size, *size], dtype=float)
    boxes = np.clip(boxes * scale, 0, 1)
    wh = boxes[:, 2:] - boxes[:, :2]
    area = wh.prod(axis=1)
    active = (conf >= 0.1) & (wh > 0).all(axis=1)
    order = np.argsort(-conf, kind="stable")
    detections = []
    for i in order[active[order]]:
        if not active[i]:
            continue
        detections.append(
            {
                "label": labels[classes[i]],
                "score": float(conf[i]),
                "box": boxes[i].tolist(),
            }
        )
        if len(detections) == 24:
            break
        overlap = np.maximum(
            0,
            np.minimum(boxes[i, 2:], boxes[:, 2:])
            - np.maximum(boxes[i, :2], boxes[:, :2]),
        ).prod(axis=1)
        iou = overlap / np.maximum(1e-12, area[i] + area - overlap)
        active[(classes == classes[i]) & (iou > 0.5)] = False
    return detections


def write_owl(rows, args):
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    from .relation_eval import load_instances
    from .relation_external import load_checkpoint, read_rgb

    labels = sorted(c["name"] for c in load_instances(args.categories)["categories"])
    if len(set(labels)) != 80:
        raise ValueError("Expected the complete 80-category COCO vocabulary")
    paths = sorted(r[side] for r in rows for side in SIDES)
    pinned = load_checkpoint("owlv2", args.model)
    processor = Owlv2Processor.from_pretrained(pinned)
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    model = (
        Owlv2ForObjectDetection.from_pretrained(pinned, dtype=dtype)
        .eval()
        .to(args.device)
    )
    prompts = [f"a photo of a {noun}" for noun in labels]
    with TemporaryDirectory(dir=args.output.parent) as tmp, torch.inference_mode():
        temp = Path(tmp) / "detections.jsonl"
        with temp.open("x") as stream:
            for start in range(0, len(paths), args.batch_size):
                names = paths[start : start + args.batch_size]
                images = read_rgb([args.manifest.parent / n for n in names])
                batch = processor(
                    text=[prompts] * len(images), images=images, return_tensors="pt"
                )
                output = model(**batch.to(device=args.device, dtype=dtype))
                boxes = output.pred_boxes.float().cpu().numpy()
                confidences = output.logits.float().sigmoid().cpu().numpy()
                for name, im, box, score in zip(
                    names, images, boxes, confidences, strict=True
                ):
                    dets = owl_detections(box, score, labels, im.size)
                    stream.write(
                        json.dumps({"image_id": name, "detections": dets}) + "\n"
                    )
                if start % 40 == 0:
                    print(f"{start + len(names)}/{len(paths)}", flush=True)
        os.link(temp, args.output)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    dense = sub.add_parser("siglip")
    owl = sub.add_parser("owl")
    owl.add_argument(
        "--categories",
        type=Path,
        default=Path("data/local/coco/downloads/annotations_trainval2017.zip"),
    )
    for parser, default_size in ((dense, 8), (owl, 1)):
        parser.add_argument("--model", type=Path)
        parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
        parser.add_argument("--batch-size", type=int, default=default_size)
    score = sub.add_parser("score")
    score.add_argument("--detections", type=Path, required=True)
    score.add_argument("--dense", type=Path)
    for parser in (score, dense, owl):
        parser.add_argument("--manifest", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists() or (
        args.action in {"siglip", "owl"} and args.batch_size <= 0
    ):
        p.error("Choose a new output path and positive batch size")
    rows = read_test(args.manifest)
    if args.action in {"owl", "siglip"}:
        (write_owl if args.action == "owl" else write_dense)(rows, args)
        return 0
    oracle = score_pairs(rows, oracle_rows(rows), "oracle")
    actual = score_pairs(rows, read_detections(args.detections, rows), "detector")
    dense = read_dense(args.dense, rows, args.manifest) if args.dense else None
    evidence = [
        {
            **{
                k: r[k]
                for k in ("pair_id", "family", "source_block", "caption", *SIDES)
            },
            **a,
            **b,
            **({"twin_id": r["twin_id"]} if "twin_id" in r else {}),
            **({"siglip2": dense[i]} if dense else {}),
        }
        for i, (r, a, b) in enumerate(zip(rows, oracle, actual, strict=True))
    ]
    summary = {
        **summarize(evidence),
        "manifest_sha256": sha(args.manifest),
        "detector_output_sha256": sha(args.detections),
        "dense_sha256": sha(args.dense) if args.dense else None,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output / "pairs.jsonl").open("x") as out:
        for record in evidence:
            out.write(json.dumps(record) + "\n")
    print(json.dumps(summary["overall"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
