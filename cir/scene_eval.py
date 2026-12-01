"""Frozen same-instance retrieval judgments on real COCO photographs."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile
import hashlib
import json

import numpy as np


POLICY = {
    "sources": "Official COCO instance annotations. No detector scores used for query selection.",
    "truth": "Noncrowd objects with annotated area >=0.5% of frame. Distinct endpoint instances and a middle category distinct from each endpoint. On the selected axis, centers must differ by >=5% of the frame.",
    "foil": "The two clauses can both be satisfied, with distinct outer objects, but never using a single middle instance.",
    "selection": "On validation require >=5 positive photos and >=3 foils. Take up to 12 per axis by descending min(positives, foils), then descending positives and lexical key. Inverse expressions sharing assignments appear once.",
    "primary": "Macro AUC ranking all true chains against disconnected-witness foils. Ties count half. Compare bound vs independent clauses; positive-only nDCG@10 and set recall@10 are secondary.",
    "uncertainty": "Paired percentile bootstrap over sorted noun multisets, 2000 draws, seed 2026; conditional on this gallery and selected queries.",
    "scaling": "Freeze queries on val. Rejudge train with identical independent annotations. Report both pooled relevant results and retention of known val targets as the gallery expands. The COCO detector was pretrained on COCO train.",
    "caveat": "Labels are derived from projected centers of annotated boxes. The official annotations can miss objects. Natural visual interpretation and interaction roles can differ.",
}


@contextmanager
def records(archive, split, field):
    import ijson

    with (
        ZipFile(archive) as z,
        z.open(f"annotations/instances_{split}2017.json") as src,
    ):
        yield ijson.items(src, field + ".item", use_float=True)


def read_boxes(archive, split, *, geometric_records=False):
    """Stream segmentation polygons without retaining the full COCO annotation document."""
    with records(archive, split, "images") as rows:
        dims = {r["id"]: (r["width"], r["height"]) for r in rows}
    with records(archive, split, "categories") as rows:
        names = {r["id"]: r["name"] for r in rows}
    boxes = {i: [] for i in dims}
    with records(archive, split, "annotations") as anns:
        for r in anns:
            i = r["image_id"]
            w, h = dims[i]
            x, y, bw, bh = r["bbox"]
            if r["iscrowd"] or r["area"] < 0.005 * w * h or min(bw, bh) <= 0:
                continue
            name = names[r["category_id"]]
            if geometric_records:
                box = [
                    max(0, x / w),
                    max(0, y / h),
                    min(1, (x + bw) / w),
                    min(1, (y + bh) / h),
                ]
                if box[0] < box[2] and box[1] < box[3]:
                    boxes[i].append({"label": name, "score": 1.0, "box": box})
            else:
                boxes[i].append((name, (x + bw / 2) / w, (y + bh / 2) / h))
    return boxes


def photo_keys(objects):
    true, possible = set(), set()
    for axis, direction in ((1, "horizontal"), (2, "vertical")):
        aggregate = defaultdict(lambda: (defaultdict(set), defaultdict(set)))
        for mid in objects:
            before, after = defaultdict(set), defaultdict(set)
            for index, outer in enumerate(objects):
                if mid[0] == outer[0]:
                    continue
                delta = outer[axis] - mid[axis]
                if delta <= -0.05:
                    before[outer[0]].add(index)
                if delta >= 0.05:
                    after[outer[0]].add(index)
            true.update((a, mid[0], c, direction) for a, c in product(before, after))
            all_before, all_after = aggregate[mid[0]]
            for existing, new in ((all_before, before), (all_after, after)):
                for category, ids in new.items():
                    existing[category].update(ids)
        for middle, (all_before, all_after) in aggregate.items():
            for a, c in product(all_before, all_after):
                if a != c or len(all_before[a] | all_after[c]) >= 2:
                    possible.add((a, middle, c, direction))
    return true, possible - true


def judge(photos, only=None):
    judgments = defaultdict(lambda: ([], []))
    for image_id, objects in photos.items():
        for kind, keys in enumerate(photo_keys(objects)):
            for key in keys if only is None else keys & only:
                judgments[key][kind].append(image_id)
    return judgments


def select(judgments):
    out = []
    for axis in ("horizontal", "vertical"):
        pool = [
            (key, p, f)
            for key, (p, f) in judgments.items()
            if key[-1] == axis and len(p) >= 5 and len(f) >= 3
        ]
        pool.sort(key=lambda v: (-min(len(v[1]), len(v[2])), -len(v[1]), v[0]))
        out.extend(
            {"key": list(key), "positive": sorted(p), "foil": sorted(f)}
            for key, p, f in pool[:12]
        )
    return out


def metrics(ids, scores, positive, foils, limit=10, *, abstain=True):
    ids = np.asarray(ids)
    scores = np.asarray(scores)
    if len(ids) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per image")
    selected = np.flatnonzero(scores > 0) if abstain else np.arange(len(ids))
    top = selected[np.lexsort((ids[selected], -scores[selected]))[:limit]]
    hits = np.isin(ids[top], positive)
    discount = 1 / np.log2(np.arange(limit) + 2)
    p = scores[np.isin(ids, positive)]
    f = np.sort(scores[np.isin(ids, foils)])
    if len(p) != len(positive) or len(f) != len(foils) or not len(p) or not len(f):
        raise ValueError("All positive and foil IDs must exist in the gallery")
    left = np.searchsorted(f, p, "left")
    right = np.searchsorted(f, p, "right")
    return {
        "ndcg@10": float(discount[: len(top)][hits].sum() / discount[: len(p)].sum()),
        "recall@10": float(hits.sum() / len(p)),
        "foil_auc": float((left + right).mean() / (2 * len(f))),
        "positive_supported": int(np.count_nonzero(p)),
        "foil_supported": int(np.count_nonzero(f)),
        "top": ids[top].tolist(),
    }


def program(key):
    a, b, c, axis = key
    relation = {"horizontal": "left", "vertical": "above"}[axis]
    return {
        "objects": {"a": a, "b": b, "c": c},
        "relations": [["a", relation, "b"], ["b", relation, "c"]],
    }


def id_digest(image_ids):
    """Digest an unordered set of numeric COCO IDs in a machine-independent format."""
    values = np.sort(np.fromiter(image_ids, dtype="<i8")).astype("<i8", copy=False)
    return hashlib.sha256(values.tobytes()).hexdigest()


def freeze(args):
    gallery = read_boxes(args.annotations, "val")
    rows = select(judge(gallery))
    if not rows:
        raise ValueError("No queries meet the frozen minimum support")
    obj = {
        "policy": POLICY,
        "validation_images": len(gallery),
        "validation_id_sha256": id_digest(gallery),
        "queries": rows,
    }
    if args.train:
        train = read_boxes(args.annotations, "train")
        if set(gallery) & set(train):
            raise ValueError("Expected disjoint COCO train/val IDs")
        judged = judge(train, {tuple(row["key"]) for row in rows})
        obj["training_images"] = len(train)
        obj["pooled_id_sha256"] = id_digest(set(train) | set(gallery))
        for row in rows:
            p, f = judged[tuple(row["key"])]
            row["train_positive"] = sorted(p)
            row["train_foil"] = sorted(f)
    return obj


def intervals(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(sorted(row["key"][:3]))].append(row)
    metrics_ = ("foil_auc", "ndcg@10", "recall@10")
    rng = np.random.default_rng(2026)
    order = rng.integers(0, len(grouped), size=(2000, len(grouped)))
    summary = {
        m: {k: float(np.mean([r[m][k] for r in rows])) for k in metrics_}
        for m in ("bound", "independent")
    }
    delta = {}
    for key in metrics_:
        clusters = [
            [r["bound"][key] - r["independent"][key] for r in group]
            for group in grouped.values()
        ]
        total = np.array([sum(c) for c in clusters])
        size = np.array([len(c) for c in clusters])
        boot = total[order].sum(axis=1) / size[order].sum(axis=1)
        delta[key] = {
            "difference": float(total.sum() / size.sum()),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    return {
        "macro": summary,
        "bound_minus_independent": delta,
        "bootstrap_noun_groups": len(grouped),
    }


def score_index(idx, protocol, *, pooled=False):
    from .scene_index import SceneQuery

    ids = np.array([int(Path(x).stem) for x in idx.image_ids])
    expected = protocol["validation_images"] + (
        protocol["training_images"] if pooled else 0
    )
    if len(ids) != expected or len(np.unique(ids)) != len(ids):
        raise ValueError(f"Expected {expected} unique numeric COCO image IDs")
    checksum = id_digest(ids)
    expected_hash = protocol.get(
        "pooled_id_sha256" if pooled else "validation_id_sha256"
    )
    if expected_hash and checksum != expected_hash:
        raise ValueError("The indexed image IDs differ from the frozen COCO gallery.")
    rows = []
    for q in protocol["queries"]:
        out = {"key": q["key"]}
        p = q["positive"] + (q["train_positive"] if pooled else [])
        f = q["foil"] + (q["train_foil"] if pooled else [])
        for method in ("bound", "independent"):
            start = perf_counter_ns()
            scores = idx.scores(SceneQuery.from_dict(program(q["key"])), method=method)
            elapsed = (perf_counter_ns() - start) / 1e6
            result = metrics(ids, scores, p, f)
            result["held_val_targets_at_10"] = len(
                set(result["top"]) & set(q["positive"])
            )
            result["scoring_ms"] = elapsed
            out[method] = result
        rows.append(out)
    held_recall = {
        method: float(
            np.mean(
                [
                    r[method]["held_val_targets_at_10"] / len(q["positive"])
                    for r, q in zip(rows, protocol["queries"], strict=True)
                ]
            )
        )
        for method in ("bound", "independent")
    }
    return {
        "gallery_size": len(ids),
        "gallery_id_sha256": checksum,
        "queries": rows,
        "held_val_recall@10": held_recall,
        **intervals(rows),
    }


def score(args):
    from .scene_index import SceneIndex

    protocol = json.loads(args.protocol.read_text())
    if protocol["policy"] != POLICY:
        raise ValueError("Query protocol differs from the frozen policy")
    if args.oracle:

        def gold_records():
            for split in ("val", "train") if args.pooled else ("val",):
                geometry = read_boxes(args.annotations, split, geometric_records=True)
                for i, g in geometry.items():
                    yield {"image_id": f"{i:012}.jpg", "detections": g}

        idx = SceneIndex.build(gold_records(), slots=16)
    else:
        idx = SceneIndex.load(args.index)
    report = score_index(idx, protocol, pooled=args.pooled)
    report.update(
        protocol_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
        oracle=args.oracle,
    )
    return report


def caption(key):
    first, middle, last, axis = key
    near, far = {
        "horizontal": ("to the left of", "to the right of"),
        "vertical": ("above", "below"),
    }[axis]

    def article(noun):
        return "an" if noun[0].lower() in "aeiou" else "a"

    final = "another" if first == last else article(last)
    return (
        f"a photo of {article(first)} {first} {near} {article(middle)} {middle}"
        f" and {final} {last} {far} that same {middle}."
    )


def global_scores(args):
    from .relation_external import CHECKPOINTS, encode_siglip, load_checkpoint

    protocol = json.loads(args.protocol.read_text())
    if protocol["policy"] != POLICY or args.batch_size < 1:
        raise ValueError("Expected the fixed COCO policy and positive batch size.")
    if args.scores and args.scores.exists():
        raise FileExistsError("Choose a fresh matrix output file.")
    paths = sorted(args.images.glob("*.jpg"), key=lambda path: int(path.stem))
    ids = np.array([int(path.stem) for path in paths], dtype=np.int64)
    if (
        len(ids) != protocol["validation_images"]
        or id_digest(ids) != protocol["validation_id_sha256"]
    ):
        raise ValueError(
            "The image directory does not match the frozen COCO validation gallery."
        )
    query_rows = protocol["queries"]
    captions = [caption(row["key"]) for row in query_rows]
    model = load_checkpoint("siglip2", args.model)
    start = perf_counter_ns()
    scores = encode_siglip(paths, captions, model, args.device, args.batch_size)
    if scores.shape != (len(captions), len(ids)):
        raise ValueError("Expected one finite SigLIP2 score per caption and photo.")
    rows = []
    for query, query_text, values in zip(query_rows, captions, scores, strict=True):
        result = metrics(ids, values, query["positive"], query["foil"], abstain=False)
        rows.append(
            {
                **{k: result[k] for k in ("foil_auc", "ndcg@10", "recall@10", "top")},
                "key": query["key"],
                "caption": query_text,
            }
        )
    if args.scores:
        with args.scores.open("xb") as out:
            np.savez_compressed(
                out, image_ids=ids, captions=np.array(captions), scores=scores
            )
    return dict(
        model=CHECKPOINTS["siglip2"],
        gallery_size=len(ids),
        gallery_id_sha256=id_digest(ids),
        protocol_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
        device=args.device,
        batch_size=args.batch_size,
        elapsed_seconds=(perf_counter_ns() - start) / 1e9,
        queries=rows,
        macro={
            k: float(np.mean([row[k] for row in rows]))
            for k in ("ndcg@10", "recall@10", "foil_auc")
        },
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--annotations",
        type=Path,
        default=Path("data/local/coco/downloads/annotations_trainval2017.zip"),
    )
    commands = p.add_subparsers(dest="action", required=True)
    f = commands.add_parser("freeze")
    f.add_argument(
        "--train",
        action="store_true",
        help="Also rejudge the fixed queries on all training photos",
    )
    s = commands.add_parser("score")
    s.add_argument("--protocol", required=True, type=Path)
    mode = s.add_mutually_exclusive_group(required=True)
    mode.add_argument("--index", type=Path)
    mode.add_argument("--oracle", action="store_true")
    s.add_argument("--pooled", action="store_true")
    g = commands.add_parser("global", help="Frozen SigLIP2 validation baseline")
    g.add_argument("--protocol", required=True, type=Path)
    g.add_argument("--images", type=Path, default=Path("data/local/coco/val2017"))
    g.add_argument(
        "--model", type=Path, default=Path("data/local/relations/models/siglip2")
    )
    g.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    g.add_argument("--batch-size", type=int, default=8)
    g.add_argument(
        "--scores", type=Path, help="Optional fresh .npz for all query/gallery scores"
    )
    for cmd in (s, f, g):
        cmd.add_argument("--output", required=True, type=Path)
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("Choose a fresh output file")
    report = {"freeze": freeze, "score": score, "global": global_scores}[args.action](
        args
    )
    with args.output.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(json.dumps(report.get("macro", {"queries": len(report["queries"])})))


if __name__ == "__main__":
    main()
