"""Evaluate frozen geometric queries across a full image gallery."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

METHODS = ("pairs", "regions", "bag", "tinyclip")
METRICS = ("ndcg@10", "recall@10", "reversal_auc")
PHRASES = {
    "left": "to the left of",
    "right": "to the right of",
    "above": "above",
    "below": "below",
}


@dataclass(frozen=True)
class Query:
    subject: str
    relation: str
    object: str
    relevant: tuple[int, ...]
    reverse: tuple[int, ...]

    def prompt(self):
        return f"the {self.subject} is {PHRASES[self.relation]} the {self.object}"


def load_instances(path):
    if path.suffix == ".zip":
        with (
            ZipFile(path) as archive,
            archive.open("annotations/instances_val2017.json") as member,
        ):
            return json.load(member)
    return json.loads(path.read_text())


def singletons(records, names, image_area):
    counts = Counter(ann["category_id"] for ann in records)
    return sorted(
        (names[ann["category_id"]], ann["bbox"])
        for ann in records
        if counts[ann["category_id"]] == 1
        and not ann["iscrowd"]
        and ann["area"] >= 0.01 * image_area
        and min(ann["bbox"][2:]) > 0
    )


def orientation(first, second, extent, axis):
    gap = 0.02 * extent
    if first[axis] + first[axis + 2] + gap <= second[axis]:
        return -1
    if second[axis] + second[axis + 2] + gap <= first[axis]:
        return 1
    return 0


def judgments(instances, minimum=3):
    """Build queries only from human-annotated masks, labels and geometric box separation."""
    if minimum < 1:
        raise ValueError("Minimum positives must be at least one")
    names = {c["id"]: c["name"] for c in instances["categories"]}
    objects = defaultdict(list)
    for ann in instances["annotations"]:
        objects[ann["image_id"]].append(ann)
    orders = defaultdict(lambda: defaultdict(list))
    for image in instances["images"]:
        i, w, h = image["id"], image["width"], image["height"]
        for (a, first), (b, second) in combinations(
            singletons(objects[i], names, w * h), 2
        ):
            for axis, extent in enumerate((w, h)):
                direction = orientation(first, second, extent, axis)
                if direction:
                    orders[a, b, axis][direction].append(i)
    queries = []
    for (a, b, axis), values in sorted(orders.items()):
        first, second = tuple(sorted(values[-1])), tuple(sorted(values[1]))
        if min(len(first), len(second)) >= minimum:
            low, high = (("left", "right"), ("above", "below"))[axis]
            queries.extend(
                (Query(a, low, b, first, second), Query(a, high, b, second, first))
            )
    ids = tuple(sorted(i["id"] for i in instances["images"]))
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Gallery must have unique image IDs")
    return ids, tuple(queries)


def served_metrics(ids, scores, query, *, abstain, k=10):
    """Use the ideal ranking over *all* positives, even when an index abstains."""
    ids, scores = np.asarray(ids), np.asarray(scores)
    if scores.ndim != 1 or ids.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("One finite score is required per gallery image")
    if k < 1 or not query.relevant or not query.reverse:
        raise ValueError("Cutoff and both judgment sets must be nonempty")
    ranked = np.lexsort((ids, -scores))
    if abstain:
        ranked = ranked[scores[ranked] > 0]
    top = ids[ranked[:k]]
    discount = 1 / np.log2(np.arange(2, k + 2))
    matches = np.isin(top, query.relevant)
    return {
        f"ndcg@{k}": float(
            discount[: len(top)][matches].sum() / discount[: len(query.relevant)].sum()
        ),
        f"recall@{k}": float(matches.sum() / len(query.relevant)),
        "returned": len(top),
        "top": top.tolist(),
    }


def query_metrics(ids, scores, query, k=10):
    ranked = served_metrics(ids, scores, query, k=k, abstain=False)
    scores = np.asarray(scores)
    positive = scores[np.isin(ids, query.relevant)]
    negative = np.sort(scores[np.isin(ids, query.reverse)])
    if len(positive) != len(query.relevant) or len(negative) != len(query.reverse):
        raise ValueError("Ground truth must exactly match gallery IDs")
    wins = np.searchsorted(negative, positive, "left")
    wins_or_ties = np.searchsorted(negative, positive, "right")
    return {
        **ranked,
        "reversal_auc": float(np.mean((wins + wins_or_ties) / (2 * len(negative)))),
    }


def paired_interval(queries, differences, *, draws=2000, seed=2026):
    groups = defaultdict(list)
    for q, d in zip(queries, differences, strict=True):
        groups[tuple(sorted((q.subject, q.object)))].append(d)
    totals = np.asarray([sum(v) for v in groups.values()])
    counts = np.asarray([len(v) for v in groups.values()])
    sampled = np.random.default_rng(seed).integers(
        len(counts), size=(draws, len(counts))
    )
    samples = totals[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return {
        "delta": float(np.mean(differences)),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def evaluate(ids, queries, scores):
    if not queries or set(scores) != set(METHODS):
        raise ValueError("Need frozen queries and scores for each method")
    if any(np.shape(a) != (len(queries), len(ids)) for a in scores.values()):
        raise ValueError("All methods must score every query against the same gallery")
    rows = [
        {
            **asdict(q),
            "methods": {m: query_metrics(ids, scores[m][i], q) for m in METHODS},
            "served": {
                m: served_metrics(ids, scores[m][i], q, abstain=(m != "tinyclip"))
                for m in METHODS
            },
        }
        for i, q in enumerate(queries)
    ]
    values = {
        m: {s: np.array([r["methods"][m][s] for r in rows]) for s in METRICS}
        for m in METHODS
    }
    macro = {
        m: {s: float(v.mean()) for s, v in metrics.items()}
        for m, metrics in values.items()
    }
    contrasts = {
        m: {
            s: paired_interval(queries, values[m][s] - values["regions"][s])
            for s in METRICS
        }
        for m in METHODS
        if m != "regions"
    }
    return {
        "gallery_images": len(ids),
        "queries": len(queries),
        "queries_by_relation": dict(Counter(q.relation for q in queries)),
        "unique_relevant_images": len({i for q in queries for i in q.relevant}),
        "positive_assignments": sum(len(q.relevant) for q in queries),
        "category_pairs": len({(q.subject, q.object) for q in queries}),
        "macro": macro,
        "differences_vs_regions": contrasts,
        "serving_policy": "Grounded methods serve only positive evidence. Dense models always return their top ten. The ideal ranking includes all annotated positives.",
        "serving_macro": {
            m: {
                s: float(np.mean([r["served"][m][s] for r in rows]))
                for s in ("ndcg@10", "recall@10", "returned")
            }
            for m in METHODS
        },
    }, rows


def numeric_id(path):
    name = Path(str(path)).stem
    if not name.isdigit():
        raise ValueError(f"Expected a COCO numeric filename, found {path!r}")
    return int(name)


def relation_scores(idx, ids, queries):
    relation_ids = [numeric_id(i) for i in idx.image_ids]
    if len(set(relation_ids)) != len(ids) or sorted(relation_ids) != list(ids):
        raise ValueError("Detector image IDs differ from benchmark gallery")
    order = np.argsort(relation_ids)
    scores, timing = {}, {}
    for m in ("pairs", "regions", "bag"):
        values, times = [], []
        idx.scores(queries[0].subject, queries[0].relation, queries[0].object, method=m)
        for query in queries:
            start = perf_counter_ns()
            scored = idx.scores(query.subject, query.relation, query.object, method=m)
            times.append((perf_counter_ns() - start) / 1e6)
            values.append(np.asarray(scored)[order])
        scores[m] = np.asarray(values)
        timing[m] = dict(
            median_ms=float(np.median(times)),
            p95_ms=float(np.quantile(times, 0.95)),
            payload_bytes=idx.nbytes(m),
        )
    return scores, timing


def global_scores(ids, queries, index_dir, model, device):
    from .models import CLIPEncoder
    from .search import SearchIndex

    index = SearchIndex.load(index_dir)
    if (
        sorted(index.image_ids) != list(ids)
        or Path(index.model_id or "").resolve() != model.resolve()
    ):
        raise ValueError("TinyCLIP gallery or encoder differs from the recorded index")
    encoder = CLIPEncoder(str(model), device)
    values = []
    for start in range(0, len(queries), 64):
        prompts = [q.prompt() for q in queries[start : start + 64]]
        rankings, scores = index.search(encoder.encode_texts(prompts), len(ids))
        values.extend(np.take_along_axis(scores, np.argsort(rankings, axis=1), axis=1))
    return np.asarray(values)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def protocol(queries):
    return {
        "source": "COCO 2017 validation instance categories, masks and boxes",
        "selection": "Different singleton categories, noncrowd, mask >=1% area, full-frame box gap >=2% of axis; both polarities >=3 positive photos; alphabetical subject.",
        "primary": "Macro binary nDCG@10 for pairs minus equal-byte regions",
        "secondary": "Set recall@10 and reversal AUC over positives against reverse-order positives (ties = 0.5)",
        "ties": "Sort score descending then numeric image ID ascending.",
        "uncertainty": "Paired noun-pair cluster percentile bootstrap, 2000 draws, seed 2026, fixed gallery.",
        "limitations": "Positive labels come from position in the image plane and supplied COCO annotations. Treating unjudged photos as nonrelevant can penalize correct matches, especially for cluttered images. Multiple queries may share images across clusters.",
        "judgments_sha256": hashlib.sha256(
            json.dumps([asdict(q) for q in queries], sort_keys=True).encode()
        ).hexdigest(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("data/local/coco/downloads/annotations_trainval2017.zip"),
    )
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, default=Path("data/local/index"))
    parser.add_argument("--model", type=Path, default=Path("data/local/tinyclip"))
    parser.add_argument(
        "--device", choices=("cpu", "mps", "cuda", "auto"), default="auto"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--save-index",
        type=Path,
        help="Save the validated detector index at a fresh path.",
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Use a fresh output directory")
    if args.save_index and args.save_index.exists():
        parser.error("Use a fresh relation index path")
    from .relation_index import RelationIndex

    ids, queries = judgments(load_instances(args.annotations))
    if not queries:
        parser.error("No queries meet the minimum counts for both directions")
    with args.detections.open() as source:
        idx = RelationIndex.build(
            (json.loads(row) for row in source), bytes_per_image=96
        )
    scores, timing = relation_scores(idx, ids, queries)
    if args.save_index:
        args.save_index.parent.mkdir(exist_ok=True, parents=True)
        idx.save(args.save_index)
    scores["tinyclip"] = global_scores(
        ids, queries, args.index_dir, args.model, args.device
    )
    result, rows = evaluate(ids, queries, scores)
    report = {
        **result,
        "protocol": protocol(queries),
        "per_query_full_score_vector_timings": timing,
        "timing_scope": "One warm-up per method, timing scoring only on CPU in a fixed query sequence. Sorting and encoding excluded.",
        "detection_sha256": digest(args.detections),
        "coco_annotations_sha256": digest(args.annotations),
        "tinyclip_index_sha256": digest(args.index_dir / "index.npz"),
        "tinyclip_weights_sha256": digest(args.model / "model.safetensors"),
    }
    args.output.mkdir(exist_ok=False, parents=True)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.output / "queries.jsonl").open("x") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(json.dumps(report["macro"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
