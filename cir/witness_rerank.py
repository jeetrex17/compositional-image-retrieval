"""Train a category-blind selector of supporting boxes without changing retrieval order."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import numpy as np
from .relation_index import _score
from .scene_eval import program, records
from .scene_index import SceneIndex, SceneQuery
from .voc_transfer import read_regions
from .witness_audit import coco_regions, iou


def sample_ids(rows, excluded, count):
    eligible = (
        (hashlib.sha256(f"witness-rerank-v1:{i:012d}".encode()).digest(), i)
        for i, source in rows
        if source is not None and source not in excluded
    )
    return [i for _, i in sorted(eligible)[:count]]


@lru_cache(maxsize=33)
def _combinations(n):
    return np.array(list(combinations(range(n), 3)), dtype=int).reshape(-1, 3)


def candidates(slots, axis):
    live = np.flatnonzero((slots[:, 0] > 0) & (slots[:, 1] > 0))
    triples = live[_combinations(len(live))]
    centers = slots[:, 2 + axis].astype(int) + slots[:, 4 + axis]
    ordered = np.take_along_axis(triples, centers[triples].argsort(axis=1), axis=1)
    labels = slots[ordered, 0]
    return ordered[
        (np.diff(centers[ordered], axis=1) > 0).all(axis=1)
        & (labels[:, 0] != labels[:, 1])
        & (labels[:, 1] != labels[:, 2])
    ]


def features(slots, triples, axis):
    """Use packed boxes and the original float32 edge scorer for exact tie behavior."""
    roles = slots[triples].astype(float) / 255
    conf, box = roles[:, :, 1], roles[:, :, 2:]
    size = box[:, :, 2:] - box[:, :, :2]
    center = (box[:, :, 2:] + box[:, :, :2]) / 2
    area = size.prod(axis=2)
    log_area = np.log(area)
    frame = np.minimum(box[:, :, :2], 1 - box[:, :, 2:]).min(axis=2)
    cols = [
        col[:, j]
        for j in range(3)
        for col in (conf, log_area, np.log(size[:, :, 0] / size[:, :, 1]), frame)
    ]
    gaps = np.diff(center[:, :, axis], axis=1)
    edge_scores = []
    for j in (0, 1):
        gap = gaps[:, j]
        pair = box[:, j : j + 2]
        overlap = np.maximum(
            0, pair[:, :, 2:].min(axis=1) - pair[:, :, :2].max(axis=1)
        ).prod(axis=1)
        cols.extend(
            (
                gap,
                np.minimum(gap, 0.10),
                np.clip(2 * gap / size[:, j : j + 2, axis].sum(axis=1), 0, 1),
                np.abs(center[:, j, 1 - axis] - center[:, j + 1, 1 - axis]),
                overlap / (area[:, j] + area[:, j + 1] - overlap),
            )
        )
        edge_scores.append(
            _score(
                slots[triples[:, j]],
                slots[triples[:, j + 1]],
                ("left", "above")[axis],
                "regions",
            )
        )
    cols.extend(
        (
            conf.min(axis=1),
            gaps.min(axis=1),
            log_area.min(axis=1),
            (gaps >= 0.05).all(axis=1),
            np.minimum(*edge_scores),
            np.full(len(triples), axis == 0),
        )
    )
    return np.column_stack(cols)


def outcomes(slots, labels, triples, axis, gold):
    matches = [
        [
            j
            for j, obj in enumerate(gold)
            if labels[int(slot[0]) - 1] == obj.label
            and iou(slot[2:] / 255, obj.box) >= 0.50
        ]
        if slot[0] and slot[1]
        else []
        for slot in slots
    ]
    coord = [obj.center[axis] for obj in gold]

    def valid(t):
        for a, b, c in product(*(matches[s] for s in t)):
            if a != c and coord[a] - coord[b] <= -0.05 and coord[c] - coord[b] >= 0.05:
                return True
        return False

    return np.fromiter((valid(t) for t in triples), dtype=bool, count=len(triples))


def fit(x, y, weights):
    w = np.asarray(weights) / sum(weights)
    mu = w @ x
    scale = np.sqrt(w @ ((x - mu) ** 2))
    scale[scale < 1e-12] = 1
    z = np.column_stack((np.ones(len(x)), (x - mu) / scale))
    beta = np.zeros(z.shape[1])
    penalty = np.full(len(beta), 0.01)
    penalty[0] = 0

    def loss(params):
        logits = z @ params
        return w @ (np.logaddexp(0, logits) - y * logits) + 0.5 * penalty @ (params**2)

    for step in range(41):
        logits = z @ beta
        p = np.exp(-np.logaddexp(0, -logits))
        grad = z.T @ (w * (p - y)) + penalty * beta
        norm = np.abs(grad).max()
        if norm < 1e-8:
            break
        if step == 40:
            raise ValueError("Fixed logistic solver failed to converge")
        hessian = z.T @ ((w * p * (1 - p))[:, None] * z) + np.diag(penalty)
        direction = np.linalg.solve(hessian, grad)
        alpha, old = 1.0, loss(beta)
        while loss(beta - alpha * direction) > old - 1e-4 * alpha * (grad @ direction):
            alpha /= 2
            if alpha < 1e-12:
                raise ValueError("Line search failed")
        beta = beta - alpha * direction
    return dict(
        mean=mu.tolist(),
        scale=scale.tolist(),
        coefficient=beta[1:].tolist(),
        intercept=float(beta[0]),
        gradient_norm=float(norm),
        iterations=step,
        objective=float(loss(beta)),
    )


def choose(logits, edge_scores, triples):
    return int(
        np.lexsort(
            (triples[:, 2], triples[:, 1], triples[:, 0], -edge_scores, -logits)
        )[0]
    )


def _sources(archive, split):
    with records(archive, split, "images") as rows:
        return [
            (
                r["id"],
                int(m[1])
                if (
                    m := re.search(
                        r"/(\d+)_[^/]+\.[a-z]+$", r.get("flickr_url", ""), re.I
                    )
                )
                else None,
            )
            for r in rows
        ]


def training(index, gold):
    xs, ys, ws = [], [], []
    for name, slots in zip(index.image_ids, index._regions, strict=True):
        i = int(Path(name).stem)
        parts = [(axis, candidates(slots, axis)) for axis in (0, 1)]
        n = sum(len(t) for _, t in parts)
        if n:
            for axis, t in parts:
                if len(t):
                    xs.append(features(slots, t, axis))
                    ys.append(outcomes(slots, index.labels, t, axis, gold[i]))
            ws.append(np.full(n, 1 / n))
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    return {
        **fit(x, y, w),
        "assignments": len(y),
        "true_assignments": int(y.sum()),
        "contributing_photos": len(ws),
        "weighted_prevalence": float(w @ y / w.sum()),
    }


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _read(path):
    return json.loads(path.read_text())


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def fit_sample(archive, voc, index_path, out, *, sample_count=5000):
    from xml.etree import ElementTree

    voc_sources = {
        int(ElementTree.parse(p).findtext("source/flickrid"))
        for p in (voc / "Annotations").glob("*.xml")
    }
    val = _sources(archive, "val")
    train = _sources(archive, "train")
    val_sources = {source for _, source in val if source is not None}
    excluded = val_sources | voc_sources
    ids = sample_ids(train, excluded, sample_count)
    full = SceneIndex.load(index_path)
    by_id = {int(Path(name).stem): row for row, name in enumerate(full.image_ids)}
    # Rows of the same frozen combined packed index used by the image ranker.
    rows = [by_id[i] for i in sorted(ids)]
    subset = SceneIndex._from_regions(
        tuple(full.image_ids[r] for r in rows), full.labels, full._regions[rows]
    )
    source_map = dict(train)
    selected_sources = {source_map[i] for i in ids}
    if len(ids) != sample_count or selected_sources & excluded:
        raise ValueError("Training cohort failed size or source-disjointness check")
    gold = coco_regions(archive, split="train", only=set(ids))
    model = training(subset, gold)
    counts = dict(
        train_images=len(train),
        missing_train_sources=sum(s is None for _, s in train),
        train_shared_voc=sum(s in voc_sources for _, s in train),
        train_shared_val=sum(s in val_sources for _, s in train),
        distinct_val_sources=len(val_sources),
        distinct_voc_sources=len(voc_sources),
        sampled_photos=len(ids),
        sampled_distinct_sources=len(selected_sources),
        sampled_sources_in_either_test=len(selected_sources & excluded),
    )
    _write(
        out / "witness-rerank-model.json",
        {
            **model,
            "sample": counts,
            "selected_image_ids": sorted(ids),
            "design_sha256": _sha(out / "witness-rerank-design.json"),
            "training_index_sha256": _sha(index_path),
            "annotations_sha256": _sha(archive),
        },
    )


def rerank_hit(model, key, index, row, old, gold):
    axis = {"horizontal": 0, "vertical": 1}[key[3]]
    slots = index._regions[row]
    t = candidates(slots, axis)
    codes = np.array([index.labels.index(name) + 1 for name in key[:3]])
    t = t[(slots[t, 0] == codes).all(axis=1)]
    if not len(t):
        raise ValueError("Frozen returned photo lacks a scoring assignment")
    x = features(slots, t, axis)
    logits = ((x - model["mean"]) / model["scale"]) @ model["coefficient"] + model[
        "intercept"
    ]
    best = choose(logits, x[:, -2], t)
    conf_products = slots[t, 1].astype(np.int64).prod(axis=1)
    control = choose(conf_products, np.zeros(len(t)), t)
    old_boxes = np.array([old["predicted_boxes"][k] for k in "abc"])
    same = (slots[t, 2:] / 255 == old_boxes).all(axis=(1, 2))
    same &= x[:, -2] == old["score"]
    orig_opts = np.flatnonzero(same)
    if not len(orig_opts):
        raise ValueError("Cannot reconstruct frozen assignment")
    orig = min(orig_opts, key=lambda j: tuple(t[j]))
    verified = outcomes(slots, index.labels, t, axis, gold)
    if bool(verified[orig]) != old["confirmed"] or (
        verified.any() and not old["positive"]
    ):
        raise ValueError("Fresh annotation lookup differs from frozen audit")
    return dict(
        id=old["id"],
        rank=old["rank"],
        image_score=old["score"],
        positive=old["positive"],
        original_confirmed=old["confirmed"],
        learned_confirmed=bool(verified[best]),
        retained_compatible=bool(verified.any()),
        control_confirmed=bool(verified[control]),
        control_slots=t[control].tolist(),
        control_confidence_product_ties=int(
            (conf_products == conf_products[control]).sum()
        ),
        candidates=len(t),
        original_slots=t[orig].tolist(),
        learned_slots=t[best].tolist(),
        original_boxes=old_boxes.tolist(),
        learned_boxes=(slots[t[best], 2:] / 255).tolist(),
        logit=float(logits[best]),
        selected_logit_ties=int((logits == logits[best]).sum()),
    )


def summarize_hits(hits):
    old = sum(h["original_confirmed"] for h in hits)
    new = sum(h["learned_confirmed"] for h in hits)
    return dict(
        slots=len(hits),
        control=sum(h["control_confirmed"] for h in hits),
        control_corrected=sum(
            h["control_confirmed"] and not h["original_confirmed"] for h in hits
        ),
        control_lost=sum(
            not h["control_confirmed"] and h["original_confirmed"] for h in hits
        ),
        control_tied_hits=sum(h["control_confidence_product_ties"] > 1 for h in hits),
        image_positives=sum(h["positive"] for h in hits),
        original=old,
        learned=new,
        delta=new - old,
        retained_compatible=sum(h["retained_compatible"] for h in hits),
        corrected=sum(
            not h["original_confirmed"] and h["learned_confirmed"] for h in hits
        ),
        lost=sum(h["original_confirmed"] and not h["learned_confirmed"] for h in hits),
        unchanged_confirmed=sum(
            h["original_confirmed"] and h["learned_confirmed"] for h in hits
        ),
        unchanged_unconfirmed=sum(
            not h["original_confirmed"] and not h["learned_confirmed"] for h in hits
        ),
        changed_slot_tuples=sum(
            h["original_slots"] != h["learned_slots"] for h in hits
        ),
        selected_logit_ties=sum(h["selected_logit_ties"] > 1 for h in hits),
    )


def bootstrap(queries):
    groups = defaultdict(list)
    for q in queries:
        groups[tuple(sorted(q["key"][:3]))].append(q["counts"]["delta"] / 10)
    vals = list(groups.values())
    sums = np.array([sum(x) for x in vals])
    sizes = np.array([len(x) for x in vals])
    picks = np.random.default_rng(2026).integers(0, len(vals), size=(2000, len(vals)))
    interval = np.quantile(
        sums[picks].sum(axis=1) / sizes[picks].sum(axis=1), [0.025, 0.975]
    )
    return dict(
        noun_multisets=len(vals),
        draws=2000,
        seed=2026,
        delta_interval=interval.tolist(),
    )


def evaluate(model, index, frozen, gold):
    ids = {int(Path(n).stem): k for k, n in enumerate(index.image_ids)}
    rows = []
    for q in frozen["queries"]:
        key = q["key"]
        retrieved = index.search(SceneQuery.from_dict(program(key)), limit=10)
        evaluated = []
        for rank, (hit, old) in enumerate(
            zip(retrieved, q["hits"], strict=True), start=1
        ):
            i = int(Path(hit.image_id).stem)
            if (
                i != old["id"]
                or hit.score != old["score"]
                or rank != old["rank"]
                or any(list(hit.boxes[k]) != old["predicted_boxes"][k] for k in "abc")
            ):
                raise ValueError("Retrieval changed from frozen top-ten evidence")
            evaluated.append(rerank_hit(model, key, index, ids[i], old, gold[i]))
        rows.append(dict(key=key, counts=summarize_hits(evaluated), hits=evaluated))
    counts = summarize_hits([h for q in rows for h in q["hits"]])
    return dict(
        counts=counts,
        original_witness_p10=counts["original"] / (len(rows) * 10),
        learned_witness_p10=counts["learned"] / (len(rows) * 10),
        control_witness_p10=counts["control"] / (len(rows) * 10),
        original_given_positive=counts["original"] / counts["image_positives"]
        if counts["image_positives"]
        else None,
        learned_given_positive=counts["learned"] / counts["image_positives"]
        if counts["image_positives"]
        else None,
        paired_bootstrap=bootstrap(rows),
        queries=rows,
    )


def run_evaluation(out, archive, voc, paths):
    model_path = out / "witness-rerank-model.json"
    model = _read(model_path)
    if model["design_sha256"] != _sha(out / "witness-rerank-design.json"):
        raise ValueError("Training policy digest mismatch")
    for name, path in paths.items():
        frozen = _read(out / f"witness-{name}.json")
        ids = {h["id"] for q in frozen["queries"] for h in q["hits"]}
        gold = (
            coco_regions(archive, only=ids)
            if name == "coco"
            else {
                i: read_regions(voc / "Annotations" / f"{i:06d}.xml", i)[1] for i in ids
            }
        )
        result = evaluate(model, SceneIndex.load(path), frozen, gold)
        ceiling = _read(out / f"witness-alternatives-{name}.json")["counts"]
        if (
            result["counts"]["retained_compatible"]
            != ceiling["selected_confirmed"] + ceiling["alternative_only"]
        ):
            raise ValueError(
                "Enumerated assignments differ from independent retained-witness ceiling"
            )
        _write(
            out / f"witness-rerank-{name}.json",
            {
                **result,
                "model_sha256": _sha(model_path),
                "control_design_sha256": _sha(
                    out / "witness-rerank-control-design.json"
                ),
                "index_sha256": _sha(path),
                "original_audit_sha256": _sha(out / f"witness-{name}.json"),
            },
        )


def photo_sensitivity(queries):
    """Reweight by shared photo, then normalize within each of the fixed queries."""
    occurrences = sorted(h["id"] for q in queries for h in q["hits"])
    ids, counts = np.unique(occurrences, return_counts=True)
    index = {i: j for j, i in enumerate(ids)}
    weights = np.random.default_rng(2026).exponential(size=(2000, len(ids)))
    by_query = []
    for q in queries:
        hits = q["hits"]
        w = weights[:, [index[h["id"]] for h in hits]]
        d = np.array(
            [int(h["learned_confirmed"]) - int(h["original_confirmed"]) for h in hits]
        )
        by_query.append((w * d).sum(axis=1) / w.sum(axis=1))
    ci = np.quantile(np.mean(by_query, axis=0), [0.025, 0.975])
    return dict(
        slots=len(occurrences),
        queries=len(queries),
        unique_photos=len(ids),
        recurring_photos=int((counts > 1).sum()),
        max_queries_per_photo=int(counts.max()),
        draws=2000,
        seed=2026,
        delta_interval=ci.tolist(),
    )


def photo_reports(out):
    result = {}
    for ds in ("coco", "voc"):
        report = out / f"witness-rerank-{ds}.json"
        result[ds] = {
            **photo_sensitivity(_read(report)["queries"]),
            "source_sha256": _sha(report),
        }
    _write(
        out / "witness-rerank-photo-sensitivity.json",
        {**result, "design_sha256": _sha(out / "witness-rerank-photo-design.json")},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "evaluate", "photo-sensitivity"))
    p.add_argument(
        "--annotations",
        type=Path,
        default=Path("data/local/coco/downloads/annotations_trainval2017.zip"),
    )
    p.add_argument(
        "--voc-root",
        type=Path,
        default=Path("data/local/transfer-study/VOCdevkit/VOC2007"),
    )
    p.add_argument(
        "--training-index",
        type=Path,
        default=Path("data/local/whole-scenes/expanded.npz"),
    )
    p.add_argument(
        "--coco-index",
        type=Path,
        default=Path("data/local/whole-scenes/scale/validation.npz"),
    )
    p.add_argument(
        "--voc-index",
        type=Path,
        default=Path("data/local/transfer-study/voc-fasterrcnn-screened.npz"),
    )
    p.add_argument("--out", type=Path, default=Path("reports/results/transfer"))
    a = p.parse_args()
    if a.action == "train":
        fit_sample(a.annotations, a.voc_root, a.training_index, a.out)
    elif a.action == "photo-sensitivity":
        photo_reports(a.out)
    else:
        run_evaluation(
            a.out, a.annotations, a.voc_root, {"coco": a.coco_index, "voc": a.voc_index}
        )


if __name__ == "__main__":
    main()
