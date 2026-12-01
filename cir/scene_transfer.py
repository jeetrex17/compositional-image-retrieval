"""Evaluate a frozen spatial-chain panel on a potentially smaller external gallery."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .scene_eval import id_digest, intervals, metrics, program
from .scene_index import SceneIndex, SceneQuery


def _pair_credit(positive, foil):
    return (positive[:, None] > foil) + 0.5 * (positive[:, None] == foil)


def image_interval(judged, *, draws=2000):
    """Bayesian-bootstrap sensitivity using the same photo weight across queries."""
    if not judged or draws < 1:
        raise ValueError("Expect at least one query and a positive draw count")
    unique = sorted({r["id"] for q in judged for r in q["photos"]})
    location = {v: k for k, v in enumerate(unique)}
    rng = np.random.default_rng(2026)
    weights = rng.exponential(size=(draws, len(unique)))
    summed = np.zeros(draws)
    for q in judged:
        p = [r for r in q["photos"] if r["judgment"] == "positive"]
        f = [r for r in q["photos"] if r["judgment"] == "foil"]
        wp = weights[:, [location[r["id"]] for r in p]]
        wf = weights[:, [location[r["id"]] for r in f]]
        delta = np.zeros((len(p), len(f)))
        for method, sign in (("bound", 1), ("independent", -1)):
            positive = np.array([r[method] for r in p])
            foil = np.array([r[method] for r in f])
            delta += sign * _pair_credit(positive, foil)
        totals = np.einsum("bi,ij,bj->b", wp, delta, wf, optimize=True)
        summed += totals / (wp.sum(axis=1) * wf.sum(axis=1))
    return {
        "draws": draws,
        "seed": 2026,
        "unit": "One Exp(1) multiplier per distinct judged photo, reused across all queries and both methods; fixed query panel.",
        "ci95": np.quantile(summed / len(judged), [0.025, 0.975]).tolist(),
    }


def _select_gallery(idx, protocol):
    ids = np.array([int(Path(x).stem) for x in idx.image_ids])
    requested = protocol["gallery_ids"]
    gallery = set(requested)
    if (
        len(ids) != len(set(ids))
        or len(gallery) != len(requested)
        or len(gallery) != protocol["validation_images"]
        or id_digest(gallery) != protocol["validation_id_sha256"]
        or not gallery.issubset(ids)
    ):
        raise ValueError("Frozen gallery and detected image IDs disagree")
    return np.flatnonzero(np.isin(ids, requested)), ids


def _ranking_with_missing_judgments(ids, scores, positive, foil):
    """Report only quantities defined for the observed judgment strata."""
    candidates = np.flatnonzero(scores > 0)
    top = candidates[np.lexsort((ids[candidates], -scores[candidates]))[:10]]
    hits = np.isin(ids[top], positive)
    discounts = 1 / np.log2(np.arange(10) + 2)
    return {
        "foil_auc": None,
        "ndcg@10": float(
            discounts[: len(top)][hits].sum() / discounts[: len(positive)].sum()
        )
        if positive
        else None,
        "recall@10": float(hits.sum() / len(positive)) if positive else None,
        "positive_supported": int(np.count_nonzero(scores[np.isin(ids, positive)])),
        "foil_supported": int(np.count_nonzero(scores[np.isin(ids, foil)])),
        "top": ids[top].tolist(),
    }


def _score_query(idx, gallery_ids, positions, q, *, allow_missing=False):
    positive, foil = q["positive"], q["foil"]
    relevant = set(positive) | set(foil)
    if (
        (not allow_missing and (not positive or not foil))
        or len(relevant) != len(positive) + len(foil)
        or not relevant.issubset(gallery_ids)
    ):
        raise ValueError(
            "Expect nonempty, disjoint and distinct judged photos in the gallery"
        )
    query = SceneQuery.from_dict(program(q["key"]))
    method_scores = {
        m: idx.scores(query, method=m)[positions] for m in ("bound", "independent")
    }
    if np.any(method_scores["bound"] > method_scores["independent"] + 1e-6):
        raise ValueError("Shared scoring exceeded the relaxed score")
    measure = metrics if positive and foil else _ranking_with_missing_judgments
    metrics_ = {
        m: measure(gallery_ids, scores, positive, foil)
        for m, scores in method_scores.items()
    }
    lookup = {int(i): j for j, i in enumerate(gallery_ids)}
    photos = [
        {
            "id": i,
            "judgment": label,
            **{m: float(values[lookup[i]]) for m, values in method_scores.items()},
        }
        for label, ids in (("positive", positive), ("foil", foil))
        for i in sorted(ids)
    ]
    return {"key": q["key"], **metrics_}, {"key": q["key"], "photos": photos}


def _support(judged):
    incidence = defaultdict(set)
    by_kind = defaultdict(Counter)
    for q in judged:
        family = tuple(sorted(q["key"][:3]))
        for r in q["photos"]:
            incidence[r["id"]].add(family)
            counter = by_kind[r["judgment"]]
            counter["judgments"] += 1
            counter["bound_supported"] += int(r["bound"] > 0)
            counter["independent_supported"] += int(r["independent"] > 0)
            counter["lost_with_binding"] += int(r["bound"] == 0 < r["independent"])
    return {
        "support": by_kind,
        "exposure": {
            "unique_judged_photos": len(incidence),
            "photos_in_multiple_noun_groups": sum(
                len(v) > 1 for v in incidence.values()
            ),
            "maximum_noun_groups_per_photo": max(map(len, incidence.values())),
        },
    }


def compare(idx, protocol, *, draws=2000):
    positions, ids = _select_gallery(idx, protocol)
    queries = protocol["queries"]
    if not queries or len({tuple(q["key"]) for q in queries}) != len(queries):
        raise ValueError("Expect distinct nonempty frozen queries")
    results = [_score_query(idx, ids[positions], positions, q) for q in queries]
    rows, judged = map(list, zip(*results, strict=True))
    return {
        "gallery_size": len(positions),
        "detection_gallery_size": len(ids),
        "gallery_id_sha256": id_digest(ids[positions]),
        "queries": rows,
        **intervals(rows),
        **_support(judged),
        "image_weighted_auc_difference": image_interval(judged, draws=draws),
    }, judged


def literal_transport(idx, protocol, *, draws=2000):
    """Retain every original program and expose the estimable denominators."""
    positions, ids = _select_gallery(idx, protocol)
    rows, evidence = [], []
    for q in protocol["queries"]:
        row, photos = _score_query(
            idx, ids[positions], positions, q, allow_missing=True
        )
        rows.append(
            {**row, "positive_count": len(q["positive"]), "foil_count": len(q["foil"])}
        )
        evidence.append(photos)
    groups = {}
    for name, minimum_p, minimum_f in (
        ("auc_estimable", 1, 1),
        ("original_support_threshold", 5, 3),
    ):
        selected = [
            i
            for i, row in enumerate(rows)
            if row["positive_count"] >= minimum_p and row["foil_count"] >= minimum_f
        ]
        groups[name] = {"query_count": len(selected)}
        if selected:
            groups[name].update(intervals([rows[i] for i in selected]))
            groups[name]["image_weighted_auc_difference"] = image_interval(
                [evidence[i] for i in selected], draws=draws
            )
    positive_rows = [r for r in rows if r["positive_count"]]
    return {
        "queries": rows,
        "gallery_size": len(positions),
        "gallery_id_sha256": id_digest(ids[positions]),
        "detection_gallery_size": len(ids),
        **groups,
        "positive_supported_queries": len(positive_rows),
        "macro_over_queries_with_positive_judgments": {
            method: {
                metric: float(np.mean([r[method][metric] for r in positive_rows]))
                if positive_rows
                else None
                for metric in ("ndcg@10", "recall@10")
            }
            for method in ("bound", "independent")
        },
    }


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("index", "protocol", "report"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument(
        "--judged", type=Path, help="Per-photo evidence for the primary panel"
    )
    parser.add_argument(
        "--literal",
        action="store_true",
        help="Transport the original query list, including unsupported queries",
    )
    args = parser.parse_args(argv)
    if bool(args.judged) == args.literal:
        parser.error(
            "Use --judged for the primary panel or --literal for transported queries"
        )
    if args.report.exists() or (
        args.judged and (args.judged.exists() or args.report == args.judged)
    ):
        parser.error("Choose fresh, distinct output files")
    idx = SceneIndex.load(args.index)
    protocol = json.loads(args.protocol.read_text())
    if args.literal:
        outputs = [(args.report, literal_transport(idx, protocol))]
    else:
        report, judged = compare(idx, protocol)
        outputs = [(args.report, report), (args.judged, {"queries": judged})]
    provenance = {
        "protocol_sha256": sha(args.protocol),
        "index_sha256": sha(args.index),
    }
    for path, obj in outputs:
        with path.open("x") as out:
            json.dump({**provenance, **obj}, out, indent=2, allow_nan=False)
            out.write("\n")


if __name__ == "__main__":
    main()
