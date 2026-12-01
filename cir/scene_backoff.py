"""Audit a fixed geometry-first ranking with a dense model used only on score ties."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .scene_composite_eval import block_interval
from .scene_eval import caption, id_digest, metrics, program
from .scene_index import SceneIndex, SceneQuery


def lex_scores(primary, secondary):
    """Encode exact two-key order into ordinal levels, preserving joint ties."""
    first, second = (np.asarray(x, dtype=float) for x in (primary, secondary))
    if (
        first.ndim != 1
        or first.shape != second.shape
        or first.size == 0
        or not np.isfinite(first).all()
        or not np.isfinite(second).all()
    ):
        raise ValueError("Expected nonempty, finite score vectors of identical length")
    pairs = np.stack([first, second], axis=1)
    return np.unique(pairs, axis=0, return_inverse=True)[1].reshape(-1)


def _contrast(values, groups):
    return {
        "difference": float(values.mean()),
        "ci95": block_interval(values, groups, 2026, 2000),
    }


def _pair_decision(row, first_key, fallback_key):
    scores = row[first_key]
    if len(scores) != 2:
        raise ValueError("Each pair must have two scores")
    dense = row[fallback_key]
    ranks = lex_scores(scores, dense)
    return int(np.sign(ranks[0] - ranks[1])), scores[0] == scores[1]


def pair_report(rows, *, dense_key="siglip2"):
    if not rows or len({r["pair_id"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct pair IDs")
    blocks = [r["source_block"] for r in rows]
    twins = [r["twin_id"] for r in rows]
    if set(Counter(twins).values()) != {2}:
        raise ValueError("Each twin must have two trials")
    methods, wins = {}, {}
    for name, key in [
        ("dense", dense_key),
        ("independent_then_dense", "detector_independent"),
        ("shared_then_dense", "detector_bound"),
    ]:
        decisions, fallback = zip(
            *[_pair_decision(r, key, dense_key) for r in rows], strict=True
        )
        decisions = np.array(decisions)
        win = decisions > 0
        wins[name] = win.astype(float)
        methods[name] = {
            "wins": int(win.sum()),
            "losses": int((decisions < 0).sum()),
            "ties": int((decisions == 0).sum()),
            "strict_accuracy": float(win.mean()),
            "ci95": block_interval(win, blocks, 2026, 2000),
            "twins_both_correct": sum(
                n == 2
                for n in Counter(
                    t for t, w in zip(twins, win, strict=True) if w
                ).values()
            ),
            "secondary_pairs": len(rows) if name == "dense" else sum(fallback),
        }
    return {
        "pairs": len(rows),
        "twins": len(set(twins)),
        "source_blocks": len(set(blocks)),
        "methods": methods,
        "shared_then_dense_minus_dense": _contrast(
            wins["shared_then_dense"] - wins["dense"], blocks
        ),
        "shared_minus_independent_same_fallback": _contrast(
            wins["shared_then_dense"] - wins["independent_then_dense"], blocks
        ),
    }


def gallery_report(idx, protocol, matrix):
    all_ids = [int(Path(x).stem) for x in idx.image_ids]
    lookup = {image_id: pos for pos, image_id in enumerate(all_ids)}
    ids = np.asarray(protocol.get("gallery_ids", all_ids))
    if len(lookup) != len(all_ids) or not set(ids).issubset(lookup):
        raise ValueError("Detector index does not cover the requested gallery")
    selected = [lookup[i] for i in ids]
    queries = protocol["queries"]
    names = [caption(q["key"]) for q in queries]
    with np.load(matrix, allow_pickle=False) as file:
        original = file["image_ids"]
        scores = file["scores"]
        if (
            sorted(original.tolist()) != sorted(ids.tolist())
            or len(ids) != len(set(ids))
            or len(ids) != protocol["validation_images"]
            or id_digest(ids) != protocol["validation_id_sha256"]
            or file["captions"].tolist() != names
            or scores.shape != (len(queries), len(ids))
        ):
            raise ValueError(
                "Gallery IDs, query text or matrix dimensions differ from the protocol"
            )
    positions = {int(i): j for j, i in enumerate(original)}
    order = [positions[int(i)] for i in ids]
    rows = []
    inestimable = []
    for q, d in zip(queries, scores[:, order], strict=True):
        if not q["positive"] or not q["foil"]:
            inestimable.append(q["key"])
            continue
        sq = SceneQuery.from_dict(program(q["key"]))
        row = {"key": q["key"]}
        for method, key in [
            ("shared_then_dense", "bound"),
            ("independent_then_dense", "independent"),
            ("dense", None),
        ]:
            rank = (
                d
                if key is None
                else lex_scores(idx.scores(sq, method=key)[selected], d)
            )
            row[method] = {
                k: v
                for k, v in metrics(
                    ids, rank, q["positive"], q["foil"], abstain=False
                ).items()
                if k in ("foil_auc", "ndcg@10", "recall@10", "top")
            }
        rows.append(row)
    if not rows:
        raise ValueError("No query has both a positive and a foil")
    names = ("shared_then_dense", "independent_then_dense", "dense")
    metrics_ = ("foil_auc", "ndcg@10", "recall@10")
    macro = {
        m: {k: float(np.mean([r[m][k] for r in rows])) for k in metrics_} for m in names
    }
    groups = [json.dumps(sorted(r["key"][:3])) for r in rows]
    paired = {
        m: {
            k: _contrast(np.array([r[names[0]][k] - r[m][k] for r in rows]), groups)
            for k in metrics_
        }
        for m in names[1:]
    }
    return {
        "photos": len(ids),
        "auc_inestimable": inestimable,
        "queries": rows,
        "macro": macro,
        "shared_then_dense_minus": paired,
    }


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    pair = actions.add_parser("pairs")
    pair.add_argument("--rows", type=Path, required=True)
    pair.add_argument("--qwen", type=Path)
    gallery = actions.add_parser("gallery")
    for arg in ("index", "protocol", "matrix"):
        gallery.add_argument("--" + arg, type=Path, required=True)
    for sub in (pair, gallery):
        sub.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.action == "pairs":
        rows = read_rows(a.rows)
        if a.qwen:
            other = read_rows(a.qwen)
            by_id = {r["pair_id"]: r for r in other}
            if len(other) != len(by_id) or set(by_id) != {r["pair_id"] for r in rows}:
                raise ValueError("Reranker pair IDs differ")
            for r in rows:
                q = by_id[r["pair_id"]]
                if (r["positive"], r["negative"]) != (q["positive"], q["negative"]):
                    raise ValueError("Reranker image IDs differ")
            rows = [
                dict(r, qwen_margin=by_id[r["pair_id"]]["qwen_margin"]) for r in rows
            ]
        report = pair_report(rows, dense_key="qwen_margin" if a.qwen else "siglip2")
    else:
        report = gallery_report(
            SceneIndex.load(a.index), json.loads(a.protocol.read_text()), a.matrix
        )
    paths = [p for k, p in vars(a).items() if isinstance(p, Path) and k != "output"]
    report["inputs"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
    }
    with a.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
