"""Full-gallery SigLIP2 retrieval and annotation-conditioned reranking on VOC."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .scene_eval import caption, id_digest, metrics


SEED = "voc2007-candidate-panel-v1"
MEASURES = ("foil_auc", "ndcg@10", "recall@10")


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def order_hash(*items):
    return hashlib.sha256(
        json.dumps([SEED, *items], separators=(",", ":")).encode()
    ).digest()


def select_candidates(rows, counts):
    """Balance axes and noun families, then choose scored photos by hash alone."""
    grouped = {
        axis: [r for r in rows if r["key"][-1] == axis]
        for axis in ("horizontal", "vertical")
    }
    selected, families = [], Counter()
    while len(selected) < 8 and any(grouped.values()):
        for candidates in grouped.values():
            if not candidates or len(selected) == 8:
                continue

            def priority(row):
                key = row["key"]
                return families[tuple(sorted(key[:3]))], order_hash(key)

            row = min(candidates, key=priority)
            candidates.remove(row)
            key = row["key"]
            families[tuple(sorted(key[:3]))] += 1
            relevant = set(row["positive"])
            foils = set(row["foil"])
            if (
                not relevant
                or not foils
                or relevant & foils
                or not (relevant | foils) <= counts.keys()
            ):
                raise ValueError("Invalid gallery judgments for candidate selection")
            nouns = Counter(key[:3])
            others = {
                i
                for i, labels in counts.items()
                if i not in relevant and i not in foils and labels >= nouns
            }

            def subset(values):
                return sorted(sorted(values, key=lambda i: order_hash(key, i))[:4])

            selected.append(
                {
                    "key": key,
                    "caption": caption(key),
                    "positive": subset(relevant),
                    "foil": subset(foils),
                    "other": subset(others),
                }
            )
    if not selected:
        raise ValueError("No eligible candidate queries")
    return selected


def gallery_paths(directory, protocol):
    files = sorted(directory.glob("*.jpg"), key=lambda p: int(p.stem))
    allowed = protocol.get("gallery_ids")
    if allowed is not None:
        wanted = set(allowed)
        files = [p for p in files if int(p.stem) in wanted]
    ids = [int(p.stem) for p in files]
    if (
        len(ids) != protocol["validation_images"]
        or id_digest(ids) != protocol["validation_id_sha256"]
    ):
        raise ValueError("Image directory does not match the frozen VOC gallery")
    return files


def summarize(rows, measures):
    return {m: float(np.mean([r[m] for r in rows])) for m in measures}


def score_gallery(protocol_path, protocol, ids, by_key, matrix, metadata):
    keys = [tuple(q["key"]) for q in protocol["queries"]]
    captions = [caption(key) for key in keys]
    scores = np.stack([by_key[key] for key in keys])
    rows = []
    for q, text, values in zip(protocol["queries"], captions, scores, strict=True):
        row = {"key": q["key"], "caption": text}
        if q["positive"] and q["foil"]:
            result = metrics(ids, values, q["positive"], q["foil"], abstain=False)
            row.update({k: result[k] for k in (*MEASURES, "top")})
        else:
            row.update(dict.fromkeys((*MEASURES, "top")))
        rows.append(row)
    with matrix.open("xb") as out:
        np.savez_compressed(
            out,
            image_ids=ids,
            captions=np.array(captions),
            keys=np.array(keys),
            scores=scores,
        )
    estimable = [r for r in rows if r["foil_auc"] is not None]
    return {
        **metadata,
        "gallery_size": len(ids),
        "gallery_id_sha256": id_digest(ids),
        "protocol_sha256": file_hash(protocol_path),
        "matrix_sha256": file_hash(matrix),
        "queries": rows,
        "estimable_queries": len(estimable),
        "macro": summarize(estimable, MEASURES)
        if estimable
        else dict.fromkeys(MEASURES),
    }


def evaluate_dense(
    protocol_path,
    directory,
    model_path,
    device,
    batch_size,
    matrix_path,
    *,
    transport=None,
):
    from .relation_external import CHECKPOINTS, encode_siglip, load_checkpoint

    destinations = [matrix_path] if transport is None else [matrix_path, *transport[1:]]
    if any(path.exists() for path in destinations):
        raise FileExistsError("Choose fresh score destinations")
    protocol = json.loads(protocol_path.read_text())
    paths = gallery_paths(directory, protocol)
    ids = np.array([int(p.stem) for p in paths], dtype=np.int64)
    panels = [(protocol_path, protocol, matrix_path)]
    if transport is not None:
        source = json.loads(transport[0].read_text())
        if source["validation_id_sha256"] != protocol["validation_id_sha256"]:
            raise ValueError("Transfer protocols must share an identical gallery")
        panels.append((transport[0], source, transport[1]))
    keys = list(
        dict.fromkeys(tuple(q["key"]) for _, p, _ in panels for q in p["queries"])
    )
    model = load_checkpoint("siglip2", model_path)
    start = perf_counter()
    scores = encode_siglip(paths, [caption(k) for k in keys], model, device, batch_size)
    if scores.shape != (len(keys), len(paths)) or not np.isfinite(scores).all():
        raise ValueError("Incomplete or invalid dense score matrix")
    by_key = dict(zip(keys, scores, strict=True))
    metadata = {
        "dataset": "PASCAL VOC2007 test",
        "method": "Whole-image SigLIP2 cosine, same fixed chain prompts as COCO",
        "model": CHECKPOINTS["siglip2"],
        "device": device,
        "batch_size": batch_size,
        "elapsed_seconds": perf_counter() - start,
    }
    results = [
        score_gallery(path, panel, ids, by_key, dest, metadata)
        for path, panel, dest in panels
    ]
    if transport is not None:
        with transport[2].open("x") as out:
            json.dump(results[1], out, indent=2)
            out.write("\n")
    return results[0]


def panel_metrics(queries, get_scores):
    """Score only the fixed candidates. A zero remains in the ranking for every method."""
    rows = []
    for query in queries:
        ids = np.array(
            sorted(query["positive"] + query["foil"] + query["other"]), dtype=np.int64
        )
        if len(ids) != len(set(ids)):
            raise ValueError("Candidate strata overlap")
        values = np.asarray(get_scores(query, ids))
        result = metrics(
            ids, values, query["positive"], query["foil"], limit=5, abstain=False
        )
        rows.append(
            {
                "key": query["key"],
                "foil_auc": result["foil_auc"],
                "ndcg@5": result["ndcg@10"],
                "top": result["top"],
                "scores": [
                    {"image_id": int(i), "value": float(v)}
                    for i, v in zip(ids, values, strict=True)
                ],
            }
        )
    return {
        "queries": rows,
        "macro": summarize(rows, ("foil_auc", "ndcg@5")),
        "candidate_pairs": sum(len(r["scores"]) for r in rows),
    }


def paired_panel_comparison(shared, reranked):
    """A small-panel descriptive randomization reference conditional on selected queries."""
    grouped = defaultdict(float)
    differences = []
    for a, b in zip(shared["queries"], reranked["queries"], strict=True):
        if a["key"] != b["key"] or [s["image_id"] for s in a["scores"]] != [
            s["image_id"] for s in b["scores"]
        ]:
            raise ValueError(
                "Matched comparison requires identical queries and candidates"
            )
        delta = a["foil_auc"] - b["foil_auc"]
        grouped[tuple(sorted(a["key"][:3]))] += delta
        differences.append({"key": a["key"], "auc_difference": delta})
    n = len(differences)
    group_sums = np.asarray(list(grouped.values()))
    observed = group_sums.sum()
    if not 0 < len(group_sums) <= 8:
        raise ValueError(
            "Expected the prespecified at-most-eight-query candidate panel"
        )
    signs = np.array(list(product((-1, 1), repeat=len(group_sums))))
    pvalue = np.mean(np.abs(signs @ group_sums) >= abs(observed) - 1e-12)
    return {
        "queries": n,
        "families": len(group_sums),
        "auc_difference": float(observed / n),
        "two_sided_signflip": float(pvalue),
        "per_query": differences,
    }


def combine_panel(candidates, detection, encoded, journal):
    queries = json.loads(candidates.read_text())["queries"]
    expected = {
        (q["caption"], i)
        for q in queries
        for name in ("positive", "foil", "other")
        for i in q[name]
    }
    pairs = {}
    for line in journal.read_text().splitlines():
        row = json.loads(line)
        k = (row["caption"], int(Path(row["image"]).stem))
        if k in pairs:
            raise ValueError("Duplicated VLM candidate score")
        pairs[k] = float(row["margin"])
    if set(pairs) != expected:
        raise ValueError("VLM run does not match fixed candidates")
    qwen = panel_metrics(
        queries, lambda q, ids: [pairs[q["caption"], int(v)] for v in ids]
    )
    detector = json.loads(detection.read_text())
    dense = json.loads(encoded.read_text())
    signature = file_hash(candidates)
    if any(r["candidates_sha256"] != signature for r in (detector, dense)):
        raise ValueError("Candidate input digest mismatch")
    methods = {
        "bound": detector["bound"],
        "independent": detector["independent"],
        "siglip2": dense,
        "qwen": qwen,
    }
    return {
        "candidates_sha256": signature,
        "journal_sha256": file_hash(journal),
        "macro": {k: r["macro"] for k, r in methods.items()},
        "qwen_queries": qwen["queries"],
        "primary": paired_panel_comparison(methods["bound"], qwen),
        "protocol": "Annotation-conditioned, shared image set for all methods. All zero-score items retained.",
    }


def freeze(args):
    from .voc_transfer import read_photo

    protocol = json.loads(args.protocol.read_text())
    ids = protocol["gallery_ids"]
    if (
        len(ids) != protocol["validation_images"]
        or id_digest(ids) != protocol["validation_id_sha256"]
    ):
        raise ValueError("Invalid frozen gallery manifest")
    counts = {
        i: Counter(x[0] for x in read_photo(args.annotations / f"{i:06d}.xml")[1])
        for i in ids
    }
    rows = select_candidates(protocol["queries"], counts)
    return {
        "policy_sha256": file_hash(args.policy),
        "protocol_sha256": file_hash(args.protocol),
        "gallery_size": len(ids),
        "queries": rows,
        "candidate_pairs": sum(
            len(r[s]) for r in rows for s in ("positive", "foil", "other")
        ),
    }


def read_dense_matrix(path):
    with np.load(path, allow_pickle=False) as f:
        cols = {int(v): i for i, v in enumerate(f["image_ids"])}
        scores = dict(zip(map(tuple, f["keys"]), f["scores"], strict=True))
    return lambda q, ids: scores[tuple(q["key"])][[cols[int(i)] for i in ids]]


def detector_panel(path, queries):
    from .scene_eval import program
    from .scene_index import SceneIndex, SceneQuery

    index = SceneIndex.load(path)
    positions = {int(Path(v).stem): i for i, v in enumerate(index.image_ids)}

    def for_method(method):
        def get_scores(q, ids):
            vector = index.scores(
                SceneQuery.from_dict(program(q["key"])), method=method
            )
            return vector[[positions[int(i)] for i in ids]]

        return panel_metrics(queries, get_scores)

    return {method: for_method(method) for method in ("bound", "independent")}


def make_parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    build = sub.add_parser("freeze")
    dense = sub.add_parser("dense")
    score = sub.add_parser("panel")
    compare = sub.add_parser("compare")
    for option in ("candidates", "detector", "dense", "journal"):
        compare.add_argument("--" + option, type=Path, required=True)
    for parser in (build, dense):
        parser.add_argument("--protocol", type=Path, required=True)
    dense.add_argument("--images", type=Path, required=True)
    build.add_argument("--images", type=Path, help=argparse.SUPPRESS)
    build.add_argument("--annotations", type=Path, required=True)
    build.add_argument(
        "--policy",
        type=Path,
        default=Path("reports/results/transfer/voc-candidates-policy.json"),
    )
    dense.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    dense.add_argument("--batch-size", type=int, default=8)
    dense.add_argument(
        "--model", type=Path, default=Path("data/local/relations/models/siglip2")
    )
    dense.add_argument("--matrix", type=Path, required=True)
    dense.add_argument(
        "--transport", nargs=3, type=Path, metavar=("PROTOCOL", "MATRIX", "OUTPUT")
    )
    source = score.add_mutually_exclusive_group(required=True)
    source.add_argument("--matrix", type=Path)
    source.add_argument("--index", type=Path)
    score.add_argument("--candidates", type=Path, required=True)
    for parser in (build, dense, score, compare):
        parser.add_argument("--output", type=Path, required=True)
    return p


def main(argv=None):
    p = make_parser()
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("Choose a fresh output file")
    if args.action == "dense":
        if args.batch_size < 1:
            p.error("Choose a positive batch size")
        result = evaluate_dense(
            args.protocol,
            args.images,
            args.model,
            args.device,
            args.batch_size,
            args.matrix,
            transport=args.transport,
        )
    elif args.action == "panel":
        panel = json.loads(args.candidates.read_text())
        if args.matrix is not None:
            result = {
                **panel_metrics(panel["queries"], read_dense_matrix(args.matrix)),
                "matrix_sha256": file_hash(args.matrix),
            }
        else:
            result = {
                **detector_panel(args.index, panel["queries"]),
                "index_sha256": file_hash(args.index),
            }
        result["candidates_sha256"] = file_hash(args.candidates)
    elif args.action == "compare":
        result = combine_panel(args.candidates, args.detector, args.dense, args.journal)
    else:
        result = freeze(args)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(
        json.dumps(
            result.get("macro", {"candidate_pairs": result.get("candidate_pairs")})
        )
    )


if __name__ == "__main__":
    main()
