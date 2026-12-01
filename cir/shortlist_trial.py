"""Evaluate a fixed BLIP reranking stage over exact TinyCLIP top-ten candidates."""

import argparse
import json
import platform
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from .cli import image_batch
from .coco import load_coco
from .gallery_trial import CUTOFFS, file_hash
from .models import BLIPReranker, CLIPEncoder
from .search import SearchIndex


def sample_queries(collection, count, seed):
    by_image = defaultdict(list)
    for row, caption in enumerate(collection.captions):
        by_image[caption.image_id].append((row, caption))
    if set(by_image) != set(collection.images):
        raise ValueError("Every gallery image must have at least one caption.")
    rng = np.random.default_rng(seed)
    targets = np.sort(rng.choice(sorted(by_image), size=count, replace=False))
    return [by_image[i][rng.integers(len(by_image[i]))] for i in targets]


def metrics(rows, seed, replicates):
    # A missing rank means the paired target was outside the fixed shortlist.
    ranks = np.array(
        [[r["baseline_rank"] or 11, r["reranked_rank"] or 11] for r in rows]
    )
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(rows), size=(replicates, len(rows)))
    report = {}
    for k in CUTOFFS:
        baseline, reranked = (ranks <= k).T
        change = reranked.astype(int) - baseline
        draws = change[samples].mean(axis=1)
        report[f"recall@{k}"] = {
            "baseline": float(baseline.mean()),
            "reranked": float(reranked.mean()),
            "delta": float(change.mean()),
            "delta_ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "gained": int((change == 1).sum()),
            "lost": int((change == -1).sum()),
        }
    return report


def evaluate_queries(queries, index, collection, encoder, reranker):
    rows = []
    for offset in range(0, len(queries), 32):
        batch = queries[offset : offset + 32]
        vectors = encoder.encode_texts([caption.text for _, caption in batch])
        candidates, cosine = index.search(vectors, top_k=10)
        for (row, caption), ids, similarities in zip(
            batch, candidates, cosine, strict=True
        ):
            images = image_batch(collection.images[int(i)] for i in ids)
            scores = np.asarray(reranker.score_pairs(images, [caption.text] * len(ids)))
            if scores.shape != ids.shape or not np.isfinite(scores).all():
                raise ValueError("Expected a finite BLIP score for each candidate.")
            ranked = ids[np.argsort(-scores, kind="stable")].tolist()
            shortlist = ids.tolist()
            target = caption.image_id
            rows.append(
                {
                    "caption_row": row,
                    "image_id": target,
                    "candidate_ids": shortlist,
                    "cosine_scores": similarities.tolist(),
                    "blip_scores_in_candidate_order": scores.tolist(),
                    "reranked_ids": ranked,
                    "baseline_rank": shortlist.index(target) + 1
                    if target in shortlist
                    else None,
                    "reranked_rank": ranked.index(target) + 1
                    if target in shortlist
                    else None,
                }
            )
        print(f"Scored {len(rows)}/{len(queries)} shortlists", flush=True)
    return rows


def checkpoint_hashes(directory):
    return {
        p.name: file_hash(p)
        for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix in {".bin", ".safetensors", ".json", ".txt"}
    }


def run(args):
    started = perf_counter()
    if not args.model.is_dir() or not args.reranker.is_dir():
        raise ValueError(
            "Supply existing local TinyCLIP and BLIP checkpoint directories."
        )
    index = SearchIndex.load(args.index_dir)
    collection = load_coco(args.data_dir)
    if set(index.image_ids) != set(collection.images) or len(index.image_ids) < 10:
        raise ValueError(
            "Index and annotation IDs must match and contain at least ten images."
        )
    if not index.model_id or Path(index.model_id).resolve() != args.model.resolve():
        raise ValueError(
            "The model path differs from the encoder recorded in the index."
        )
    if not 1 <= args.queries <= len(collection.images) or args.seed < 0:
        raise ValueError(
            "Query count must fit the gallery and seed must be nonnegative."
        )
    queries = sample_queries(collection, args.queries, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "gallery_images": len(index.image_ids),
        "queries": len(queries),
        "seed": args.seed,
        "bootstrap_replicates": 2000,
        "shortlist_size": 10,
        "captions_per_image": 1,
        "fixed_caption_rows": [row for row, _ in queries],
        "checkpoint_files_sha256": {
            "encoder": checkpoint_hashes(args.model),
            "reranker": checkpoint_hashes(args.reranker),
        },
        "index_sha256": file_hash(args.index_dir / "index.npz"),
        "annotations_sha256": file_hash(
            args.data_dir / "annotations/captions_val2017.json"
        ),
        "python": platform.python_version(),
        "packages": {
            p: version(p) for p in ("torch", "transformers", "numpy", "faiss-cpu")
        },
        "tie_rule": "Preserve first-stage order on equal BLIP scores.",
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    encoder = CLIPEncoder(str(args.model), args.device)
    reranker = BLIPReranker(str(args.reranker), args.device)
    timing = perf_counter()
    rows = evaluate_queries(queries, index, collection, encoder, reranker)
    score_seconds = perf_counter() - timing
    report = {
        "gallery_images": len(index.image_ids),
        "queries": len(rows),
        "device": reranker.device,
        "scoring_seconds": score_seconds,
        "metrics": metrics(rows, args.seed, 2000),
        "shortlist_hits": sum(r["baseline_rank"] is not None for r in rows),
        "elapsed_seconds": perf_counter() - started,
    }
    with (args.output / "queries.jsonl").open("x") as dest:
        for row in rows:
            dest.write(json.dumps(row) + "\n")
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("data/local/tinyclip"))
    parser.add_argument("--reranker", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, default=Path("data/local/index"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/local/coco"))
    parser.add_argument("--queries", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda", "mps"], default="auto"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Run directory already exists: {args.output}")
    try:
        report = run(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Experiment failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
