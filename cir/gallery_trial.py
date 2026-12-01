"""Compare a seeded COCO gallery subset with its full gallery on identical queries."""

import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .coco import load_coco
from .models import CLIPEncoder
from .search import SearchIndex

CUTOFFS = (1, 5, 10)


class QueryRank(NamedTuple):
    caption_row: int
    image_id: int
    subset_rank: int
    full_rank: int


def rank_queries(index, encoder, captions, subset_ids, batch_size):
    """Use the exact full ranking to compute both ranks with the same tie order."""
    selected = set(subset_ids)
    queries = [(i, c) for i, c in enumerate(captions) if c.image_id in selected]
    if selected != {c.image_id for _, c in queries}:
        raise ValueError("Every selected gallery image must have at least one caption.")
    rows = []
    for offset in range(0, len(queries), batch_size):
        batch = queries[offset : offset + batch_size]
        vectors = encoder.encode_texts([c.text for _, c in batch])
        rankings, _ = index.search(vectors, len(index.image_ids))
        targets = np.array([c.image_id for _, c in batch])
        positions = (rankings == targets[:, None]).argmax(axis=1)
        subset_mask = np.isin(rankings, subset_ids)
        for (i, c), pos, mask in zip(batch, positions, subset_mask, strict=True):
            rows.append(
                QueryRank(i, c.image_id, 1 + int(mask[:pos].sum()), 1 + int(pos))
            )
    return rows


def summarize(rows, seed, replicates):
    """Bootstrap whole images, retaining every caption and both conditions together."""
    _, groups = np.unique([r.image_id for r in rows], return_inverse=True)
    counts = np.bincount(groups)
    thresholds = np.array(CUTOFFS)
    subset_hits = np.array([r.subset_rank for r in rows])[:, None] <= thresholds
    full_hits = np.array([r.full_rank for r in rows])[:, None] <= thresholds
    deltas = full_hits.astype(int) - subset_hits
    sums = np.zeros((len(counts), len(CUTOFFS)), dtype=int)
    np.add.at(sums, groups, deltas)
    rng = np.random.default_rng(seed)
    draws = []
    for offset in range(0, replicates, 128):
        indices = rng.integers(
            len(counts), size=(min(128, replicates - offset), len(counts))
        )
        draws.append(sums[indices].sum(axis=1) / counts[indices].sum(axis=1)[:, None])
    intervals = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    return {
        f"recall@{k}": {
            "subset": float(subset_hits[:, i].mean()),
            "full": float(full_hits[:, i].mean()),
            "delta_full_minus_subset": float(deltas[:, i].mean()),
            "delta_ci95": intervals[:, i].tolist(),
        }
        for i, k in enumerate(CUTOFFS)
    }


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def ordered_id_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def run(args):
    index = SearchIndex.load(args.index_dir)
    collection = load_coco(args.data_dir)
    ids = index.image_ids
    if set(ids) != set(collection.images):
        raise ValueError("Index and COCO annotation image IDs differ.")
    if not index.model_id or Path(index.model_id).resolve() != args.model.resolve():
        raise ValueError("The encoder path must match the model recorded in the index.")
    if not 0 < args.subset_size < len(ids):
        raise ValueError(
            "The subset must contain at least one image and be smaller than the full gallery."
        )
    if args.seed < 0 or args.bootstrap < 2 or args.batch_size < 1:
        raise ValueError(
            "Use a nonnegative seed, at least two bootstrap draws and a positive batch size."
        )
    if not args.model.is_dir():
        raise ValueError("Supply a local encoder checkpoint directory.")
    rng = np.random.default_rng(args.seed)
    subset = np.sort(rng.choice(np.sort(ids), size=args.subset_size, replace=False))
    encoder = CLIPEncoder(str(args.model), args.device)
    rows = rank_queries(index, encoder, collection.captions, subset, args.batch_size)
    report = {
        "dataset": "COCO 2017 validation captions",
        "model": str(args.model),
        "model_files_sha256": {
            p.name: file_hash(p)
            for p in sorted(args.model.iterdir())
            if p.is_file() and p.suffix in {".json", ".safetensors", ".bin", ".txt"}
        },
        "index_sha256": file_hash(args.index_dir / "index.npz"),
        "annotations_sha256": file_hash(
            args.data_dir / "annotations/captions_val2017.json"
        ),
        "full_ids_sha256": ordered_id_hash(ids),
        "subset_ids_sha256": ordered_id_hash(subset),
        "full_images": len(ids),
        "subset_images": len(subset),
        "queries": len(rows),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "device": getattr(encoder, "device", args.device),
        "python": platform.python_version(),
        "packages": {
            pkg: version(pkg) for pkg in ("numpy", "faiss-cpu", "torch", "transformers")
        },
        "bootstrap_replicates": args.bootstrap,
        "bootstrap_unit": "paired source image, caption-weighted recall; fixed sampled gallery",
        "metrics": summarize(rows, args.seed, args.bootstrap),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "gallery_ids.json").write_text(
        json.dumps({"full": ids.tolist(), "subset": subset.tolist()}) + "\n"
    )
    with (args.output / "queries.csv").open("x", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(QueryRank._fields)
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/local/coco"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/local/index"))
    parser.add_argument("--model", type=Path, default=Path("data/local/tinyclip"))
    parser.add_argument("--subset-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--device", choices=["auto", "cpu", "mps", "cuda"], default="auto"
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/local/measurements") / f"gallery-{stamp}",
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Run directory already exists: {args.output}")
    try:
        report = run(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Experiment failed: {exc}\n")
    print(json.dumps(report["metrics"], indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
