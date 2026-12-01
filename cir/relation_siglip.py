"""Score the frozen COCO relationship gallery with the SigLIP2 global encoder."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .relation_eval import (
    METRICS,
    digest,
    judgments,
    load_instances,
    paired_interval,
    protocol,
    query_metrics,
)
from .relation_external import CHECKPOINTS, encode_siglip, load_checkpoint


def references(queries, path):
    with path.open() as source:
        rows = [json.loads(row) for row in source]
    expected = json.loads(json.dumps([asdict(q) for q in queries]))
    observed = [{k: r[k] for k in asdict(queries[0])} for r in rows]
    if observed != expected:
        raise ValueError("Core run judgments differ from this gallery")
    return [r["methods"]["regions"] for r in rows]


def run(args):
    ids, queries = judgments(load_instances(args.annotations))
    if not queries:
        raise ValueError("No eligible bidirectional queries")
    baseline = references(queries, args.core_queries)
    photos = [args.images / f"{i:012d}.jpg" for i in ids]
    if not all(p.is_file() for p in photos):
        raise ValueError("Incomplete COCO validation gallery")
    checkpoint = load_checkpoint("siglip2", args.model)
    start = perf_counter()
    scores = np.asarray(
        encode_siglip(
            photos,
            [q.prompt() for q in queries],
            checkpoint,
            args.device,
            args.batch_size,
        )
    )
    if scores.shape != (len(queries), len(ids)):
        raise ValueError("Expected one dense score per query and gallery image")
    metrics = [
        query_metrics(ids, row, q) for q, row in zip(queries, scores, strict=True)
    ]
    repo, revision, sha = CHECKPOINTS["siglip2"]
    report = {
        "model": repo,
        "revision": revision,
        "weights_sha256": sha,
        "configuration_sha256": {
            p.name: digest(p)
            for p in sorted(checkpoint.iterdir())
            if p.suffix in {".json", ".model", ".txt"}
        },
        "gallery_images": len(ids),
        "queries": len(queries),
        "protocol": protocol(queries),
        "macro": {k: float(np.mean([r[k] for r in metrics])) for k in METRICS},
        "siglip_minus_regions": {
            k: paired_interval(
                queries, [r[k] - b[k] for r, b in zip(metrics, baseline, strict=True)]
            )
            for k in METRICS
        },
        "serving_policy": "Dense encoder returns ten results per query, including when all cosine scores are nonpositive.",
        "device": args.device,
        "batch_size": args.batch_size,
        "wall_seconds": perf_counter() - start,
        "versions": {
            name: version(name) for name in ("torch", "transformers", "numpy")
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.output / "scores.npz").open("xb") as f:
        np.savez_compressed(
            f,
            scores=scores,
            image_ids=np.asarray(ids),
            queries=np.asarray([q.prompt() for q in queries]),
        )
    with (args.output / "queries.jsonl").open("x") as f:
        for q, row in zip(queries, metrics, strict=True):
            f.write(json.dumps({**asdict(q), **row}) + "\n")
    print(json.dumps(report["macro"]))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--annotations",
        type=Path,
        default=Path("data/local/coco/downloads/annotations_trainval2017.zip"),
    )
    p.add_argument("--images", type=Path, default=Path("data/local/coco/val2017"))
    p.add_argument(
        "--model", type=Path, default=Path("data/local/relations/models/siglip2")
    )
    p.add_argument("--core-queries", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cuda", "cpu"), default="cpu")
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args(argv)
    if args.batch_size < 1 or args.output.exists():
        p.error("Use a positive batch size and fresh output path")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
