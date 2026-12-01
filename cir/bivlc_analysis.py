"""Score pinned BiVLC with TinyCLIP or analyze the saved trial matrices."""

import argparse
from collections import defaultdict
import hashlib
from importlib.metadata import version
from io import BytesIO
from itertools import islice
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

from huggingface_hub import hf_hub_download, snapshot_download
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from .bivlc import (
    BIVLC_DATASET,
    BIVLC_REVISION,
    BIVLC_SPLIT,
    METRICS,
    clip_pair_scores,
    pair_results,
)
from .cli import positive_int
from .models import CLIPEncoder

SHARD_HASHES = (
    "664a1c3e6a76af239ccaec06c8b9bc137c6582f3ff9bb7bd14f728814d940a10",
    "b7de5c244dbdae3e230ee64173cedfacb5c0667aeab5bf12993af08fa71bc063",
)
TINYCLIP = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"
MODEL_REVISION = "a2a8c6eaa2549ad66eb7c31b85022bf58273a26c"
MODEL_FILES = {
    "config.json": "c586d856dbd5589b67525db9e791ee0917402405672c7773aead373efb7d7bca",
    "model.safetensors": "9339ee3d736344d0ddcaa6c03edc9f89688f08caaea5401220885233da726fcc",
    "preprocessor_config.json": "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
    "tokenizer.json": "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
}


def verify_digest(path, expected):
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


def pinned_shards(paths=None):
    """Return verified official test shards in their original order."""
    if paths is None:
        paths = [
            hf_hub_download(
                BIVLC_DATASET,
                f"data/test-{i:05d}-of-00002.parquet",
                repo_type="dataset",
                revision=BIVLC_REVISION,
            )
            for i in range(2)
        ]
    if len(paths) != len(SHARD_HASHES):
        raise ValueError("Supply both pinned parquet shards in their official order.")
    for path, expected in zip(paths, SHARD_HASHES, strict=True):
        verify_digest(path, expected)
    return tuple(map(Path, paths))


def tinyclip_path(local_path=None):
    folder = Path(
        local_path
        or snapshot_download(
            TINYCLIP, revision=MODEL_REVISION, allow_patterns=list(MODEL_FILES)
        )
    )
    for name, digest in MODEL_FILES.items():
        verify_digest(folder / name, digest)
    return folder


def parquet_rows(path, columns=None, batch_size=16):
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
            yield from batch.to_pylist()


def rgb_image(record):
    with Image.open(BytesIO(record["bytes"])) as image:
        return image.convert("RGB")


def predictions(encoder, paths, batch_size):
    index = 0
    for path in paths:
        source = parquet_rows(path, batch_size=batch_size)
        while batch := list(islice(source, batch_size)):
            images = [
                rgb_image(row[key])
                for row in batch
                for key in ("image", "negative_image")
            ]
            captions = [
                row[key] for row in batch for key in ("caption", "negative_caption")
            ]
            matrices = clip_pair_scores(encoder, images, captions)
            for row, matrix, hits in zip(
                batch, matrices, pair_results(matrices), strict=True
            ):
                yield dict(
                    row_index=index,
                    image=row["image"]["path"],
                    negative_image=row["negative_image"]["path"],
                    category=f"{row['type']}/{row['subtype']}",
                    caption=row["caption"],
                    negative_caption=row["negative_caption"],
                    cosine=matrix.tolist(),
                    correct=dict(zip(METRICS, hits.tolist(), strict=True)),
                )
                index += 1


def cluster_summary(records, seed, replicates):
    """Resample source images, retaining every trial for each sampled image."""
    images, hits = zip(*records)
    sources, assignment, counts = np.unique(
        images, return_inverse=True, return_counts=True
    )
    values = np.asarray(hits, dtype=int)
    totals = np.stack(
        [np.bincount(assignment, weights=column) for column in values.T], axis=1
    )
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, replicates, 100):
        batch = min(100, replicates - start)
        indexes = rng.integers(0, len(sources), size=(batch, len(sources)))
        draws.append(totals[indexes].sum(axis=1) / counts[indexes].sum(axis=1)[:, None])
    bounds = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    return dict(
        trials=len(records),
        unique_source_images=len(sources),
        metrics={
            name: dict(
                correct=int(values[:, i].sum()),
                accuracy=float(values[:, i].mean()),
                ci95=bounds[:, i].tolist(),
            )
            for i, name in enumerate(METRICS)
        },
    )


def analyze(rows, *, seed=2026, replicates=2000):
    if seed < 0 or replicates <= 0:
        raise ValueError("Seed must be nonnegative and replicates must be positive.")
    records = []
    categories = defaultdict(list)
    for index, row in enumerate(rows):
        try:
            source, category = row["image"], row["category"]
            if (
                row["row_index"] != index
                or not isinstance(source, str)
                or not source
                or not isinstance(category, str)
                or not category
            ):
                raise ValueError(
                    "expected sequential indices, source image and category"
                )
            matrix = np.asarray(row["cosine"], dtype=float)
            hits = pair_results(matrix[None, ...])[0].tolist()
            if "correct" in row and row["correct"] != dict(
                zip(METRICS, hits, strict=True)
            ):
                raise ValueError("saved outcomes disagree with cosine scores")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid prediction on line {index + 1}: {error}"
            ) from error
        records.append((source, hits))
        categories[category].append((source, hits))
    if not records:
        raise ValueError("No BiVLC predictions to analyze.")
    return dict(
        bootstrap=dict(
            seed=seed,
            replicates=replicates,
            cluster="source_image",
            interval="percentile",
        ),
        overall=cluster_summary(records, seed, replicates),
        by_category={
            key: cluster_summary(categories[key], seed, replicates)
            for key in sorted(categories)
        },
    )


def score(args):
    dest = args.predictions
    if dest.exists():
        raise FileExistsError(f"Output already exists: {dest}")
    paths = pinned_shards(args.shards)
    encoder = CLIPEncoder(str(tinyclip_path(args.model_dir)), args.device)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=dest.parent, encoding="utf-8"
    ) as tmp:

        def record_rows():
            for row in predictions(encoder, paths, args.batch_size):
                tmp.write(json.dumps(row) + "\n")
                yield row

        result = analyze(record_rows(), seed=args.seed, replicates=args.replicates)
        tmp.flush()
        os.link(
            tmp.name, dest
        )  # Publish the complete file without replacing another run.
    return dict(
        benchmark=BIVLC_DATASET,
        revision=BIVLC_REVISION,
        split=BIVLC_SPLIT,
        model=TINYCLIP,
        model_revision=MODEL_REVISION,
        model_sha256=MODEL_FILES["model.safetensors"],
        device=encoder.device,
        batch_size=args.batch_size,
        platform=platform.platform(),
        software={
            key: version(key)
            for key in ("torch", "numpy", "transformers", "pyarrow", "pillow")
        },
        **result,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "score", help="Generate predictions and print the benchmark report"
    )
    run.add_argument(
        "--model-dir", type=Path, help="Verified local TinyCLIP model directory"
    )
    run.add_argument(
        "--shards", nargs=2, type=Path, help="Verified local test shards in order"
    )
    run.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    run.add_argument("--batch-size", type=positive_int, default=16)
    report = commands.add_parser(
        "summarize", help="Recompute metrics and intervals from cosine scores"
    )
    for command in (run, report):
        command.add_argument("predictions", type=Path, help="Trial-level JSONL file")
        command.add_argument("--seed", type=int, default=2026)
        command.add_argument("--replicates", type=positive_int, default=2000)
    args = parser.parse_args(argv)
    try:
        if args.command == "score":
            result = score(args)
        else:
            with args.predictions.open(encoding="utf-8") as stream:
                result = analyze(
                    (json.loads(line) for line in stream),
                    seed=args.seed,
                    replicates=args.replicates,
                )
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
