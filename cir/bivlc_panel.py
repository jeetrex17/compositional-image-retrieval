"""Paired TinyCLIP and BLIP comparison on a randomly sampled, balanced BiVLC panel."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from .bivlc import (
    BIVLC_DATASET,
    BIVLC_REVISION,
    METRICS,
    clip_pair_scores,
    reranker_pair_scores,
    pair_results,
)
from .models import BLIPReranker, CLIPEncoder

BLIP_ID = "Salesforce/blip-itm-base-flickr"
BLIP_REVISION = "a492fd8ed0b301706ddd08a251a5574f959416ca"
BLIP_FILES = {
    "config.json": "9c63f0bf54c4683a7ad4ffb8c9846c7cb3d48130b2ba6620c43a7a7eaed0f9fd",
    "preprocessor_config.json": "0aa66e2e9ac3ea3b5cd4388c35072e22db4e1cc1f96c7872bed07749c712ade1",
    "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "tokenizer_config.json": "86da6fdb761b02f73a05561aba71711c2d7c205fe1fd1744046173a410263925",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "pytorch_model.bin": "8d5e0fa9646853f11ba81db09b89f2265ed60ff1d7e69e594f46e103db391488",
}


def blip_path(path=None):
    from huggingface_hub import snapshot_download
    from .bivlc_analysis import verify_digest

    directory = Path(
        path
        or snapshot_download(
            BLIP_ID, revision=BLIP_REVISION, allow_patterns=list(BLIP_FILES)
        )
    )
    for name, digest in BLIP_FILES.items():
        verify_digest(directory / name, digest)
    # Transformers can prefer optional tokenizer overrides and alternative weights.
    for entry in directory.iterdir():
        if (
            entry.suffix in {".json", ".bin", ".safetensors", ".txt", ".model"}
            and entry.name not in BLIP_FILES
        ):
            raise ValueError(
                f"Unexpected model or tokenizer input in the pinned BLIP snapshot: {entry.name}"
            )
    return directory


def select_indices(labels, per_stratum, seed):
    if per_stratum < 1 or not labels:
        raise ValueError("Provide samples and a positive number of trials per stratum.")
    population = defaultdict(list)
    for index, label in enumerate(labels):
        population[label].append(index)
    rng = np.random.default_rng(seed)
    return sorted(
        int(index)
        for name in sorted(population)
        for index in rng.choice(
            population[name], min(per_stratum, len(population[name])), replace=False
        )
    )


def _scored(matrix):
    flags = pair_results(matrix[None])[0]
    return {
        "scores": matrix.tolist(),
        "correct": dict(zip(METRICS, flags.tolist(), strict=True)),
    }


def score_row(index, row, encoder, reranker):
    from .bivlc_analysis import rgb_image

    images = [rgb_image(row[key]) for key in ("image", "negative_image")]
    texts = [row[key] for key in ("caption", "negative_caption")]
    cosine = clip_pair_scores(encoder, images, texts)[0]
    scores = reranker_pair_scores(reranker, images, texts)[0]
    return {
        "row_index": index,
        "source_image": row["image"]["path"],
        "edited_image": row["negative_image"]["path"],
        "captions": texts,
        "stratum": f"{row['type']}/{row['subtype']}",
        "tinyclip": _scored(cosine),
        "blip": _scored(scores),
    }


def _interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist() if len(values) else None


def _metric(values, mean, boot, clustered):
    a, b = values.T
    return {
        "tinyclip": float(mean[0]),
        "blip": float(mean[1]),
        "difference": float(mean[1] - mean[0]),
        "tinyclip_ci95": _interval(boot[:, 0]),
        "blip_ci95": _interval(boot[:, 1]),
        "difference_ci95": _interval(boot[:, 1] - boot[:, 0]),
        "source_cluster_difference_ci95": _interval(clustered[:, 1] - clustered[:, 0]),
        "blip_wins": int((b > a).sum()),
        "tinyclip_wins": int((a > b).sum()),
        "both_correct": int(((a == 1) & (b == 1)).sum()),
        "both_wrong": int(((a == 0) & (b == 0)).sum()),
    }


def _cluster_bootstrap(values, masks, sources, seed, draws):
    # Resample original photographs; the same multiplicity follows a photo across strata.
    ids, ix = np.unique(sources, return_inverse=True)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=draws)[
        :, ix
    ]
    valid = np.logical_and.reduce([weights[:, mask].sum(axis=1) > 0 for mask in masks])
    averages = []
    for mask in masks:
        counts = weights[valid][:, mask]
        sums = np.einsum("bn,nmk->bmk", counts, values[mask])
        averages.append(sums / counts.sum(axis=1)[:, None, None])
    return np.mean(averages, axis=0)


def summarize(rows, seed, draws=2000):
    """Estimate equal-stratum accuracy and paired differences, with percentile intervals."""
    if not rows or draws < 1:
        raise ValueError(
            "Provide a nonempty set of predictions and positive bootstrap draws."
        )
    groups = np.array([r["stratum"] for r in rows])
    names = sorted(set(groups))
    masks = [groups == g for g in names]
    sources = [r["source_image"] for r in rows]
    values = np.array(
        [
            [[r[m]["correct"][k] for m in ("tinyclip", "blip")] for k in METRICS]
            for r in rows
        ],
        dtype=int,
    )
    strata = [values[mask] for mask in masks]
    point = np.mean([p.mean(axis=0) for p in strata], axis=0)
    rng = np.random.default_rng(seed)
    boot = np.mean(
        [p[rng.integers(len(p), size=(draws, len(p)))].mean(axis=1) for p in strata],
        axis=0,
    )
    clustered = _cluster_bootstrap(values, masks, sources, seed, draws)
    return {
        "paired_trials": len(rows),
        "unique_source_images": len(set(sources)),
        "bootstrap": {
            "seed": seed,
            "draws": draws,
            "source_cluster_valid_draws": len(clustered),
            "method": "Paired within-stratum trial resampling; percentile 95% intervals. Sensitivity resamples original photos and retains draws with all strata represented.",
        },
        "metrics": {
            k: _metric(values[:, i], point[i], boot[:, i], clustered[:, i])
            for i, k in enumerate(METRICS)
        },
        "by_stratum": {
            g: {
                "samples": len(p),
                "correct": {
                    k: dict(
                        zip(
                            ("tinyclip", "blip"),
                            p[:, i].sum(axis=0).tolist(),
                            strict=True,
                        )
                    )
                    for i, k in enumerate(METRICS)
                },
            }
            for g, p in zip(names, strata, strict=True)
        },
    }


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def run(paths, encoder, reranker, output, *, per_stratum, seed, model_info):
    from .bivlc_analysis import parquet_rows

    if output.exists():
        raise FileExistsError(f"Run output already exists: {output}")
    labels = [
        f"{r['type']}/{r['subtype']}"
        for p in paths
        for r in parquet_rows(p, columns=["type", "subtype"])
    ]
    selected = select_indices(labels, per_stratum, seed)
    output.mkdir(parents=True, exist_ok=False)
    _write_json(
        output / "selection.json",
        {
            "dataset": BIVLC_DATASET,
            "revision": BIVLC_REVISION,
            "split": "test",
            "seed": seed,
            "per_stratum": per_stratum,
            "population": dict(Counter(labels)),
            "row_indices": selected,
            "method": "Sorted type/subtype strata and numpy PCG64 simple random sampling without replacement.",
            "estimand": "Equal-stratum mean probability that both captions select the correct image.",
            "primary": "BLIP minus TinyCLIP strict text-to-image accuracy.",
        },
    )
    chosen = set(selected)
    rows = (r for path in paths for r in parquet_rows(path))
    predictions = [
        score_row(idx, row, encoder, reranker)
        for idx, row in enumerate(rows)
        if idx in chosen
    ]
    if [r["row_index"] for r in predictions] != selected:
        raise ValueError("Incomplete panel predictions.")
    with (output / "predictions.jsonl").open("x") as stream:
        for record in predictions:
            stream.write(json.dumps(record) + "\n")
    result = dict(
        summarize(predictions, seed),
        models=model_info,
        versions={
            k: version(k)
            for k in ("numpy", "torch", "transformers", "pyarrow", "Pillow")
        },
    )
    _write_json(output / "summary.json", result)
    return result


def main(argv=None):
    from .bivlc_analysis import (
        MODEL_FILES,
        MODEL_REVISION,
        TINYCLIP,
        pinned_shards,
        tinyclip_path,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shards",
        nargs=2,
        type=Path,
        help="Official test parquet files, in shard order",
    )
    parser.add_argument(
        "--tinyclip",
        type=Path,
        help="Local pinned TinyCLIP snapshot (download if omitted)",
    )
    parser.add_argument(
        "--blip",
        type=Path,
        help="Local pinned Salesforce/blip-itm-base-flickr snapshot (download if omitted)",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--per-stratum", type=int, default=20)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists() or args.seed < 0 or args.per_stratum < 1:
        parser.error(
            "Choose a fresh output directory, nonnegative seed, and positive trials per stratum."
        )
    paths = pinned_shards(args.shards)
    tiny_path = tinyclip_path(args.tinyclip)
    blip_directory = blip_path(args.blip)
    info = {
        "tinyclip": {
            "id": TINYCLIP,
            "revision": MODEL_REVISION,
            "files_sha256": MODEL_FILES,
        },
        "blip": {
            "id": BLIP_ID,
            "revision": BLIP_REVISION,
            "files_sha256": BLIP_FILES,
        },
    }
    encoder = CLIPEncoder(str(tiny_path), args.device)
    reranker = BLIPReranker(str(blip_directory), args.device)
    result = run(
        paths,
        encoder,
        reranker,
        args.output,
        per_stratum=args.per_stratum,
        seed=args.seed,
        model_info=dict(info, device=encoder.device),
    )
    print(json.dumps(result["metrics"]["text_to_image"], indent=2))


if __name__ == "__main__":
    main()
