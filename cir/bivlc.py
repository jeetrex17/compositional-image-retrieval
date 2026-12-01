"""Evaluate both retrieval directions on the official BiVLC test split."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import islice
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

import numpy as np
from PIL import Image

BIVLC_DATASET = "imirandam/BiVLC"
BIVLC_REVISION = "618ad54047c6bc3807226ce15de6b5ca027c4255"
BIVLC_SPLIT = "test"
METRICS = ("image_to_text", "text_to_image", "group")
_VIEWER = "https://datasets-server.huggingface.co"
_IMAGE_KEYS = ("image", "negative_image")


def _load_bivlc(*, revision, cache_dir):
    from datasets import load_dataset

    return load_dataset(
        BIVLC_DATASET,
        revision=revision,
        split=BIVLC_SPLIT,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        streaming=True,
    )


def _viewer_image(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != urlsplit(_VIEWER).netloc:
        raise ValueError("Unexpected image URL in the BiVLC dataset viewer.")
    with urlopen(url, timeout=30) as response:
        with Image.open(BytesIO(response.read())) as image:
            return image.convert("RGB")


def _load_viewer_rows(revision, limit):
    if limit is None or limit > 100:
        raise ValueError("The dataset viewer requires a limit of 1 to 100 trials.")
    with urlopen(
        f"https://huggingface.co/api/datasets/{BIVLC_DATASET}", timeout=20
    ) as response:
        if json.load(response).get("sha") != revision:
            raise ValueError(
                "The dataset viewer does not match the pinned BiVLC revision."
            )
    query = urlencode(
        {
            "dataset": BIVLC_DATASET,
            "config": "default",
            "split": BIVLC_SPLIT,
            "offset": 0,
            "length": limit,
        }
    )
    with urlopen(f"{_VIEWER}/rows?{query}", timeout=30) as response:
        entries = json.load(response).get("rows", [])
    if [entry["row_idx"] for entry in entries] != list(range(limit)):
        raise ValueError(
            "The BiVLC dataset viewer returned an incomplete set of trials."
        )
    rows = [entry["row"] for entry in entries]
    with ThreadPoolExecutor(max_workers=8) as pool:
        images = iter(
            pool.map(
                _viewer_image, (row[key]["src"] for row in rows for key in _IMAGE_KEYS)
            )
        )
        return [
            dict(row, image=next(images), negative_image=next(images)) for row in rows
        ]


def pair_results(scores: np.ndarray) -> np.ndarray:
    """Return I2T, T2I and group correctness for each [image, text] score matrix."""
    if scores.ndim != 3 or scores.shape[1:] != (2, 2) or not np.isfinite(scores).all():
        raise ValueError("BiVLC requires a finite 2×2 score matrix per sample.")

    original = scores[:, 0, 0]
    edited = scores[:, 1, 1]
    wrong_text = scores[:, 0, 1]
    wrong_image = scores[:, 1, 0]
    image_to_text = (original > wrong_text) & (edited > wrong_image)
    text_to_image = (original > wrong_image) & (edited > wrong_text)
    return np.column_stack(
        (image_to_text, text_to_image, image_to_text & text_to_image)
    )


def _normalized_pairs(embeddings, sample_count):
    vectors = np.asarray(embeddings, dtype=np.float64)
    if vectors.ndim != 2 or len(vectors) != sample_count * 2:
        raise ValueError(
            "The encoder must return one vector for each image or caption."
        )
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths == 0):
        raise ValueError("BiVLC requires finite, nonzero embeddings.")
    return (vectors / lengths).reshape(sample_count, 2, -1)


def clip_pair_scores(encoder, images, captions):
    """Return normalized cosine matrices indexed by trial, image, then caption."""
    samples = len(images) // 2
    image_vectors = _normalized_pairs(encoder.encode_images(images), samples)
    text_vectors = _normalized_pairs(encoder.encode_texts(captions), samples)
    return np.einsum("nid,njd->nij", image_vectors, text_vectors)


def reranker_pair_scores(reranker, images, captions):
    """Return matching scores indexed by trial, image, then caption."""
    # Each image is scored against both captions with no label supplied to the model.
    pair_images = [image for image in images for _ in range(2)]
    pair_captions = [
        caption
        for index in range(0, len(captions), 2)
        for caption in captions[index : index + 2] * 2
    ]
    scores = np.asarray(reranker.score_pairs(pair_images, pair_captions))
    if scores.shape != (len(pair_images),):
        raise ValueError(
            "The reranker must return one score for each image–caption pair."
        )
    return scores.reshape(-1, 2, 2)


def _summarize(outcomes):
    return dict(zip(METRICS, outcomes.mean(axis=0).tolist(), strict=True))


def evaluate_bivlc(
    encoder,
    reranker=None,
    limit: int | None = None,
    batch_size: int = 8,
    *,
    revision: str = BIVLC_REVISION,
    cache_dir: str | Path | None = None,
    viewer: bool = False,
) -> dict:
    """Stream test rows in dataset order and report official accuracy fractions."""
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError("Batch size and sample limit must be positive.")

    source = (
        _load_viewer_rows(revision, limit)
        if viewer
        else _load_bivlc(revision=revision, cache_dir=cache_dir)
    )
    rows = islice(source, limit)
    categories = []
    baseline = []
    reranked = []
    while batch := list(islice(rows, batch_size)):
        images = [row[key].convert("RGB") for row in batch for key in _IMAGE_KEYS]
        captions = [
            row[key] for row in batch for key in ("caption", "negative_caption")
        ]
        categories.extend(f"{row['type']}/{row['subtype']}" for row in batch)
        baseline.append(pair_results(clip_pair_scores(encoder, images, captions)))
        if reranker is not None:
            reranked.append(
                pair_results(reranker_pair_scores(reranker, images, captions))
            )

    if not categories:
        raise ValueError("BiVLC returned no samples to evaluate.")
    outcomes = {"baseline": np.concatenate(baseline)}
    if reranked:
        outcomes["reranker"] = np.concatenate(reranked)
    category_labels = np.asarray(categories)
    by_category = {}
    for category in sorted(set(categories)):
        selected = category_labels == category
        by_category[category] = {
            "samples": int(selected.sum()),
            **{name: _summarize(values[selected]) for name, values in outcomes.items()},
        }
    return {
        "dataset": BIVLC_DATASET,
        "revision": revision,
        "split": BIVLC_SPLIT,
        "source": "dataset_viewer" if viewer else "pinned_parquet",
        "samples": len(categories),
        **{name: _summarize(values) for name, values in outcomes.items()},
        "by_category": by_category,
    }
