"""Evaluate left/right reversal with object-matched, disjoint COCO photo pairs."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from tempfile import mkdtemp
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .bivlc import METRICS, pair_results
from .coco import load_coco
from .models import CLIPEncoder
from .search import SearchIndex


@dataclass(frozen=True)
class Pair:
    a: str
    b: str
    ab: int
    ba: int

    def prompts(self):
        return (
            f"the {self.a} is to the left of the {self.b}",
            f"the {self.b} is to the left of the {self.a}",
        )


def _visible(box, width, height):
    x, y, w, h = box["bbox"]
    side = min(width, height)
    cx, cy = (width - side) / 2, (height - side) / 2
    return (
        not box["iscrowd"]
        and box["area"] >= 0.01 * width * height
        and w > 0
        and h > 0
        and cx <= x
        and x + w <= cx + side
        and cy <= y
        and y + h <= cy + side
    )


def eligible_orders(instances, indexed_ids):
    categories = {cat["id"]: cat["name"] for cat in instances["categories"]}
    boxes = defaultdict(list)
    for box in instances["annotations"]:
        boxes[box["image_id"]].append(box)
    orders = defaultdict(lambda: ([], []))
    for image in instances["images"]:
        image_id = image["id"]
        if image_id not in indexed_ids:
            continue
        width, height = image["width"], image["height"]
        objects = boxes[image_id]
        counts = Counter(box["category_id"] for box in objects)
        singles = sorted(
            (categories[box["category_id"]], box["bbox"])
            for box in objects
            if counts[box["category_id"]] == 1 and _visible(box, width, height)
        )
        for (a, first), (b, second) in combinations(singles, 2):
            gap = 0.02 * width
            if first[0] + first[2] + gap <= second[0]:
                orders[a, b][0].append(image_id)
            elif second[0] + second[2] + gap <= first[0]:
                orders[a, b][1].append(image_id)
    return dict(orders)


def match_orders(orders, seed, cap):
    rng = np.random.default_rng(seed)
    keys = sorted(orders)
    rng.shuffle(keys)
    used = set()
    pairs = []
    for a, b in keys:
        groups = [
            rng.permutation(sorted(set(ids) - used))[:cap] for ids in orders[a, b]
        ]
        for ab, ba in zip(*groups):
            pairs.append(Pair(a, b, int(ab), int(ba)))
            used.update((ab, ba))
    return pairs


def score_matrix(index, image_ids, text_vectors):
    if not np.isin(image_ids, index.image_ids).all():
        raise ValueError("An image ID is missing from the index")
    ranked, similarities = index.search(text_vectors, len(index.image_ids))
    return np.asarray(
        [
            similarities[
                np.arange(len(text_vectors)), (ranked == image_id).argmax(axis=1)
            ]
            for image_id in image_ids
        ]
    )


def flip_consistency(baseline, mirrored):
    return (baseline + mirrored[..., ::-1]) / 2


def summarize(scores):
    results = {}
    for name, success in zip(METRICS, pair_results(scores).T, strict=True):
        n, p, z = len(success), float(success.mean()), 1.959963984540054
        center = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        results[name] = {
            "correct": int(success.sum()),
            "accuracy": p,
            "wilson_95": [max(0.0, center - half), min(1.0, center + half)],
        }
    return results


def paired_change(raw, adjusted, seed):
    change = np.asarray(adjusted, dtype=int) - np.asarray(raw, dtype=int)
    rng = np.random.default_rng(seed)
    samples = rng.choice(change, (10000, len(change)), replace=True).mean(axis=1)
    return {
        "delta": float(change.mean()),
        "wins": int(sum(change > 0)),
        "losses": int(sum(change < 0)),
        "unchanged": int(sum(change == 0)),
        "paired_percentile_95": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def _mirrored_index(pairs, encoder, collection):
    image_ids = [i for pair in pairs for i in (pair.ab, pair.ba)]
    vectors = []
    for start in range(0, len(image_ids), 32):
        images = []
        for i in image_ids[start : start + 32]:
            with Image.open(collection.images[i]) as image:
                images.append(
                    image.convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                )
        vectors.append(encoder.encode_images(images))
    return SearchIndex.build(image_ids, np.concatenate(vectors))


def _scores(index, mirrored, encoder, pairs):
    prompts = sorted({text for pair in pairs for text in pair.prompts()})
    vectors = {}
    for offset in range(0, len(prompts), 32):
        texts = prompts[offset : offset + 32]
        vectors.update(zip(texts, encoder.encode_texts(texts), strict=True))
    original, flipped = [], []
    for pair in pairs:
        text_vectors = np.stack([vectors[t] for t in pair.prompts()])
        original.append(score_matrix(index, (pair.ab, pair.ba), text_vectors))
        flipped.append(score_matrix(mirrored, (pair.ab, pair.ba), text_vectors))
    return np.asarray(original), np.asarray(flipped)


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _selection_summary(orders, pairs, seed, cap):
    counts = Counter((p.a, p.b) for p in pairs)
    return {
        "seed": seed,
        "selection": "Two singleton noncrowd categories, each mask at least 1% of the image, boxes fully in the central square, horizontal gap at least 2% of image width.",
        "eligible_photos": len(
            {i for orders_ab in orders.values() for ids in orders_ab for i in ids}
        ),
        "eligible_category_pairs_with_both_orders": sum(
            bool(ab and ba) for ab, ba in orders.values()
        ),
        "selected_photos": 2 * len(pairs),
        "pairs_by_categories": [
            {"categories": list(key), "pairs": counts[key]} for key in sorted(counts)
        ],
        "metric": "Both decisions in a direction must be strictly correct. Group requires both directions. Ties fail.",
        "iid_continuous_score_reference": {
            "text_to_image": 0.25,
            "image_to_text": 0.25,
            "group": 1 / 6,
        },
        "reference_assumptions": "Four independent, identically distributed continuous scores: each direction needs two independent fair decisions. Group needs both diagonals to be the largest two of four.",
        "uncertainty": "Wilson intervals treat photo pairs as independent. The 10000-replicate paired percentile bootstrap for T2I can collapse when every observed difference is identical.",
        "limitations": "Geometric labels and scene context are uncontrolled beyond the specified boxes. This selected sample supports descriptive interpretation only.",
        "max_pairs_per_category_pair": cap,
        "pairs": len(pairs),
        "category_pairs": len({(p.a, p.b) for p in pairs}),
    }


def _save(output_root, summary, pairs, raw, flipped, result):
    output_root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="spatial-", dir=output_root))
    with (directory / "pairs.jsonl").open("x") as f:
        for pair, before, flipped_scores, after in zip(
            pairs, raw, flipped, result, strict=True
        ):
            row = dict(
                asdict(pair),
                prompts=pair.prompts(),
                baseline=before.tolist(),
                flipped_image=flipped_scores.tolist(),
                flip_consistency=after.tolist(),
            )
            f.write(json.dumps(row) + "\n")
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return directory


def run(data_dir, index_dir, model, output_root, seed=2026, cap=10, device="auto"):
    if cap < 1:
        raise ValueError("Category pair cap must be positive")
    index = SearchIndex.load(index_dir)
    if index.model_id != str(model):
        raise ValueError("Checkpoint path differs from the image index model ID")
    collection = load_coco(data_dir)
    if set(collection.images) != set(index.image_ids):
        raise ValueError("Image IDs in the index and collection differ")
    archive_path = data_dir / "downloads/annotations_trainval2017.zip"
    with ZipFile(archive_path) as archive:
        with archive.open("annotations/instances_val2017.json") as member:
            orders = eligible_orders(json.load(member), set(index.image_ids))
    pairs = match_orders(orders, seed, cap)
    if not pairs:
        raise ValueError("No eligible opposite-order photo pairs")
    encoder = CLIPEncoder(str(model), device)
    mirrored = _mirrored_index(pairs, encoder, collection)
    raw, flipped = _scores(index, mirrored, encoder, pairs)
    result = flip_consistency(raw, flipped)
    summary = {
        **_selection_summary(orders, pairs, seed, cap),
        "model": str(model),
        "device": encoder.device,
        "gallery_size": len(index.image_ids),
        "annotations_zip_sha256": _sha256(archive_path),
        "index_sha256": _sha256(index_dir / "index.npz"),
        "model_weights_sha256": _sha256(Path(model) / "model.safetensors"),
        "baseline": summarize(raw),
        "flip_consistency": summarize(result),
        "primary_t2i_change": paired_change(
            pair_results(raw)[:, 1], pair_results(result)[:, 1], seed
        ),
    }
    return _save(output_root, summary, pairs, raw, flipped, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/local/coco"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/local/index"))
    parser.add_argument("--model", type=Path, default=Path("data/local/tinyclip"))
    parser.add_argument("--output-root", type=Path, default=Path("data/local/research"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cap", type=int, default=10)
    parser.add_argument(
        "--device", default="auto", choices=("cpu", "cuda", "mps", "auto")
    )
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
