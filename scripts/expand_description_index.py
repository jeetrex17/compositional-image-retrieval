"""Extend a CLIP index with images from a COCO training-preview ZIP.

Run from the repository root with python -m scripts.expand_description_index.
"""

import argparse
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image

from cir.models import CLIPEncoder
from cir.search import SearchIndex


def _members(archive, base_ids):
    entries = []
    ids = set(map(int, base_ids))
    for info in archive.infolist():
        if info.is_dir():
            continue
        match = re.fullmatch(r"train2017/([0-9]{12})\.jpg", info.filename)
        if not match or not 0 < info.file_size <= 32 * 1024 * 1024:
            raise ValueError(f"Invalid preview entry: {info.filename}")
        image_id = int(match[1])
        if image_id in ids:
            raise ValueError(f"Duplicate image ID: {image_id}")
        ids.add(image_id)
        entries.append((image_id, info))
    if not entries:
        raise ValueError("The archive contains no previews.")
    return entries


def extend_index(base, archive_path, output, encoder, batch_size=32):
    if base.resolve() == output.resolve() or batch_size < 1:
        raise ValueError(
            "Choose a separate output directory and a positive batch size."
        )
    base_index = SearchIndex.load(base)
    if encoder.model_id != base_index.model_id:
        raise ValueError("The encoder must match the base index model.")
    with np.load(base / "index.npz", allow_pickle=False) as payload:
        base_vectors = payload["vectors"]
    with ZipFile(archive_path) as archive:
        entries = _members(archive, base_index.image_ids)
        vectors = np.empty(
            (len(entries) + len(base_vectors), base_vectors.shape[1]), dtype=np.float32
        )
        vectors[: len(base_vectors)] = base_vectors
        for start in range(0, len(entries), batch_size):
            batch = entries[start : start + batch_size]
            images = []
            for _, info in batch:
                with Image.open(BytesIO(archive.read(info))) as image:
                    images.append(image.convert("RGB"))
            offset = len(base_vectors) + start
            features = np.asarray(encoder.encode_images(images), dtype=np.float32)
            if features.shape != (len(batch), vectors.shape[1]):
                raise ValueError("Unexpected encoder output dimensions.")
            vectors[offset : offset + len(batch)] = features
            if start // batch_size % 100 == 0:
                print(
                    f"Encoded {start + len(batch):,} of {len(entries):,} previews",
                    flush=True,
                )
    ids = np.concatenate((base_index.image_ids, [image_id for image_id, _ in entries]))
    SearchIndex.build(ids, vectors, model_id=encoder.model_id).save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("data/local/index"))
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("data/local/whole-scenes/train2017-previews.zip"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/local/index-expanded")
    )
    parser.add_argument("--model", default="data/local/tinyclip")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    extend_index(
        args.base,
        args.archive,
        args.output,
        CLIPEncoder(args.model, args.device),
        args.batch_size,
    )


if __name__ == "__main__":
    main()
