"""Run frozen object detection directly on ZIP members, with optional disjoint shards."""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from .relation_detect import (
    WEIGHTS_SHA256,
    digest,
    extract_items,
    infer_batch,
    load_detector,
)

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def select_members(archive, requested=None, prefix=None):
    entries = [
        m
        for m in archive.infolist()
        if PurePosixPath(m.filename).suffix.lower() in _IMAGE_EXTENSIONS
    ]
    by_name = {m.filename: m for m in entries}
    if len(by_name) != len(entries):
        raise ValueError("Image member names must be unique")
    names = sorted(by_name) if requested is None else requested
    if (
        not names
        or len(set(names)) != len(names)
        or any(n not in by_name for n in names)
    ):
        raise ValueError("Expected distinct image names present in the ZIP")
    rows = []
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name:
            raise ValueError("Unsafe member name")
        identifier = path.relative_to(prefix) if prefix else path
        rows.append((str(identifier), by_name[name]))
    return rows


def extract_archive(archive, members, output, settings, score_images, batch_size):
    manifest = hashlib.sha256()
    for name, member in members:
        manifest.update(
            json.dumps([name, member.CRC, member.file_size]).encode() + b"\n"
        )

    def score(batch):
        # ZipFile.read checks the member CRC before any pixels enter inference.
        return score_images([io.BytesIO(archive.read(member)) for _, member in batch])

    extract_items(
        members,
        [name for name, _ in members],
        manifest.hexdigest(),
        output,
        settings,
        score,
        batch_size,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--members", type=Path, help="JSON array of exact ZIP member names"
    )
    parser.add_argument(
        "--strip-prefix", help="Remove this directory from emitted image IDs"
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument(
        "--disable-cudnn",
        action="store_true",
        help="Use native CUDA convolutions on the lab image",
    )
    args = parser.parse_args(argv)
    if args.batch_size < 1 or digest(args.weights) != WEIGHTS_SHA256:
        parser.error("Require the official checkpoint and positive batch size")
    import torch
    import torchvision

    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False
    requested = json.loads(args.members.read_text()) if args.members else None
    with ZipFile(args.archive) as archive:
        rows = select_members(archive, requested, args.strip_prefix)
        model, labels = load_detector(args.weights, args.device)
        settings = dict(
            weights_sha256=WEIGHTS_SHA256,
            device=args.device,
            cudnn_enabled=bool(torch.backends.cudnn.enabled),
            threshold=0.20,
            max_detections=24,
            torch_version=str(torch.__version__),
            torchvision_version=str(torchvision.__version__),
        )

        def score(images):
            return infer_batch(model, labels, images, args.device, 0.20, 24)

        extract_archive(archive, rows, args.output, settings, score, args.batch_size)


if __name__ == "__main__":
    main()
