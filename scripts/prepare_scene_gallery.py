"""Verify a local COCO 2017 train ZIP and optionally write detector manifests.

From the repository root, prepare eight disjoint archive-order shards:

    python scripts/prepare_scene_gallery.py --archive /path/train2017.zip \
        --manifest-dir data/local/train-members --shards 8

Run the existing detector on a shard with the official Faster R-CNN checkpoint:

    python -m cir.scene_archive_detect --archive /path/train2017.zip \
        --members data/local/train-members/train-00.json --strip-prefix train2017 \
        --weights /path/detector.pth --output data/local/train-00.jsonl --device cuda

Use --device cpu for CPU inference. Repeat for every shard. Pass all detector
outputs and the validation detections to python -m cir.scene_index --detections
and choose an --output path. Omit --manifest-dir and --shards to verify only.
"""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from struct import pack
from zipfile import BadZipFile, ZipFile


SOURCE = "https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip"
CHECKSUM_REFERENCE = (
    "https://github.com/tensorflow/datasets/blob/master/"
    "tensorflow_datasets/url_checksums/coco_captions.txt"
)
TRAIN_BYTES = 19_336_861_798
TRAIN_SHA256 = "69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929"
TRAIN_IMAGES = 118_287
# SHA-256 of sorted numeric IDs from official instances_train2017.json, packed
# as signed little-endian int64. Its annotation ZIP is in the reference above.
TRAIN_ID_SHA256 = "5e65b4ed8416c9832ec4ef3db61b720a0b49a7ca29b1a46d8af868163625578a"
MEMBER = re.compile(r"train2017/([0-9]{12})\.jpg")


def verified_members(path):
    with path.open("rb") as file:
        if os.fstat(file.fileno()).st_size != TRAIN_BYTES:
            raise ValueError(f"Expected the {TRAIN_BYTES:,}-byte COCO train archive.")
        checksum = sha256()
        while chunk := file.read(4 * 1024 * 1024):
            checksum.update(chunk)
        if checksum.hexdigest() != TRAIN_SHA256:
            raise ValueError("Train ZIP SHA-256 differs from the published checksum.")
        file.seek(0)
        with ZipFile(file) as archive:
            entries = sorted(archive.infolist(), key=lambda entry: entry.header_offset)
    names = []
    ids = set()
    for entry in entries:
        if entry.is_dir():
            continue
        match = MEMBER.fullmatch(entry.filename)
        if not match or not entry.file_size:
            raise ValueError(f"Unexpected member in train ZIP: {entry.filename!r}")
        ids.add(int(match[1]))
        names.append(entry.filename)
    digest = sha256(b"".join(pack("<q", image_id) for image_id in sorted(ids)))
    if (
        len(names) != len(ids)
        or len(ids) != TRAIN_IMAGES
        or digest.hexdigest() != TRAIN_ID_SHA256
    ):
        raise ValueError(
            "Archive image IDs differ from the official COCO train annotations."
        )
    return names


def write_manifests(directory, names, shards):
    counts = []
    width = max(2, len(str(shards - 1)))
    with ExitStack() as cleanup:
        directory.mkdir()
        cleanup.callback(directory.rmdir)
        for i in range(shards):
            start = len(names) * i // shards
            stop = len(names) * (i + 1) // shards
            path = directory / f"train-{i:0{width}d}.json"
            with path.open("x", encoding="utf-8") as file:
                cleanup.callback(path.unlink)
                json.dump(names[start:stop], file)
                file.write("\n")
            counts.append(stop - start)
        cleanup.pop_all()
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n", 1)[0],
        epilog="Omit --manifest-dir and --shards to verify only.",
    )
    parser.add_argument(
        "--archive", type=Path, required=True, help="Local official train2017.zip"
    )
    parser.add_argument(
        "--manifest-dir", type=Path, help="Fresh directory for member manifests"
    )
    parser.add_argument(
        "--shards", type=int, help="Number of nonempty shards (default: 1)"
    )
    args = parser.parse_args(argv)
    if args.shards is not None and (
        args.manifest_dir is None or not 1 <= args.shards <= TRAIN_IMAGES
    ):
        parser.error(
            f"--shards requires --manifest-dir and a count from 1 to {TRAIN_IMAGES}."
        )
    destination = args.manifest_dir
    if destination is not None and (destination.exists() or destination.is_symlink()):
        parser.error("Choose a fresh --manifest-dir.")
    try:
        names = verified_members(args.archive)
        counts = (
            write_manifests(destination, names, args.shards or 1) if destination else []
        )
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f"COCO train gallery preparation failed: {error}\n")
    print(
        json.dumps(
            {
                "source": SOURCE,
                "checksum_reference": CHECKSUM_REFERENCE,
                "bytes": TRAIN_BYTES,
                "sha256": TRAIN_SHA256,
                "jpeg_members": len(names),
                "annotation_ids_sha256": TRAIN_ID_SHA256,
                "id_match": True,
                "shard_counts": counts,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
