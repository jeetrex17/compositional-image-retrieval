"""Build offline COCO display previews from checksum-verified source archives."""

import argparse
import io
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from PIL import Image

MEMBER = re.compile(r"train2017/[0-9]{12}\.jpg")


def validate(names):
    ordered = list(names)
    if (
        not ordered
        or len(set(ordered)) != len(ordered)
        or any(
            not isinstance(name, str) or not MEMBER.fullmatch(name) for name in ordered
        )
    ):
        raise ValueError("Expected unique COCO train JPEG names")
    return ordered


@contextmanager
def output_zip(path):
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(destination)
    with NamedTemporaryFile(dir=destination.parent, suffix=".zip") as temp:
        with ZipFile(temp, "w", allowZip64=True) as writer:
            yield writer
        temp.flush()
        os.link(temp.name, destination)


def read_photo(archive, name):
    info = archive.getinfo(name)
    if not 0 < info.file_size <= 32 * 1024 * 1024:
        raise ValueError(f"Unexpected JPEG member size for {name}")
    return archive.read(info)


def read_jpeg(archive, name):
    data = read_photo(archive, name)
    # Allow encoder metadata trailing the JPEG end-of-image marker.
    if not data.startswith(b"\xff\xd8") or b"\xff\xd9" not in data:
        raise ValueError(f"Invalid JPEG in {name}")
    return data


def build(raw, output, names):
    names = validate(names)
    with ZipFile(raw) as source, output_zip(output) as dest:
        for name in names:
            raw = read_photo(source, name)
            try:
                photo = Image.open(io.BytesIO(raw), formats=("JPEG", "PNG"))
            except OSError as exc:
                raise ValueError(f"Invalid photo in {name}") from exc
            with photo as image:
                image.draft("RGB", (384, 384))
                image.thumbnail((384, 384), Image.Resampling.LANCZOS)
                encoded = io.BytesIO()
                image.convert("RGB").save(encoded, "JPEG", quality=72)
                dest.writestr(name, encoded.getvalue())


def merge(parts, output, names):
    expected = set(validate(names))
    with output_zip(output) as dest:
        for part in parts:
            with ZipFile(part) as source:
                for name in source.namelist():
                    if name not in expected:
                        raise ValueError(f"Duplicate or unexpected photo {name}")
                    expected.remove(name)
                    dest.writestr(name, read_jpeg(source, name))
        if expected:
            raise ValueError(f"Missing {len(expected)} photos")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    shard = commands.add_parser("build")
    shard.add_argument("--archive", required=True)
    shard.add_argument("--members", type=Path, required=True)
    combine = commands.add_parser("merge")
    combine.add_argument("--parts", nargs="+", required=True)
    combine.add_argument("--member-lists", type=Path, nargs="+", required=True)
    for sub in (shard, combine):
        sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "build":
        build(args.archive, args.output, json.loads(args.members.read_text()))
    else:
        names = [
            name for path in args.member_lists for name in json.loads(path.read_text())
        ]
        merge(args.parts, args.output, names)


if __name__ == "__main__":
    main()
