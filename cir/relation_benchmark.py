"""Prepare the authors' controlled What'sUp photographs and relation labels."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from PIL import Image

GROUP_COUNTS = {"A": 103, "B": 102}
DIRECTORIES = {"A": "controlled_images", "B": "controlled_clevr"}
RELATIONS = {
    "left": ("left_of", "to the left of"),
    "right": ("right_of", "to the right of"),
    "on": ("on", "on"),
    "under": ("under", "under"),
    "in_front": ("in-front_of", "in front of"),
    "behind": ("behind", "behind"),
}
LABELS = {
    "A": {"left", "right", "on", "under"},
    "B": {"left", "right", "in_front", "behind"},
}
# Google Drive IDs are from the authors' dataset_zoo/aro_datasets.py.
FILE_IDS = {
    "a.json": "1ap8mmmpQjLIjPGuplkpBgc1hoEHCj4hm",
    "b.json": "1unNNosLbdy9NDjgj4l8fsQP3WiAAGA6z",
    "a.tar.gz": "19KGYVQjrV3syb00GgcavB2nZTW5NXX0H",
    "b.tar.gz": "13jdBpg8t3NqW3jrL6FK8HO93vwsUjDxG",
}
DIGESTS = {
    "a.tar.gz": "4fc005e7ab1e2ac5e5836d2456dd9ae930239c44953b0b2d3e9523f6ad5b1a69",
    "b.tar.gz": "df8b23af7dc73c4bf98937777b7a5d85aab42598eace82fa7adad5802df2c493",
    "a.json": "77ee94ae35552ed643ecd47f700daa178e10051458baae99d5c4c5d5922590d3",
    "b.json": "2c0df1ab59d13d71442752b4b3c7353114d712a785b0850ec22e11c2b0c474c9",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _parse(subset, record):
    source = record["image_path"]
    match = re.fullmatch(
        rf"data/{DIRECTORIES[subset]}/([a-z-]+)_([a-z_-]+)_([a-z-]+)\.jpeg", source
    )
    if not match:
        raise ValueError(f"Unexpected What'sUp image path: {source!r}")
    subj, label, obj = match.groups()
    subject, object_name = subj.replace("-", " "), obj.replace("-", " ")
    captions = record["caption_options"]
    expected = {
        name: f"A {subject} {RELATIONS[name][1]} a {object_name}"
        for name in LABELS[subset]
    }
    relation = next((name for name in expected if RELATIONS[name][0] == label), None)
    if not relation or not isinstance(captions, list) or len(captions) != 4:
        raise ValueError(f"Invalid labels in {source}")
    if captions[0] != expected[relation] or set(captions) != set(expected.values()):
        raise ValueError(
            f"Caption labels disagree with the release filename in {source}"
        )
    image_id = hashlib.sha256(source.encode("ascii")).hexdigest()[:24]
    return {
        "image_id": image_id,
        "path": f"images/{image_id}.jpg",
        "subset": subset,
        "group": f"{subset}/{subj}/{obj}",
        "subject": subject,
        "object": object_name,
        "relation": relation,
        "caption": captions[0],
    }


def annotations(subset, records):
    """Validate each official four-image group, retaining its published captions."""
    rows = [_parse(subset, record) for record in records]
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row["relation"])
    if not groups or any(
        len(labels) != 4 or set(labels) != LABELS[subset] for labels in groups.values()
    ):
        raise ValueError("Duplicate or missing relation within a controlled group")
    return rows


def extract(archive_path, records, rows, root):
    """Read only named regular JPEG members; all destinations are opaque local IDs."""
    expected = {
        record["image_path"].removeprefix("data/"): row["path"]
        for record, row in zip(records, rows, strict=True)
    }
    (root / "images").mkdir(exist_ok=True)
    with tarfile.open(archive_path, "r|*") as archive:
        for member in archive:
            source = member.name.removeprefix("./")
            if source not in expected:
                continue
            if not member.isfile() or not 0 < member.size <= 32 * 1024 * 1024:
                raise ValueError(f"Invalid image member {source}")
            path = root / expected.pop(source)
            with archive.extractfile(member) as stream, path.open("xb") as out:
                shutil.copyfileobj(stream, out)
            with Image.open(path) as img:
                if img.format != "JPEG":
                    raise ValueError(f"Invalid image format in {source}")
                img.verify()
    if expected:
        raise ValueError(f"Archive is missing {len(expected)} annotated photos")


def _obtain(root, filename, download):
    path = root / filename
    if not path.exists() and download:
        url = f"https://drive.usercontent.google.com/download?id={FILE_IDS[filename]}&export=download&confirm=t"
        with TemporaryDirectory(dir=root) as temp:
            new = Path(temp) / filename
            with urlopen(url, timeout=60) as stream, new.open("xb") as out:
                shutil.copyfileobj(stream, out)
            if sha256(new) != DIGESTS[filename]:
                raise ValueError(f"Download failed the checksum for {filename}")
            try:
                path.hardlink_to(new)
            except FileExistsError:
                pass
    if sha256(path) != DIGESTS[filename]:
        raise ValueError(f"Checksum mismatch for {filename}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/local/relations"))
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing pinned source archives"
    )
    args = parser.parse_args(argv)
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.jsonl"
    if manifest.exists() or (root / "images").exists():
        raise FileExistsError(
            "Choose a fresh benchmark directory or reuse its existing manifest."
        )
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda file: _obtain(root, file, args.download), DIGESTS))
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        (stage / "images").mkdir()
        published = []
        for subset, groups in GROUP_COUNTS.items():
            name = subset.lower()
            raw = json.loads((root / f"{name}.json").read_text())
            rows = annotations(subset, raw)
            if len(rows) != 4 * groups:
                raise ValueError(f"Expected {groups} controlled groups in {subset}")
            extract(root / f"{name}.tar.gz", raw, rows, stage)
            published.extend(rows)
        with (stage / "manifest.jsonl").open("x") as target:
            for row in sorted(published, key=lambda r: r["image_id"]):
                target.write(json.dumps(row, sort_keys=True) + "\n")
        (stage / "images").rename(root / "images")
        manifest.hardlink_to(stage / "manifest.jsonl")
    print(f"{len(published)} photographed relations, manifest at {manifest}")


if __name__ == "__main__":
    main()
