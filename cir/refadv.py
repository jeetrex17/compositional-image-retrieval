"""Build the frozen OpenImages subset of Ref-Adv-s from its official public release."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.error import HTTPError
from urllib.request import urlopen

from PIL import Image, ImageChops, ImageStat

SOURCE = "415d6ba3c0fd0bc084bb757f1040cdfe9388d0880efac2fa18548af8eaa8456a"
REVISION = "e7a53e352b5885b8228fc6afa8645ab78e76d5f1"
S3 = "https://open-images-dataset.s3.amazonaws.com"
BASE = Path("data/local/frontier")
PUBLIC = Path("reports/results/frontier")


def hash_order(prefix, value):
    return sha256(f"refadv-cross-{prefix}-v1:{value}".encode()).digest()


def pixel_key(image):
    return sha256(
        f"{image.width}x{image.height}:".encode() + image.convert("RGB").tobytes()
    ).hexdigest()


def normalized_box(row):
    w, h = row["width"], row["height"]
    x1, y1, x2, y2 = row["solution"]
    if not (w > 0 and h > 0 and 0 <= x1 < x2 <= w + 1e-8 and 0 <= y1 < y2 <= h + 1e-8):
        raise ValueError(f"Invalid target in row {row.get('row_idx')}")
    return [x1 / w, y1 / h, min(1.0, x2 / w), min(1.0, y2 / h)]


def select(rows, prior, limit):
    groups = defaultdict(list)
    for row in rows:
        if row["image_source"] == "openimages":
            groups[row["file_name"]].append(row)
    used = set()
    picked = []
    stats = Counter(
        openimages_photos=len(groups), openimages_rows=sum(map(len, groups.values()))
    )
    for name in sorted(groups, key=lambda x: hash_order("photo", x)):
        row = min(groups[name], key=lambda r: hash_order("expression", r["row_idx"]))
        with Image.open(BytesIO(row["image"]["bytes"])) as im:
            if im.size != (row["width"], row["height"]):
                raise ValueError(f"Released pixels disagree with metadata in {name}")
            key = pixel_key(im)
        if key in prior:
            stats["excluded_by_prior_rgb"] += 1
        elif key in used:
            stats["duplicate_rgb"] += 1
        else:
            normalized_box(row)
            used.add(key)
            picked.append(row)
        if len(picked) == limit:
            break
    return sorted(picked, key=lambda r: r["row_idx"]), stats


def original(row, out):
    name = row["file_name"]
    if not re.fullmatch(r"[0-9a-f]{16}\.jpg", name):
        raise ValueError(f"Invalid OpenImages ID {name}")
    cache = out / "originals" / name
    split_file = cache.with_suffix(".split")
    if not cache.exists() or not split_file.exists():
        for split in ("train", "validation", "test"):
            try:
                with urlopen(f"{S3}/{split}/{name}", timeout=30) as response:
                    cache.write_bytes(response.read())
                split_file.write_text(split)
                break
            except HTTPError as e:
                if e.code != 404:
                    raise
        else:
            raise ValueError(f"No official original for {name}")
    raw = cache.read_bytes()
    with (
        Image.open(BytesIO(raw)) as im,
        Image.open(BytesIO(row["image"]["bytes"])) as released,
    ):
        if im.size != released.size:
            raise ValueError(
                f"Original dimensions disagree for {name}: {im.size} != {released.size}"
            )
        difference = ImageChops.difference(im.convert("RGB"), released.convert("RGB"))
        mae = sum(ImageStat.Stat(difference).mean) / 3
        return raw, pixel_key(im), mae, split_file.read_text()


def build(source, out, prior_images, report, limit=128):
    import pyarrow.parquet as pq

    if sha256(source.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Unexpected Ref-Adv-s Parquet digest")
    rows = pq.read_table(source).to_pylist()
    prior = set()
    for path in sorted(prior_images.glob("*.jpg")):
        with Image.open(path) as im:
            prior.add(pixel_key(im))
    if len(prior) < 256:
        raise ValueError(
            "Expected both 128-photo RefCOCOg panels in the comparison directory"
        )
    selected, stats = select(rows, prior, limit)
    for dirname in ["images", "originals"]:
        (out / dirname).mkdir(parents=True, exist_ok=True)
    public, private = [], []
    seen = set()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row, (raw, key, mae, split) in zip(
            selected, pool.map(lambda r: original(r, out), selected), strict=True
        ):
            if key in seen or key in prior:
                raise ValueError("Decoded original photo overlaps another panel photo")
            seen.add(key)
            i = row["row_idx"]
            image = f"images/{i:012d}.jpg"
            destination = out / image
            if destination.exists():
                if destination.read_bytes() != raw:
                    raise ValueError(
                        f"Existing photo differs from OpenImages source: {image}"
                    )
            else:
                destination.write_bytes(raw)
            entry = dict(
                image_id=i,
                sent_id=i,
                file_name=row["file_name"],
                human_authored=row["human_authored"],
            )
            public.append(
                dict(
                    **entry,
                    split=split,
                    rgb_sha256=key,
                    jpeg_sha256=sha256(raw).hexdigest(),
                    released_rgb_mae=mae,
                )
            )
            private.append(
                dict(
                    **entry,
                    text=row["normal_caption"],
                    target_box=normalized_box(row),
                    image=image,
                )
            )
    metadata = dict(
        source_sha256=SOURCE,
        revision=REVISION,
        total_rows=len(rows),
        prior_unique_rgb=len(prior),
        selection=dict(stats),
        gallery=len(private),
        human_authored=sum(r["human_authored"] for r in private),
        policy_sha256=sha256(
            (report.parent / "refadv-policy.json").read_bytes()
        ).hexdigest(),
        photos=public,
    )
    for path, obj in [(out / "panel.json", private), (report, metadata)]:
        path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=BASE / "refadv/verified.parquet")
    p.add_argument("--out", type=Path, default=BASE / "refadv")
    p.add_argument("--prior-images", type=Path, default=BASE / "images")
    p.add_argument("--report", type=Path, default=PUBLIC / "refadv-panel.json")
    a = p.parse_args()
    build(a.source, a.out, a.prior_images, a.report)


if __name__ == "__main__":
    main()
