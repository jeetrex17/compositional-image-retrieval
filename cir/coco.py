"""Load the local COCO 2017 validation gallery and its caption pairs."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple
from zipfile import ZipFile


class Caption(NamedTuple):
    image_id: int
    text: str


def iter_archive_captions(path, splits=("train", "val")):
    """Read original annotations in archive order, one split at a time."""
    with ZipFile(path) as archive:
        for split in splits:
            with archive.open(f"annotations/captions_{split}2017.json") as stream:
                annotations = json.load(stream)["annotations"]
            for row in annotations:
                yield Caption(row["image_id"], row["caption"])
            del annotations


@dataclass(frozen=True)
class CocoCollection:
    images: Mapping[int, Path]
    captions: tuple[Caption, ...]


def _image_paths(records: list, image_dir: Path) -> dict[int, Path]:
    paths = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each COCO image must be an object")
        image_id = record.get("id")
        if type(image_id) is not int or image_id <= 0 or image_id in paths:
            raise ValueError("COCO images must have unique positive integer IDs")
        name = record.get("file_name")
        if not isinstance(name, str) or Path(name).suffix.lower() not in {
            ".jpg",
            ".jpeg",
        }:
            raise ValueError("COCO image file_name must be a JPEG filename")
        if Path(name).name != name or "\\" in name or "\0" in name:
            raise ValueError(
                "COCO image file_name must be a JPEG filename without directories"
            )
        paths[image_id] = image_dir / name
    if not paths:
        raise ValueError("The COCO gallery is empty")
    return paths


def _captions(
    records: list, all_ids: dict[int, Path], selected: dict[int, Path]
) -> tuple[Caption, ...]:
    captions = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each COCO caption must be an object")
        image_id = record.get("image_id")
        if type(image_id) is not int or image_id not in all_ids:
            raise ValueError("COCO caption refers to an unknown image ID")
        caption = record.get("caption")
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError("COCO captions must contain text")
        if image_id in selected:
            captions.append(Caption(image_id, caption.strip()))
    return tuple(captions)


def load_coco(data_dir: Path, limit: int | None = None) -> CocoCollection:
    """Load an ID-sorted gallery and its captions from the standard COCO layout."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    data_dir = Path(data_dir)
    annotation_file = data_dir / "annotations" / "captions_val2017.json"
    payload = json.loads(annotation_file.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a COCO captions object in {annotation_file}")
    images = payload.get("images")
    annotations = payload.get("annotations")
    if not isinstance(images, list) or not isinstance(annotations, list):
        raise ValueError(
            f"Expected COCO images and annotations arrays in {annotation_file}"
        )

    image_dir = (data_dir / "val2017").resolve()
    paths = _image_paths(images, image_dir)
    selected = {image_id: paths[image_id] for image_id in sorted(paths)[:limit]}
    for path in selected.values():
        if path.resolve().parent != image_dir:
            raise ValueError(f"COCO image resolves outside the gallery: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"COCO image is missing: {path}")
    return CocoCollection(
        MappingProxyType(selected), _captions(annotations, paths, selected)
    )
