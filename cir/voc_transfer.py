"""Freeze retrieval judgments from PASCAL VOC2007 detection test annotations.

Acquire the official test data using TorchVision's checksum-verified downloader:
    from torchvision.datasets import VOCDetection
    VOCDetection("data/local/transfer-study", year="2007", image_set="test", download=True)

With the verified COCO train/validation annotation ZIP installed in its usual
project location, run both commands on fresh output paths:
    python -m cir.voc_transfer --output /tmp/voc-protocol.json
    python -m cir.voc_transfer --transport-from /tmp/voc-protocol.json --output /tmp/voc-transport.json
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import NamedTuple
import re
from xml.etree import ElementTree

from .scene_eval import id_digest, judge, records


VOC_NAMES = {
    "aeroplane": "airplane",
    "bicycle": "bicycle",
    "bird": "bird",
    "boat": "boat",
    "bottle": "bottle",
    "bus": "bus",
    "car": "car",
    "cat": "cat",
    "chair": "chair",
    "cow": "cow",
    "diningtable": "dining table",
    "dog": "dog",
    "horse": "horse",
    "motorbike": "motorcycle",
    "person": "person",
    "pottedplant": "potted plant",
    "sheep": "sheep",
    "sofa": "couch",
    "train": "train",
    "tvmonitor": "tv",
}
DESIGN = (
    Path(__file__).resolve().parents[1] / "reports/results/transfer/voc-design.json"
)
SOURCE = "https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar"
ARCHIVE_MD5 = "b6e924de25625d8de591ea690078ad9f"


class AnnotationBox(NamedTuple):
    label: str
    box: tuple[float, float, float, float]
    center: tuple[float, float]


def read_regions(xml_path, expected_id=None):
    """Return Flickr *photo* ID and eligible normalized boxes with original centers."""
    root = ElementTree.parse(xml_path).getroot()
    if expected_id is not None and root.findtext("filename") != f"{expected_id:06}.jpg":
        raise ValueError(f"Annotation filename does not match manifest: {xml_path}")
    width, height = (int(root.findtext(f"size/{key}")) for key in ("width", "height"))
    if min(width, height) <= 0:
        raise ValueError(f"Invalid dimensions in {xml_path}")
    flickr = (root.findtext("source/flickrid") or "").strip()
    boxes = []
    for item in root.findall("object"):
        voc = item.findtext("name")
        if voc not in VOC_NAMES:
            raise ValueError(f"Unexpected VOC object class {voc!r}")
        if int(item.findtext("difficult", "0")):
            continue
        x0, y0, x1, y1 = (
            int(item.findtext(f"bndbox/{key}"))
            for key in ("xmin", "ymin", "xmax", "ymax")
        )
        x0, y0 = x0 - 1, y0 - 1
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"Invalid box geometry in {xml_path}")
        if (x1 - x0) * (y1 - y0) >= 0.005 * width * height:
            boxes.append(
                AnnotationBox(
                    VOC_NAMES[voc],
                    (x0 / width, y0 / height, x1 / width, y1 / height),
                    ((x0 + x1) / (2 * width), (y0 + y1) / (2 * height)),
                )
            )
    return int(flickr) if flickr.isdecimal() and int(flickr) > 0 else None, boxes


def read_photo(xml_path, expected_id=None):
    flickr, boxes = read_regions(xml_path, expected_id)
    return flickr, [(box.label, *box.center) for box in boxes]


def coco_sources(annotations):
    """Read source photo identities from both COCO splits, recording missing-ID coverage."""
    sources, counts = {}, {}
    for split in ("train", "val"):
        ids, count = set(), 0
        with records(annotations, split, "images") as rows:
            for image in rows:
                count += 1
                match = re.search(
                    r"/(\d+)_[^/]+\.[a-z]+$", image.get("flickr_url", ""), re.I
                )
                if match:
                    ids.add(int(match[1]))
        sources[split], counts[split] = ids, count
    return sources, counts


def select_diverse(judgments):
    """Select by annotation coverage only, with the explicit lexical tie rule in voc-design."""
    rows = []
    for axis in ("horizontal", "vertical"):
        candidates = [
            key
            for key, (p, f) in judgments.items()
            if key[-1] == axis and min(len(p), len(f)) >= 2
        ]
        seen, families = set(), set()
        for _ in range(min(12, len(candidates))):

            def priority(key):
                p, f = judgments[key]
                unseen = len(set(key[:3]).difference(seen))
                family = tuple(sorted(key[:3]))
                return -unseen, family in families, -min(len(p), len(f)), -len(p), key

            key = min(candidates, key=priority)
            p, f = judgments[key]
            rows.append({"key": list(key), "positive": sorted(p), "foil": sorted(f)})
            candidates.remove(key)
            seen.update(key[:3])
            families.add(tuple(sorted(key[:3])))
    return rows


def create_protocol(root, annotations, expected_count=4952):
    entries = (root / "ImageSets/Main/test.txt").read_text().splitlines()
    if (
        len(set(entries)) != expected_count
        or len(entries) != expected_count
        or any(not re.fullmatch(r"[0-9]{6}", name) for name in entries)
    ):
        raise ValueError("Unexpected PASCAL VOC 2007 test manifest")
    sources, coco_counts = coco_sources(annotations)
    photos, exclusions = {}, []
    missing, identified = 0, set()
    for name in sorted(entries):
        flickr, objects = read_photo(root / "Annotations" / (name + ".xml"), int(name))
        if flickr is None:
            missing += 1
        else:
            identified.add(flickr)
        overlap = [split for split, ids in sources.items() if flickr in ids]
        if overlap:
            exclusions.append(
                {
                    "voc_id": int(name),
                    "flickr_id": flickr,
                    "coco_split": ",".join(overlap),
                }
            )
        else:
            photos[int(name)] = objects

    candidates = judge(photos)
    rows = select_diverse(candidates)
    axes = Counter(
        k[-1] for k, (p, f) in candidates.items() if min(len(p), len(f)) >= 2
    )
    return {
        "policy": json.loads(DESIGN.read_text()),
        "policy_sha256": hashlib.sha256(DESIGN.read_bytes()).hexdigest(),
        "official_source": SOURCE,
        "archive_md5": ARCHIVE_MD5,
        "voc_to_coco": VOC_NAMES,
        "source_audit": {
            "official_test_images": len(entries),
            "missing_voc_flickr_id": missing,
            "unique_reported_voc_flickr_ids": len(identified),
            "coco_images_checked": coco_counts,
            "unique_reported_coco_flickr_ids": {
                s: len(ids) for s, ids in sources.items()
            },
            "excluded_matches": exclusions,
        },
        "eligible_query_counts_by_axis": dict(axes),
        "five_positive_three_foil_selected": sum(
            len(q["positive"]) >= 5 and len(q["foil"]) >= 3 for q in rows
        ),
        "validation_images": len(photos),
        "validation_id_sha256": id_digest(photos),
        "gallery_ids": sorted(photos),
        "queries": rows,
    }


def transport_rows(original, judgments):
    """Retain each source query, including those whose foil AUC is undefined."""
    rows = []
    for query in original:
        positive, foil = judgments.get(tuple(query["key"]), ([], []))
        rows.append(
            {"key": query["key"], "positive": sorted(positive), "foil": sorted(foil)}
        )
    return rows


def create_transport(root, frozen, original):
    cohort = json.loads(frozen.read_text())
    source_panel = json.loads(original.read_text())["queries"]
    ids = cohort["gallery_ids"]
    if id_digest(ids) != cohort["validation_id_sha256"]:
        raise ValueError("Frozen VOC gallery does not match its checksum")
    photos = {i: read_photo(root / "Annotations" / f"{i:06}.xml", i)[1] for i in ids}
    keys = {tuple(row["key"]) for row in source_panel}
    rows = transport_rows(source_panel, judge(photos, only=keys))
    design = DESIGN.with_name("voc-transport-design.json")
    return {
        "policy": json.loads(design.read_text()),
        "policy_sha256": hashlib.sha256(design.read_bytes()).hexdigest(),
        "source_query_protocol_sha256": hashlib.sha256(
            original.read_bytes()
        ).hexdigest(),
        "voc_protocol_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
        "gallery_ids": ids,
        "validation_images": len(ids),
        "validation_id_sha256": id_digest(ids),
        "queries": rows,
        "one_positive_one_foil": sum(bool(q["positive"] and q["foil"]) for q in rows),
        "five_positive_three_foil": sum(
            len(q["positive"]) >= 5 and len(q["foil"]) >= 3 for q in rows
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--voc", type=Path, default=Path("data/local/transfer-study/VOCdevkit/VOC2007")
    )
    p.add_argument(
        "--coco-annotations",
        type=Path,
        default=Path("data/local/coco/downloads/annotations_trainval2017.zip"),
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--transport-from",
        type=Path,
        help="Frozen primary VOC cohort for the unchanged COCO-query diagnostic",
    )
    p.add_argument(
        "--original-queries",
        type=Path,
        default=Path("reports/results/scenes/real-protocol.json"),
    )
    args = p.parse_args()
    protocol = (
        create_protocol(args.voc, args.coco_annotations)
        if args.transport_from is None
        else create_transport(args.voc, args.transport_from, args.original_queries)
    )
    with args.output.open("x") as stream:
        json.dump(protocol, stream, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            {
                "photos": protocol["validation_images"],
                "queries": len(protocol["queries"]),
            }
        )
    )


if __name__ == "__main__":
    main()
