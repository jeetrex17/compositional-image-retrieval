"""Audit the deployed scene grammar on the original Flickr30k Entities release.

Place annotations.zip, train.txt, val.txt, test.txt, and UNRELATED_CAPTIONS from
the authors' commit recorded in language-protocol.json in one private directory.
Use the expanded scene index for its label list. To reproduce the two outputs:

    python -m cir.scene_language_audit --source data/local/transfer-study/language \
        --output-dir data/local/transfer-study/language-reproduction

The original release's bracketed entity strings and unmodified XML coordinates
are the inputs. Offsets are retained in the same (one-based) source frame.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import ZipFile

from cir.scene_web import parse_scene_query

ENTITY = re.compile(r"\[/EN#(\d+)/[^\s\]]+\s+([^\]]+)\]")
DIRECTION = re.compile(r"\b(?:(?:left|right)\s+of|above|below)\b", re.I)
BETWEEN = re.compile(r"\bbetween\b", re.I)
SAME = re.compile(r"\b(?:the|that)\s+same\b", re.I)
CONNECTOR = (
    r"is|are|was|were|be|being|stands|stand|standing|sits|sit|sitting|"
    r"lies|lie|lying|placed|positioned|located|directly|horizontally|in"
)
ROLES = re.compile(
    rf"@(\d+)@\s+(?:(?:{CONNECTOR})\s+)*between\s+@(\d+)@"
    r"(?:\s+and\s+@(\d+)@)?",
    re.I,
)
SPLITS = ("train", "val", "test")
METRICS = (
    "captions",
    "known_unrelated",
    "between",
    "two_directions",
    "two_directions_and_same",
    "verbatim_grammar",
    "source_role_pattern",
    "unambiguous_three_boxes",
    "horizontal_between",
    "horizontal_between_5pct",
)


def annotate_sentence(marked):
    """Decode authors' bracketed spans and extract a unique prespecified role tuple."""
    entities = [(m[1], m[2]) for m in ENTITY.finditer(marked)]
    ordinals = iter(range(len(entities)))
    skeleton = ENTITY.sub(lambda _: f"@{next(ordinals)}@", marked)
    text = " ".join(ENTITY.sub(lambda m: m[2], marked).split())
    if "[/EN#" in text:
        raise ValueError("Unparsed source entity markup")
    candidates = set()
    for match in ROLES.finditer(skeleton):
        subject, first, second = match.groups()
        target, anchor = entities[int(subject)][0], entities[int(first)]
        if second is None:
            if not re.search(r"\b(?:two|2)\b", anchor[1], re.I):
                continue
            other_id = anchor[0]
        else:
            other_id = entities[int(second)][0]
            if other_id == anchor[0]:
                continue
        ids = (target, anchor[0], other_id)
        if "0" not in ids and target not in ids[1:]:
            candidates.add(ids)
    return text, next(iter(candidates)) if len(candidates) == 1 else None


def xml_boxes(data):
    annotation = ElementTree.fromstring(data)
    width = int(annotation.findtext("size/width"))
    if width <= 0:
        raise ValueError("Invalid source width")
    mapping = defaultdict(list)
    for obj in annotation.findall("object"):
        box = obj.find("bndbox")
        if box is None:
            continue
        coords = tuple(int(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        for name in obj.findall("name"):
            mapping[name.text].append(coords)
    return width, mapping


def source_geometry(roles, width, mapping):
    target, anchor1, anchor2 = roles
    target_boxes = mapping.get(target, ())
    left, right = mapping.get(anchor1, ()), mapping.get(anchor2, ())
    if len(target_boxes) != 1:
        return None
    if anchor1 == anchor2:
        if len(left) != 2:
            return None
        anchors = list(left)
    elif len(left) == len(right) == 1:
        anchors = [left[0], right[0]]
    else:
        return None
    boxes = [target_boxes[0], *anchors]
    if len(set(boxes)) != 3:
        return None
    x = [(b[0] + b[2]) / 2 for b in boxes]
    gap = min(x[0] - min(x[1:]), max(x[1:]) - x[0])
    return {
        "width": width,
        "x_centers": x,
        "horizontal": gap > 0,
        "horizontal_5pct": gap >= width * 0.05,
    }


def image_roles(archive, image_id, labels, unrelated):
    counts = Counter()
    rows = []
    coords = None
    for sentence_no, marked in enumerate(
        archive.read(f"Sentences/{image_id}.txt").decode().splitlines(), 1
    ):
        if not marked.strip():
            continue
        text, roles = annotate_sentence(marked)
        matched = len(DIRECTION.findall(text)) >= 2
        flags = {
            "captions": True,
            "known_unrelated": (image_id, sentence_no) in unrelated,
            "between": bool(BETWEEN.search(text)),
            "two_directions": matched,
            "two_directions_and_same": matched and bool(SAME.search(text)),
            "verbatim_grammar": parse_scene_query(text, labels) is not None,
            "source_role_pattern": roles is not None,
        }
        if roles:
            if coords is None:
                coords = xml_boxes(archive.read(f"Annotations/{image_id}.xml"))
            grounding = source_geometry(roles, *coords)
            flags.update(
                {
                    "unambiguous_three_boxes": bool(grounding),
                    "horizontal_between": bool(grounding and grounding["horizontal"]),
                    "horizontal_between_5pct": bool(
                        grounding and grounding["horizontal_5pct"]
                    ),
                }
            )
            rows.append(
                dict(
                    image_id=image_id,
                    sentence_1based=sentence_no,
                    roles=list(roles),
                    source_geometry=grounding,
                )
            )
        counts.update(k for k, active in flags.items() if active)
    return counts, rows


def evaluate(directory, labels):
    split_ids = {s: (directory / f"{s}.txt").read_text().split() for s in SPLITS}
    ids = [i for records in split_ids.values() for i in records]
    if len(set(ids)) != len(ids) or any(not i.isdecimal() for i in ids):
        raise ValueError("Expected distinct numeric source IDs across all splits")
    unrelated = set()
    for line in (directory / "UNRELATED_CAPTIONS").read_text().splitlines():
        if line and not line.startswith("#"):
            image, sentence = line.split()
            unrelated.add((image, int(sentence)))
    by_split, evidence = {}, []
    with ZipFile(directory / "annotations.zip") as archive:
        files = {
            m[10:-4]
            for m in archive.namelist()
            if re.fullmatch(r"Sentences/\d+\.txt", m)
        }
        if set(ids) != files:
            raise ValueError("Split IDs do not match released sentence files")
        for split, split_images in split_ids.items():
            counts = Counter(dict.fromkeys(METRICS, 0))
            photos = Counter(dict.fromkeys(METRICS, 0))
            for image in split_images:
                c, r = image_roles(archive, image, labels, unrelated)
                counts.update(c)
                photos.update(k for k, v in c.items() if v)
                evidence.extend({"split": split, **item} for item in r)
            by_split[split] = {"counts": dict(counts), "images": dict(photos)}
    overall = {
        kind: {k: sum(group[kind][k] for group in by_split.values()) for k in METRICS}
        for kind in ("counts", "images")
    }
    return {"by_split": by_split, "all": overall}, evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--index", type=Path, default=Path("data/local/whole-scenes/expanded.npz")
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("reports/results/transfer/language-protocol.json"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    import numpy as np
    from hashlib import file_digest

    with np.load(args.index, allow_pickle=False) as index:
        labels = set(index["labels"].tolist())
    if len(labels) != 80:
        raise ValueError("Expected expanded gallery's 80 COCO labels")
    rule = json.loads(args.protocol.read_text())
    hashes = {}
    for f in rule["unchanged_sources"]:
        with (args.source / f).open("rb") as stream:
            hashes[f] = file_digest(stream, "sha256").hexdigest()
    summary, evidence = evaluate(args.source, labels)
    result = {
        "source": rule["source_repository"],
        "source_commit": rule["source_commit"],
        "protocol_sha256": sha256(args.protocol.read_bytes()).hexdigest(),
        "input_sha256": hashes,
        "indexed_categories": sorted(labels),
        **summary,
        "interpretation": "Flickr30k image descriptions, not user search logs. Counts of strings and source box order do not measure ranking. Only IDs and derived geometry are published.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "language-summary.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    (args.output_dir / "language-evidence.json").write_text(
        json.dumps(evidence, indent=2) + "\n"
    )
    print(json.dumps(result["by_split"]["test"], indent=2))


if __name__ == "__main__":
    main()
