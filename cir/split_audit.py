"""Audit evaluation source photos against the BLIP COCO training manifest."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

from .bivlc import METRICS, pair_results

SOURCE_NAME = re.compile(r"(?:COCO_(?:train|val)2014_)?([0-9]{12})\.jpg")
OFFICIAL_MANIFEST_MD5 = "aa31ac474cf6250ebb81d18348a07ed8"


def image_id(filename):
    """Parse the original COCO filename, excluding synthetic edited filenames."""
    match = (
        SOURCE_NAME.fullmatch(Path(filename).name)
        if isinstance(filename, str)
        else None
    )
    if not match:
        raise ValueError(f"Invalid original COCO filename: {filename!r}")
    return int(match[1])


def json_lines(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def read_manifest(path):
    with path.open("rb") as stream:
        md5 = hashlib.file_digest(stream, "md5").hexdigest()
        stream.seek(0)
        rows = json.load(stream)
    ids = {image_id(row["image"]) for row in rows}
    if not ids:
        raise ValueError("Training manifest is empty.")
    return ids, dict(
        rows=len(rows),
        unique_images=len(ids),
        md5=md5,
        matches_official_manifest=(md5 == OFFICIAL_MANIFEST_MD5),
    )


def source_counts(ids, train):
    counts = Counter(ids)
    overlap = counts.keys() & train
    seen_rows = sum(counts[i] for i in overlap)
    return {
        "total": {"rows": counts.total(), "source_images": len(counts)},
        "in_manifest": {"rows": seen_rows, "source_images": len(overlap)},
        "absent_from_manifest": {
            "rows": counts.total() - seen_rows,
            "source_images": len(counts) - len(overlap),
        },
    }


def paired_counts(trials, train):
    """Raw counts by target source membership. Each trial contributes one paired decision."""
    bins = {"in_manifest": [], "absent_from_manifest": []}
    for target, tinyclip, blip in trials:
        label = "in_manifest" if target in train else "absent_from_manifest"
        bins[label].append((target, tinyclip, blip))
    if not any(bins.values()):
        raise ValueError("Supplied trial file is empty.")
    output = {}
    for label, rows in bins.items():
        hit = Counter((tinyclip, blip) for _, tinyclip, blip in rows)
        both, neither = hit[True, True], hit[False, False]
        gain, loss = hit[False, True], hit[True, False]
        output[label] = dict(
            rows=len(rows),
            source_images=len({row[0] for row in rows}),
            tinyclip_hits=both + loss,
            blip_hits=both + gain,
            both=both,
            neither=neither,
            tinyclip_only=loss,
            blip_only=gain,
        )
    return output


def panel_trials(path, full):
    seen = set()
    for row in json_lines(path):
        index = row["row_index"]
        target = image_id(row["source_image"])
        if index in seen or full.get(index) != target:
            raise ValueError(
                "Panel row index or source disagrees with the full BiVLC run."
            )
        seen.add(index)

        def t2i(model):
            matrix = np.asarray(row[model]["scores"], dtype=float)
            flags = pair_results(matrix[None, ...])[0]
            return bool(flags[METRICS.index("text_to_image")])

        yield target, t2i("tinyclip"), t2i("blip")


def shortlist_trials(path, gallery):
    seen = set()
    for row in json_lines(path):
        target = row["image_id"]
        if target in seen or target not in gallery:
            raise ValueError(
                "Shortlist target is duplicated or missing from the gallery."
            )
        seen.add(target)
        baseline, reranked = row["baseline_rank"], row["reranked_rank"]
        if (baseline is None) != (reranked is None) or any(
            type(rank) is not int or not 1 <= rank <= 10
            for rank in (baseline, reranked)
            if rank is not None
        ):
            raise ValueError(
                "Expected paired top-ten ranks or two nulls for a shortlist miss."
            )
        yield target, baseline == 1, reranked == 1


def run(args):
    train, manifest = read_manifest(args.train_manifest)
    with args.gallery.open(encoding="utf-8") as source:
        gallery_rows = json.load(source)["images"]
    gallery = {image_id(row["file_name"]) for row in gallery_rows}
    if len(gallery) != len(gallery_rows) or any(
        row["id"] != image_id(row["file_name"]) for row in gallery_rows
    ):
        raise ValueError(
            "Expected unique COCO gallery image IDs matching their filenames."
        )
    full = {}
    for row in json_lines(args.bivlc):
        if row["row_index"] != len(full):
            raise ValueError("Expected full BiVLC predictions in dataset row order.")
        full[len(full)] = image_id(row["image"])
    if not gallery or not full:
        raise ValueError("Missing gallery or BiVLC source photos.")
    sources = set(full.values())
    result = dict(
        manifest=manifest,
        gallery=source_counts(gallery, train),
        bivlc=source_counts(full.values(), train),
        bivlc_gallery_overlap=dict(
            source_images=len(sources), in_gallery=len(sources & gallery)
        ),
    )
    if args.panel:
        result["panel"] = paired_counts(panel_trials(args.panel, full), train)
    if args.shortlist:
        result["shortlist"] = paired_counts(
            shortlist_trials(args.shortlist, gallery), train
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-manifest",
        required=True,
        type=Path,
        help="BLIP COCO Karpathy train JSON",
    )
    parser.add_argument(
        "--gallery", required=True, type=Path, help="COCO captions_val2017.json"
    )
    parser.add_argument(
        "--bivlc", required=True, type=Path, help="Full BiVLC predictions.jsonl"
    )
    parser.add_argument(
        "--panel", type=Path, help="Balanced BiVLC panel predictions.jsonl"
    )
    parser.add_argument("--shortlist", type=Path, help="COCO shortlist queries.jsonl")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(args), indent=2))
    except (OSError, TypeError, KeyError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
