"""Freeze a source-screened RefCOCOg UMD test panel against original COCO labels."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq

from .scene_eval import records
from .voc_transfer import read_regions
from .witness_rerank import _sources

SOURCE = "https://huggingface.co/datasets/jxu124/refcocog/resolve/55319436ad54b9480cefda6b9d64397de92456dd/data/test-00000-of-00001-2316f36b19cd7f72.parquet"
EXPECTED = "215148d42089524ac6225f6ce3aa1d18dca16c3e2abb845ca6e070675bc90c5e"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def order(kind, identifier):
    return hashlib.sha256(f"refcocog-frontier-1:{kind}:{identifier}".encode()).digest()


def choose(rows, sources, limit=128):
    groups = defaultdict(list)
    for row in rows:
        groups[row["image_id"]].append(row)
    seen, selected = set(), []
    for image in sorted(groups, key=lambda value: order("image", value)):
        if sources[image] in seen:
            continue
        seen.add(sources[image])
        selected.append(
            min(groups[image], key=lambda r: order("sentence", r["sent_id"]))
        )
        if len(selected) == limit:
            break
    return sorted(selected, key=lambda r: r["image_id"])


def make_rows(refs, annotations, sizes, categories, eligible):
    rows = []
    for ref in refs:
        i = ref["image_id"]
        if i not in eligible:
            continue
        ann = annotations[ref["ann_id"]]
        if (ref["split"], ann["image_id"], ann["category_id"]) != (
            "test",
            i,
            ref["category_id"],
        ):
            raise ValueError("Inconsistent reference/annotation identity")
        x, y, w, h = ann["bbox"]
        if ann["iscrowd"] or min(w, h) <= 0:
            continue
        width, height = sizes[i]
        box = [
            max(0.0, x / width),
            max(0.0, y / height),
            min(1.0, (x + w) / width),
            min(1.0, (y + h) / height),
        ]
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        for sent in ref["sentences"]:
            if sent["raw"].strip():
                rows.append(
                    dict(
                        image_id=i,
                        source_id=ref.get("source_id"),
                        ann_id=ann["id"],
                        ref_id=ref["ref_id"],
                        sent_id=sent["sent_id"],
                        text=sent["raw"],
                        target_box=box,
                        category_id=ann["category_id"],
                        category=categories[ann["category_id"]],
                        image=f"images/{i:012d}.jpg",
                    )
                )
    return rows


def build(source, coco, voc, model, private, public):
    if digest(source) != EXPECTED:
        raise ValueError("Dataset hash differs from frozen test file")
    refs = pq.read_table(source).to_pylist()
    train = dict(_sources(coco, "train"))
    val = {f for _, f in _sources(coco, "val") if f}
    vtest = {
        read_regions(p, int(p.stem))[0] for p in (voc / "Annotations").glob("*.xml")
    }
    trained = set(json.loads(model.read_text())["selected_image_ids"])
    banned = val | vtest | {train[i] for i in trained}
    ids = {r["image_id"] for r in refs}
    eligible = {i for i in ids if train.get(i) and train[i] not in banned}
    anns = {r["ann_id"] for r in refs if r["image_id"] in eligible}
    with records(coco, "train", "annotations") as rr:
        ann = {r["id"]: r for r in rr if r["id"] in anns}
    with records(coco, "train", "images") as rr:
        sizes = {r["id"]: (r["width"], r["height"]) for r in rr if r["id"] in eligible}
    with records(coco, "train", "categories") as rr:
        cats = {r["id"]: r["name"] for r in rr}
    for ref in refs:
        if ref["image_id"] in eligible:
            raw = json.loads(ref["raw_anns"])
            if raw["bbox"] != ann[ref["ann_id"]]["bbox"]:
                raise ValueError("2014/2017 target box disagreement")
    all_rows = make_rows(
        [dict(r, source_id=train.get(r["image_id"])) for r in refs],
        ann,
        sizes,
        cats,
        eligible,
    )
    chosen = choose(all_rows, train)
    private.mkdir(parents=True, exist_ok=True)
    public.mkdir(parents=True, exist_ok=True)
    for name, rows in [("eligible", all_rows), ("panel", chosen)]:
        (private / (name + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
    summary = dict(
        dataset="RefCOCOg UMD test",
        source=SOURCE,
        source_sha256=EXPECTED,
        source_references=len(refs),
        source_images=len(ids),
        source_expressions=sum(len(r["sentences"]) for r in refs),
        eligible_images=len(set(r["image_id"] for r in all_rows)),
        eligible_expressions=len(all_rows),
        known_selector_train_images=len(trained),
        panel_size=len(chosen),
        prior_gallery_exposure="These COCO train images may have been ranked as candidates in the previous 123,287-image gallery and used to pretrain models; only selector fit-source overlap and COCO val/VOC sources were screened.",
        manifest_sha256=digest(private / "panel.json"),
        policy_sha256=digest(public / "refcocog-panel-policy.json"),
        rows=[
            {
                k: r[k]
                for k in (
                    "image_id",
                    "source_id",
                    "ref_id",
                    "sent_id",
                    "ann_id",
                    "category_id",
                )
            }
            for r in chosen
        ],
    )
    (public / "refcocog-panel.json").write_text(json.dumps(summary, indent=2) + "\n")


def extract(panel, archive, output):
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as photos:
        for row in json.loads(panel.read_text()):
            name = f"{int(row['image_id']):012d}.jpg"
            (output / name).write_bytes(photos.read("train2017/" + name))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, default=Path("data/local/frontier/refcocog-test.parquet")
    )
    p.add_argument(
        "--coco",
        type=Path,
        default=Path("data/local/coco/downloads/annotations_trainval2017.zip"),
    )
    p.add_argument(
        "--voc", type=Path, default=Path("data/local/transfer-study/VOCdevkit/VOC2007")
    )
    p.add_argument(
        "--model",
        type=Path,
        default=Path("reports/results/transfer/witness-rerank-model.json"),
    )
    p.add_argument("--private", type=Path, default=Path("data/local/frontier"))
    p.add_argument("--public", type=Path, default=Path("reports/results/frontier"))
    p.add_argument(
        "--originals", type=Path, help="Optional official COCO train2017 JPEG archive"
    )
    a = p.parse_args()
    build(a.source, a.coco, a.voc, a.model, a.private, a.public)
    if a.originals:
        extract(a.private / "panel.json", a.originals, a.private / "images")


if __name__ == "__main__":
    main()
