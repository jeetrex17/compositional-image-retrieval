from cir.refcocog_panel import choose, make_rows
import pytest


def test_choose_is_order_independent_and_deduplicates_sources():
    rows = [dict(image_id=i, sent_id=i * 4 + j) for i in range(6) for j in range(3)]
    sources = {i: i // 2 for i in range(6)}
    found = choose(rows, sources, limit=2)
    assert found == choose(rows[::-1], sources, limit=2)
    assert len({sources[r["image_id"]] for r in found}) == 2


def test_normalized_boxes_and_source_text():
    ref = dict(
        ref_id=2,
        image_id=1,
        category_id=3,
        ann_id=7,
        split="test",
        sentences=[dict(sent_id=4, raw="  small car  ")],
    )
    ann = dict(image_id=1, category_id=3, id=7, iscrowd=0, bbox=[10, 20, 30, 40])
    [r] = make_rows([ref], {7: ann}, {1: (100, 100)}, {3: "car"}, {1})
    assert r["target_box"] == [0.1, 0.2, 0.4, 0.6] and r["text"] == "  small car  "
    assert not make_rows([ref], {7: ann}, {1: (100, 100)}, {3: "car"}, set())
    with pytest.raises(ValueError):
        make_rows(
            [dict(ref, category_id=2)], {7: ann}, {1: (100, 100)}, {3: "car"}, {1}
        )


def test_end_to_end_source_screen_and_evidence_derivation(tmp_path, monkeypatch):
    import json
    from zipfile import ZipFile
    from cir import refcocog_panel as p
    import pyarrow as pa
    import pyarrow.parquet as pq
    import sys

    source = tmp_path / "test.parquet"
    annotation = dict(image_id=1, bbox=[2, 3, 4, 5], id=11, category_id=1, iscrowd=0)
    ref = dict(
        ref_id=22,
        image_id=1,
        category_id=1,
        ann_id=11,
        split="test",
        raw_anns=json.dumps(annotation),
        sentences=[dict(raw="a pear", sent_id=45)],
    )
    pq.write_table(pa.Table.from_pylist([ref]), source)
    model = tmp_path / "model.json"
    model.write_text('{"selected_image_ids":[]}')
    public = tmp_path / "public"
    public.mkdir()
    (public / "refcocog-panel-policy.json").write_text("{}")
    coco = tmp_path / "instances.zip"
    with ZipFile(coco, "w") as out:
        for split, ids in (("train", [1]), ("val", [2])):
            doc = dict(
                images=[
                    dict(
                        id=i, width=10, height=10, flickr_url=f"https://a.org/{i}_a.jpg"
                    )
                    for i in ids
                ],
                categories=[dict(id=1, name="pear")],
                annotations=[annotation] if split == "train" else [],
            )
            out.writestr(f"annotations/instances_{split}2017.json", json.dumps(doc))
    originals = tmp_path / "images.zip"
    with ZipFile(originals, "w") as out:
        out.writestr("train2017/000000000001.jpg", b"test bytes")
    args = [
        "prog",
        "--source",
        str(source),
        "--coco",
        str(coco),
        "--model",
        str(model),
        "--public",
        str(public),
        "--private",
        str(tmp_path / "private"),
        "--voc",
        str(tmp_path),
        "--originals",
        str(originals),
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="hash"):
        p.main()
    monkeypatch.setattr(p, "EXPECTED", p.digest(source))
    p.main()
    summary = json.loads((public / "refcocog-panel.json").read_text())
    assert summary["eligible_images"] == 1 and summary["rows"][0]["sent_id"] == 45
    assert (tmp_path / "private/images/000000000001.jpg").read_bytes() == b"test bytes"


def test_independent_mdetr_verification_uses_multiplicity_and_tokens(
    tmp_path, monkeypatch
):
    import hashlib
    import io
    import json
    import tarfile
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts import verify_refcocog_release as audit

    archive, source = tmp_path / "mdetr.tar.gz", tmp_path / "test.parquet"
    bbox = [0.0, 0.0, 2.0, 2.0]
    released = dict(
        images=[dict(id=0, original_id=42, caption="the cup")],
        annotations=[dict(image_id=0, original_id=3, category_id=2, bbox=bbox)],
    )
    body = json.dumps(released).encode()
    with tarfile.open(archive, "w:gz") as bundle:
        info = tarfile.TarInfo(audit.MEMBER)
        info.size = len(body)
        bundle.addfile(info, io.BytesIO(body))
    row = dict(
        image_id=42,
        ann_id=3,
        category_id=2,
        raw_anns=json.dumps(dict(bbox=bbox)),
        sentences=[dict(raw="The cup!", sent="the cup")] * 2,
    )
    pq.write_table(pa.Table.from_pylist([row]), source)
    monkeypatch.setattr(audit, "MD5", hashlib.md5(archive.read_bytes()).hexdigest())
    monkeypatch.setattr(
        audit, "EXPECTED", hashlib.sha256(source.read_bytes()).hexdigest()
    )
    result = audit.verify(archive, source)
    assert result["mdetr_expressions"] == 1 and result["parquet_expressions"] == 2
    assert result["exact_matches_by_parquet_text_column"] == {"raw": 0, "sent": 1}
    assert result["lexical_matches_by_parquet_text_column"] == {"raw": 1, "sent": 1}
