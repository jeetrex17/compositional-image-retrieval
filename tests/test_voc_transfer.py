import json
from zipfile import ZipFile

import pytest

from cir.voc_transfer import create_protocol, read_photo, select_diverse


def photo(xml, image_id=1, flickr=123, objects=()):
    node = """<annotation><filename>{:06}.jpg</filename><source><flickrid>{}</flickrid></source>
    <size><width>100</width><height>100</height></size>{}</annotation>"""
    obj = """<object><name>{}</name><difficult>{}</difficult><bndbox><xmin>{}</xmin>
    <xmax>{}</xmax><ymin>1</ymin><ymax>{}</ymax></bndbox></object>"""
    xml.write_text(
        node.format(image_id, flickr, "".join(obj.format(*row) for row in objects))
    )


def test_read_half_open_map_difficult_and_area(tmp_path):
    xml = tmp_path / "000001.xml"
    photo(
        xml,
        objects=[
            ("motorbike", 0, 1, 5, 10),
            ("cat", 0, 1, 1, 10),
            ("chair", 1, 1, 20, 30),
        ],
    )
    assert read_photo(xml, 1) == (123, [("motorcycle", 0.025, 0.05)])
    with pytest.raises(ValueError):
        read_photo(xml, 93)
    photo(xml, flickr="NULL", objects=[("unknown", 0, 1, 30, 40)])
    with pytest.raises(ValueError):
        read_photo(xml)
    photo(xml, flickr="NULL")
    assert read_photo(xml) == (None, [])


def test_panel_prefers_new_nouns_and_keeps_sparse_axis_explicit():
    p = list(range(19))
    pool = {
        ("cat", "chair", "cow", "horizontal"): (p, p[:8]),
        ("cow", "chair", "cat", "horizontal"): (p, p[:7]),
        ("dog", "person", "dog", "horizontal"): (p[:3], p[:2]),
        ("car", "cow", "bus", "vertical"): (p[:7], p[:1]),
    }
    got = select_diverse(pool)
    assert [r["key"][0] for r in got] == ["cat", "dog", "cow"]
    assert select_diverse({}) == []


def test_protocol_source_overlap_and_numeric_ids(tmp_path, monkeypatch):
    root = tmp_path / "VOC2007"
    xmls = root / "Annotations"
    xmls.mkdir(parents=True)
    split = root / "ImageSets" / "Main"
    split.mkdir(parents=True)
    (split / "test.txt").write_text("000001\n000002\n")
    for i in (1, 2):
        photo(xmls / f"{i:06}.xml", i, i * 100, [("person", 0, 1, 50, 50)])
    monkeypatch.setattr(
        "cir.voc_transfer.coco_sources",
        lambda _: ({"train": {100}, "val": {300}}, {"train": 1, "val": 1}),
    )
    report = create_protocol(root, tmp_path / "archive", expected_count=2)
    assert report["gallery_ids"] == [2]
    assert report["validation_images"] == 1
    assert report["source_audit"]["excluded_matches"] == [
        {"voc_id": 1, "flickr_id": 100, "coco_split": "train"}
    ]
    assert report["queries"] == []


def test_coco_photo_url_parsing(tmp_path):
    from cir.voc_transfer import coco_sources

    pytest.importorskip("ijson")
    arc = tmp_path / "annotations.zip"
    with ZipFile(arc, "w") as z:
        for split in ("train", "val"):
            z.writestr(
                f"annotations/instances_{split}2017.json",
                json.dumps(
                    {
                        "images": [
                            {
                                "flickr_url": "https://farm42.staticflickr.com/7/123_abc.jpg"
                            },
                            {"flickr_url": ""},
                        ]
                    }
                ),
            )
    sources, counts = coco_sources(arc)
    assert sources == {"train": {123}, "val": {123}}
    assert counts == {"train": 2, "val": 2}


def test_transport_retains_unsupported_original_queries_and_order():
    from cir.voc_transfer import transport_rows

    original = [
        {"key": ["pizza", "person", "chair", "horizontal"]},
        {"key": ["chair", "person", "chair", "vertical"]},
    ]
    judgments = {tuple(original[1]["key"]): ([6, 2], [4])}
    rows = transport_rows(original, judgments)
    assert [row["key"] for row in rows] == [q["key"] for q in original]
    assert rows[0]["positive"] == rows[0]["foil"] == []
    assert rows[1]["positive"] == [2, 6]
    assert rows[1]["foil"] == [4]


def test_transport_cli_keeps_gallery_hash_and_all_queries(tmp_path, monkeypatch):
    import sys

    from cir.scene_eval import id_digest
    from cir import voc_transfer

    root = tmp_path / "VOC"
    xmls = root / "Annotations"
    xmls.mkdir(parents=True)
    photo(
        xmls / "000001.xml",
        1,
        543,
        [("car", 0, 1, 20, 20), ("person", 0, 30, 50, 20), ("car", 0, 65, 80, 20)],
    )
    frozen = tmp_path / "frozen.json"
    frozen.write_text(
        json.dumps({"gallery_ids": [1], "validation_id_sha256": id_digest([1])})
    )
    original = tmp_path / "original.json"
    original.write_text(
        json.dumps({"queries": [{"key": ["car", "person", "car", "horizontal"]}]})
    )
    output = tmp_path / "transport.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "freeze",
            "--voc",
            str(root),
            "--transport-from",
            str(frozen),
            "--original-queries",
            str(original),
            "--output",
            str(output),
        ],
    )
    voc_transfer.main()
    result = json.loads(output.read_text())
    assert result["gallery_ids"] == [1]
    assert result["queries"] == [
        {"key": ["car", "person", "car", "horizontal"], "positive": [1], "foil": []}
    ]
    assert result["one_positive_one_foil"] == result["five_positive_three_foil"] == 0
