from cir.witness_audit import match_witness, summarize
from cir.voc_transfer import AnnotationBox


def box(label, left, right):
    return AnnotationBox(label, (left, 0.1, right, 0.9), ((left + right) / 2, 0.5))


def test_roles_need_one_joint_gold_chain_not_just_an_image_level_match():
    chain = [box("dog", 0.05, 0.15), box("person", 0.40, 0.60), box("dog", 0.80, 0.90)]
    key = ["dog", "person", "dog", "horizontal"]
    pred = {name: r.box for name, r in zip("abc", chain, strict=True)}
    assert match_witness(key, pred, chain) == (0, 1, 2)
    assert match_witness(key, {**pred, "c": chain[0].box}, chain) is None
    assert match_witness([*key[:3], "vertical"], pred, chain) is None
    assert match_witness(key, {**pred, "b": (0.0, 0.0, 0.1, 0.1)}, chain) is None


def test_distinct_instances_and_iou_inclusive():
    boxes = [box("a", 0, 0.25), box("b", 0.375, 0.5), box("c", 0.625, 0.875)]
    pred = {"a": (0, 0.1, 0.125, 0.9), "b": boxes[1].box, "c": boxes[2].box}
    assert match_witness(["a", "b", "c", "horizontal"], pred, boxes) == (0, 1, 2)


def test_summary_keeps_missing_ranks_and_undefined_positive_conditional_rates():
    def row(pos, witness, returned):
        return {"counts": {"returned": returned, "positive": pos, "confirmed": witness}}

    report = summarize([row(2, 1, 3), row(0, 0, 10)])
    assert report["counts"] == {
        "queries": 2,
        "slots": 20,
        "returned": 13,
        "positive": 2,
        "confirmed": 1,
        "positive_unconfirmed": 1,
        "nonpositive_returned": 11,
    }
    assert report["pooled"]["witness_p@10"] == 0.05
    assert report["pooled"]["witness_given_positive"] == 0.5
    assert report["macro"]["witness_given_positive"] == 0.5
    assert report["queries_with_positive_return"] == 1


def test_end_to_end_saved_index_report_and_all_slots_decomposition(
    tmp_path, monkeypatch
):
    import json
    import sys

    from cir import witness_alternatives, witness_audit
    from cir.scene_eval import id_digest
    from cir.scene_index import SceneIndex

    voc = tmp_path / "voc"
    xml = voc / "Annotations"
    xml.mkdir(parents=True)
    (xml / "000007.xml").write_text(
        "<annotation><filename>000007.jpg</filename><size><width>100</width><height>100</height></size>"
        + "".join(
            f"<object><name>{name}</name><bndbox><xmin>{x + 1}</xmin><ymin>1</ymin>"
            f"<xmax>{x + 10}</xmax><ymax>20</ymax></bndbox></object>"
            for name, x in (("car", 0), ("dog", 40), ("car", 80))
        )
        + "</annotation>"
    )
    det = [
        {"label": n, "score": 0.9, "box": [x, 0, x + 0.1, 0.2]}
        for n, x in (("car", 0.0), ("dog", 0.4), ("car", 0.8))
    ]
    idx = SceneIndex.build([{"image_id": "000007.jpg", "detections": det}])
    idxfile = tmp_path / "idx.npz"
    idx.save(idxfile)
    protocol = {
        "gallery_ids": [7],
        "validation_images": 1,
        "validation_id_sha256": id_digest([7]),
        "queries": [
            {"key": ["car", "dog", "car", "horizontal"], "positive": [7], "foil": []}
        ],
    }
    protocolfile = tmp_path / "p.json"
    protocolfile.write_text(json.dumps(protocol))
    out = tmp_path / "selected.json"
    alt = tmp_path / "alt.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit",
            "--voc",
            str(voc),
            "--index",
            str(idxfile),
            "--protocol",
            str(protocolfile),
            "--output",
            str(out),
        ],
    )
    witness_audit.main()
    assert json.loads(out.read_text())["overall"]["counts"]["confirmed"] == 1
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "alternatives",
            "--voc",
            str(voc),
            "--index",
            str(idxfile),
            "--selected",
            str(out),
            "--output",
            str(alt),
        ],
    )
    witness_alternatives.main()
    assert json.loads(alt.read_text())["counts"] == {
        "selected_confirmed": 1,
        "alternative_only": 0,
        "no_compatible_retained": 0,
    }


def test_coco_retains_original_centers_and_clips_extents_for_iou(monkeypatch):
    from contextlib import nullcontext
    from cir import witness_audit

    rows = {
        "images": [{"id": 1, "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "person"}],
        "annotations": [
            dict(
                id=1,
                image_id=1,
                category_id=1,
                area=100,
                iscrowd=0,
                bbox=[-5, 10, 20, 10],
            ),
            dict(
                id=2,
                image_id=1,
                category_id=1,
                area=100,
                iscrowd=1,
                bbox=[-5, 10, 20, 10],
            ),
        ],
    }
    monkeypatch.setattr(
        witness_audit, "records", lambda _, __, key: nullcontext(iter(rows[key]))
    )
    assert witness_audit.coco_regions(None) == {
        1: [AnnotationBox("person", (0, 0.1, 0.15, 0.2), (0.05, 0.15))]
    }
