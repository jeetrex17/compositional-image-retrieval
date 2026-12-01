import json
from zipfile import ZipFile

import numpy as np
import pytest

from cir import scene_eval as trial


def test_shared_middle_false_positive():
    chain = ("cup", "person", "book", "horizontal")
    assert (
        chain
        in trial.photo_keys(
            [("cup", 0.1, 0.5), ("person", 0.5, 0.5), ("book", 0.9, 0.5)]
        )[0]
    )
    true, foils = trial.photo_keys(
        [
            ("book", 0.35, 0.5),
            ("person", 0.15, 0.5),
            ("cup", 0.65, 0.5),
            ("person", 0.85, 0.5),
        ]
    )
    assert chain not in true and chain in foils


def test_repeated_endpoints_require_two_objects_even_in_foil():
    key = ("cup", "person", "cup", "horizontal")
    true, foils = trial.photo_keys(
        [("person", 0.1, 0.5), ("cup", 0.5, 0.5), ("person", 0.9, 0.5)]
    )
    assert key not in true | foils
    true, foils = trial.photo_keys(
        [
            ("person", 0.1, 0.5),
            ("cup", 0.45, 0.5),
            ("cup", 0.55, 0.5),
            ("person", 0.9, 0.5),
        ]
    )
    assert key in foils and key not in true
    assert (
        key
        in trial.photo_keys(
            [("cup", 0.1, 0.5), ("person", 0.5, 0.5), ("cup", 0.9, 0.5)]
        )[0]
    )


def test_query_selection_is_order_independent_and_requires_both_classes():
    positive = [("cup", 0.1, 0.1), ("person", 0.5, 0.5), ("book", 0.9, 0.9)]
    foil = [
        ("book", 0.35, 0.35),
        ("person", 0.15, 0.15),
        ("cup", 0.65, 0.65),
        ("person", 0.85, 0.85),
    ]
    data = {**{j: positive for j in range(5)}, **{j: foil for j in range(5, 8)}}
    keys = trial.select(trial.judge(data))
    assert ["cup", "person", "book", "horizontal"] in [r["key"] for r in keys]
    assert keys == trial.select(trial.judge(dict(reversed(list(data.items())))))
    assert not trial.select(trial.judge({0: positive, 1: foil}))


def test_archive_loader_uses_dimensions_filters_masks_and_crowd(tmp_path):
    from importlib.util import find_spec

    if find_spec("ijson") is None:
        pytest.skip("Optional streaming reader")
    path = tmp_path / "demo.zip"
    data = dict(
        images=[dict(id=1, width=100, height=200)],
        categories=[dict(id=3, name="cup")],
        annotations=[
            dict(image_id=1, category_id=3, iscrowd=0, area=500, bbox=[10, 50, 20, 20]),
            dict(
                image_id=1, category_id=3, iscrowd=1, area=1000, bbox=[10, 50, 20, 20]
            ),
        ],
    )
    with ZipFile(path, "w") as z:
        z.writestr("annotations/instances_val2017.json", json.dumps(data))
    assert trial.read_boxes(path, "val") == {1: [("cup", 0.2, 0.3)]}


def test_rank_metrics_and_ties():
    ids = np.arange(4)
    out = trial.metrics(ids, np.array([1, 1, 0, 0.9]), [0, 2], [1], limit=2)
    assert out["top"] == [0, 1]
    assert out["recall@10"] == 0.5 and out["foil_auc"] == 0.25
    assert out["positive_supported"] == 1


def test_cli_scores_both_policies_with_ties_and_distinct_witnesses(tmp_path):
    from cir.scene_index import SceneIndex

    def box(name, x):
        return {"label": name, "box": [x, 0.1, x + 0.05, 0.5], "score": 0.9}

    path = tmp_path / "scene.npz"
    SceneIndex.build(
        [
            {
                "image_id": "000000000001.jpg",
                "detections": [box("cup", 0.1), box("person", 0.4), box("book", 0.8)],
            },
            {
                "image_id": "000000000002.jpg",
                "detections": [
                    box("person", 0.05),
                    box("book", 0.3),
                    box("cup", 0.6),
                    box("person", 0.9),
                ],
            },
        ]
    ).save(path)
    row = dict(key=["cup", "person", "book", "horizontal"], positive=[1], foil=[2])
    proto = tmp_path / "query.json"
    proto.write_text(
        json.dumps(dict(policy=trial.POLICY, validation_images=2, queries=[row]))
    )
    output = tmp_path / "result.json"
    args = [
        "score",
        "--index",
        str(path),
        "--protocol",
        str(proto),
        "--output",
        str(output),
    ]
    trial.main(args)
    result = json.loads(output.read_text())
    assert result["macro"]["bound"]["foil_auc"] == 1
    assert result["macro"]["independent"]["foil_auc"] == 0.5
    assert result["queries"][0]["bound"]["foil_supported"] == 0
    assert result["queries"][0]["independent"]["foil_supported"] == 1
    with pytest.raises(SystemExit):
        trial.main(args)


def test_pooled_oracle_and_id_verification(tmp_path):
    import importlib.util

    if importlib.util.find_spec("ijson") is None:
        pytest.skip("Optional streaming reader")
    config = tmp_path / "ann.zip"
    with ZipFile(config, "w") as z:
        for split, offset in (("val", 0), ("train", 10)):
            docs = [[(0, 0), (1, 40), (2, 80)]] * 5 + [
                [(1, 0), (2, 20), (0, 65), (1, 85)]
            ] * 3
            data = {
                "images": [
                    {"id": offset + i, "width": 100, "height": 100} for i in range(8)
                ],
                "categories": [
                    {"id": i, "name": c}
                    for i, c in enumerate(("cup", "person", "bowl"))
                ],
                "annotations": [
                    dict(
                        category_id=c,
                        image_id=offset + i,
                        iscrowd=False,
                        area=100,
                        bbox=[x, 0, 10, 10],
                    )
                    for i, doc in enumerate(docs)
                    for c, x in doc
                ],
            }
            z.writestr(f"annotations/instances_{split}2017.json", json.dumps(data))
    proto = tmp_path / "proto.json"
    trial.main(
        ["--annotations", str(config), "freeze", "--train", "--output", str(proto)]
    )
    data = json.loads(proto.read_text())
    assert data["pooled_id_sha256"] == trial.id_digest([*range(8), *range(10, 18)])
    result = tmp_path / "pooled.json"
    trial.main(
        [
            "--annotations",
            str(config),
            "score",
            "--protocol",
            str(proto),
            "--pooled",
            "--oracle",
            "--output",
            str(result),
        ]
    )
    out = json.loads(result.read_text())
    assert out["gallery_size"] == 16 and out["macro"]["bound"]["foil_auc"] == 1.0
    assert 0 < out["held_val_recall@10"]["bound"] <= 1.0


def test_whole_scene_siglip_templates_and_nonpositive_dense_scores(
    tmp_path, monkeypatch
):
    p = tmp_path / "photos"
    p.mkdir()
    for image in range(2):
        (p / f"{image:012}.jpg").touch()
    proto = tmp_path / "protocol.json"
    rows = [
        dict(key=["cup", "person", "book", "horizontal"], positive=[0], foil=[1]),
        dict(key=["cup", "person", "cup", "vertical"], positive=[1], foil=[0]),
    ]
    proto.write_text(
        json.dumps(
            dict(
                policy=trial.POLICY,
                validation_images=2,
                validation_id_sha256=trial.id_digest([0, 1]),
                queries=rows,
            )
        )
    )
    from cir import relation_external as ext

    monkeypatch.setattr(ext, "load_checkpoint", lambda *args: tmp_path)
    seen = {}

    def model(photos, captions, *args):
        seen["text"] = captions
        return np.array([[-0.1, -0.6], [-0.5, -0.2]])

    monkeypatch.setattr(ext, "encode_siglip", model)
    out = tmp_path / "global.json"
    trial.main(
        [
            "global",
            "--protocol",
            str(proto),
            "--images",
            str(p),
            "--model",
            str(tmp_path),
            "--output",
            str(out),
        ]
    )
    result = json.loads(out.read_text())
    assert result["macro"]["foil_auc"] == 1 and len(result["queries"][0]["top"]) == 2
    assert "that same person" in seen["text"][0] and "another cup" in seen["text"][1]
    assert result["queries"][0]["caption"] == seen["text"][0]
