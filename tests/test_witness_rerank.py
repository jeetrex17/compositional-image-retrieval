import numpy as np
from cir.scene_index import SceneIndex
from cir.voc_transfer import AnnotationBox
from cir.witness_rerank import candidates, features, outcomes, fit, choose, sample_ids


def fixture():
    raw = [
        ("car", 0, 0.8),
        ("car", 0.03, 0.7),
        ("person", 0.40, 0.6),
        ("car", 0.8, 0.9),
    ]
    idx = SceneIndex.build(
        [
            {
                "image_id": "1.jpg",
                "detections": [
                    {"label": n, "score": c, "box": [x, 0.1, x + 0.1, 0.3]}
                    for n, x, c in raw
                ],
            }
        ]
    )
    gold = [
        AnnotationBox(n, (x, 0.1, x + 0.1, 0.3), (x + 0.05, 0.2))
        for n, x in [("car", 0), ("person", 0.4), ("car", 0.8)]
    ]
    return idx, gold


def test_predicted_assignments_and_labels_ignore_names_as_features():
    idx, gold = fixture()
    slots = idx._regions[0]
    triples = candidates(slots, 0)
    vals = features(slots, triples, 0)
    assert len(vals) == len(triples) == 2
    assert np.all(np.isfinite(vals))
    assert outcomes(slots, idx.labels, triples, 0, gold).tolist() == [True, True]
    assert candidates(slots, 1).shape == (0, 3)
    assert choose(np.zeros(len(vals)), vals[:, -2], triples) == int(
        np.argmax(vals[:, -2])
    )
    scrambled = slots.copy()
    scrambled[:, 0] = np.where(
        scrambled[:, 0] == 1, 2, np.where(scrambled[:, 0] == 2, 1, 0)
    )
    assert np.array_equal(features(scrambled, triples, 0), vals)


def test_joint_gt_requires_different_outer_instances():
    idx, gold = fixture()
    slots = idx._regions[0]
    triples = candidates(slots, 0)
    assert not outcomes(slots, idx.labels, triples, 0, gold[:-1]).any()


def test_fixed_fit_handles_constant_columns_and_finds_signal():
    X = np.array([[-2.0, 1.0], [-1.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
    tr = fit(X, np.array([0, 0, 1, 1]), np.full(4, 0.25))
    assert tr["coefficient"][0] > 0 and tr["coefficient"][1] == 0
    assert tr["gradient_norm"] < 1e-6


def test_sample_rejects_shared_sources_and_is_order_independent():
    records = [(5, 100), (4, 200), (22, None), (6, 400)]
    a = sample_ids(records, {200}, 2)
    assert a == sample_ids(list(reversed(records)), {200}, 2)
    assert set(a) == {5, 6}


def test_frozen_ranking_training_and_saved_evaluation(tmp_path):
    import json
    from zipfile import ZipFile
    import pytest

    pytest.importorskip("ijson")
    from cir import witness_rerank as wr
    from cir.scene_eval import program
    from cir.scene_index import SceneQuery

    base, _ = fixture()
    # Two training images share visual features; only the annotated one's examples are true.
    ids = ("000001.jpg", "000002.jpg", "000003.jpg")
    idx = SceneIndex._from_regions(
        ids, base.labels, np.repeat(base._regions, 3, axis=0)
    )
    dfile = tmp_path / "train.npz"
    idx.save(dfile)
    val_idx = SceneIndex._from_regions(ids[-1:], idx.labels, idx._regions[-1:])
    vi = tmp_path / "val.npz"
    val_idx.save(vi)
    archive = tmp_path / "ann.zip"
    annotations = [
        {
            "image_id": i,
            "category_id": c,
            "bbox": [x, 10, 10, 20],
            "iscrowd": 0,
            "area": 200,
        }
        for i in (1, 3)
        for c, x in ((1, 0), (2, 40), (1, 80))
    ]

    def split(image_ids):
        return {
            "images": [
                {
                    "id": i,
                    "width": 100,
                    "height": 100,
                    "flickr_url": f"https://host/{100 + i}_abc.jpg",
                }
                for i in image_ids
            ],
            "categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "person"}],
            "annotations": [a for a in annotations if a["image_id"] in image_ids],
        }

    with ZipFile(archive, "w") as z:
        for name, imgs in (("train", [1, 2]), ("val", [3])):
            z.writestr(
                "annotations/instances_" + name + "2017.json", json.dumps(split(imgs))
            )
    xml = tmp_path / "voc" / "Annotations"
    xml.mkdir(parents=True)
    (xml / "000003.xml").write_text(
        "<annotation><filename>000003.jpg</filename><source><flickrid>777</flickrid></source><size><width>100</width><height>100</height></size>"
        + "".join(
            f"<object><name>{n}</name><bndbox><xmin>{x + 1}</xmin><xmax>{x + 10}</xmax><ymin>11</ymin><ymax>30</ymax></bndbox></object>"
            for n, x in (("car", 0), ("person", 40), ("car", 80))
        )
        + "</annotation>"
    )
    for policy in ("design", "control-design"):
        (tmp_path / f"witness-rerank-{policy}.json").write_text("{}")
    wr.fit_sample(archive, xml.parent, dfile, tmp_path, sample_count=2)
    model = json.loads((tmp_path / "witness-rerank-model.json").read_text())
    assert model["assignments"] == 4 and model["true_assignments"] == 2
    assert model["sample"]["sampled_sources_in_either_test"] == 0
    key = ["car", "person", "car", "horizontal"]
    hit = val_idx.search(SceneQuery.from_dict(program(key)))[0]
    frozen = {
        "queries": [
            {
                "key": key,
                "hits": [
                    {
                        "id": 3,
                        "rank": 1,
                        "score": hit.score,
                        "predicted_boxes": hit.boxes,
                        "positive": True,
                        "confirmed": True,
                    }
                ],
            }
        ]
    }
    for name in ("coco", "voc"):
        (tmp_path / f"witness-{name}.json").write_text(json.dumps(frozen))
        (tmp_path / f"witness-alternatives-{name}.json").write_text(
            json.dumps({"counts": {"selected_confirmed": 1, "alternative_only": 0}})
        )
    wr.run_evaluation(tmp_path, archive, xml.parent, {"voc": vi, "coco": vi})
    for name in ("coco", "voc"):
        result = json.loads((tmp_path / f"witness-rerank-{name}.json").read_text())
        assert (
            result["counts"]["original"]
            == result["counts"]["learned"]
            == result["counts"]["control"]
            == 1
        )
        assert result["paired_bootstrap"]["delta_interval"] == [0, 0]
    frozen["queries"][0]["hits"][0]["score"] = 0.0
    with pytest.raises(ValueError, match="Retrieval changed"):
        wr.evaluate(model, val_idx, frozen, {3: []})


def test_shared_photo_sensitivity_uses_same_weight_across_queries():
    from cir.witness_rerank import photo_sensitivity

    # Mirror the same two photos with opposite gained and lost labels: paired query means cancel exactly.
    def row(sign):
        return {
            "hits": [
                {"id": 8, "original_confirmed": sign, "learned_confirmed": not sign},
                {"id": 42, "original_confirmed": not sign, "learned_confirmed": sign},
            ]
        }

    r = photo_sensitivity([row(True), row(False)])
    assert r["unique_photos"] == r["recurring_photos"] == 2
    assert r["delta_interval"] == [0, 0]
    assert r["max_queries_per_photo"] == 2
