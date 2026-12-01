import numpy as np
import pytest

from cir.spatial_trial import eligible_orders, match_orders, summarize, score_matrix
from cir.search import SearchIndex


def fixture_image(objects, width=100):
    return {
        "images": [{"id": 42, "width": width, "height": 100}],
        "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}],
        "annotations": [
            {
                "id": i,
                "image_id": 42,
                "category_id": c,
                "bbox": [x, 20, 15, 20],
                "area": area,
                "iscrowd": crowd,
            }
            for i, (c, x, area, crowd) in enumerate(objects)
        ],
    }


def test_box_order_respects_horizontal_separation_and_uniqueness():
    left = (2, 5, 250, 0)
    right = (1, 75, 250, 0)
    orders = eligible_orders(fixture_image([left, right]), {42})
    assert orders[("cat", "dog")][1] == [42]
    assert not orders[("cat", "dog")][0]
    assert not eligible_orders(fixture_image([left, right, (2, 1, 250, 1)]), {42})


@pytest.mark.parametrize(
    "objects,width",
    [
        ([(1, 5, 250, 0), (2, 21, 250, 0)], 100),
        ([(1, 5, 99, 0), (2, 75, 250, 0)], 100),
        ([(1, 5, 250, 1), (2, 75, 250, 0)], 100),
        ([(1, 5, 250, 0), (2, 75, 250, 0)], 150),
    ],
)
def test_box_filters_reject_ambiguous_small_crowd_or_cropped_instances(objects, width):
    assert not eligible_orders(fixture_image(objects, width), {42})


def test_disjoint_pairs_and_category_cap():
    orders = {("cat", "dog"): ([1, 2, 3], [4, 5, 6]), ("cat", "bird"): ([1], [7])}
    pairs = match_orders(orders, seed=17, cap=1)
    assert pairs == match_orders(orders, seed=17, cap=1)
    assert len({(p.a, p.b) for p in pairs}) == 2
    assert len({i for p in pairs for i in (p.ab, p.ba)}) == 2 * len(pairs)


def test_scores_follow_declared_image_and_text_order():
    index = SearchIndex.build([91, 72], [[1, 0], [0, 1]])
    scores = score_matrix(index, (72, 91), np.array([[0, 1], [1, 0]]))
    with pytest.raises(ValueError, match="missing"):
        score_matrix(index, (72, 99), np.eye(2))
    assert scores.tolist() == [[1, 0], [0, 1]]
    metrics = summarize(np.array([scores, np.ones((2, 2))]))
    for metric in ["image_to_text", "text_to_image", "group"]:
        assert metrics[metric]["correct"] == 1
        assert metrics[metric]["accuracy"] == 0.5
        lo, hi = metrics[metric]["wilson_95"]
        assert 0 < lo < 0.5 < hi < 1


def test_flip_consistency_reverses_text_columns_only():
    from cir.spatial_trial import flip_consistency, paired_change

    base = np.array([[[1, 2], [3, 4]]])
    flipped = np.array([[[8, 6], [4, 2]]])
    assert flip_consistency(base, flipped).tolist() == [[[3.5, 5], [2.5, 4]]]
    delta = paired_change([False, True, False], [True, True, False], 7)
    assert (delta["wins"], delta["losses"]) == (1, 0)
    assert delta["delta"] == pytest.approx(1 / 3)


def test_experiment_freezes_index_reuses_pairs_and_preserves_prior_runs(
    tmp_path, monkeypatch
):
    import json
    from zipfile import ZipFile
    from PIL import Image
    from cir import spatial_trial

    data = tmp_path / "coco"
    for directory in ["val2017", "annotations", "downloads"]:
        (data / directory).mkdir(parents=True)
    model = tmp_path / "tinyclip"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"fixture")
    names = [
        {"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 100}
        for i in [42, 43]
    ]
    instances = fixture_image([(1, 5, 250, 0), (2, 75, 250, 0)])
    instances["images"] = names
    boxes = [
        dict(a, image_id=43, category_id=3 - a["category_id"])
        for a in instances["annotations"]
    ]
    instances["annotations"] += boxes
    for row in names:
        pixels = np.zeros((100, 100, 3), dtype=np.uint8)
        pixels[:, : 50 if row["id"] == 42 else 0] = 255
        if row["id"] == 43:
            pixels[:, 50:] = 255
        Image.fromarray(pixels).save(data / "val2017" / row["file_name"])
    with ZipFile(data / "downloads/annotations_trainval2017.zip", "w") as archive:
        archive.writestr("annotations/instances_val2017.json", json.dumps(instances))
    (data / "annotations/captions_val2017.json").write_text(
        json.dumps({"images": names, "annotations": []})
    )
    index_dir = tmp_path / "index"
    SearchIndex.build([42, 43], np.eye(2), model_id=str(model)).save(index_dir)

    class Encoder:
        def __init__(self, model, device):
            self.device = "cpu"

        def encode_texts(self, texts):
            return np.array(
                [[1, 0] if text.startswith("the cat") else [0, 1] for text in texts]
            )

        def encode_images(self, images):
            return np.array(
                [[1, 0] if im.getpixel((10, 10))[0] > 128 else [0, 1] for im in images]
            )

    monkeypatch.setattr(spatial_trial, "CLIPEncoder", Encoder)
    out = tmp_path / "research"
    first = spatial_trial.run(data, index_dir, model, out)
    second = spatial_trial.run(data, index_dir, model, out)
    assert first != second
    report = json.loads((first / "summary.json").read_text())
    assert (
        report["baseline"]["group"]["correct"]
        == report["flip_consistency"]["group"]["correct"]
        == 1
    )
    assert report["eligible_photos"] == report["selected_photos"] == 2
    assert report["eligible_category_pairs_with_both_orders"] == 1
    assert report["iid_continuous_score_reference"]["group"] == pytest.approx(1 / 6)
    assert (first / "pairs.jsonl").read_text() == (second / "pairs.jsonl").read_text()
