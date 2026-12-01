import json

import pytest

from cir.scene_eval import id_digest
from cir.scene_index import SceneIndex
from cir.scene_transfer import compare, image_interval, main


def row(image_id, layout):
    return {
        "image_id": f"{image_id:06}.jpg",
        "detections": [
            {"label": label, "score": 1, "box": [x, 0.1, x + 0.05, 0.3]}
            for label, x in layout
        ],
    }


def fixture():
    rows = [
        row(101, [("dog", 0.1), ("person", 0.4), ("bicycle", 0.7)]),
        row(102, [("person", 0.1), ("bicycle", 0.3), ("dog", 0.6), ("person", 0.8)]),
        row(103, []),
        row(104, [("bicycle", 0.1)]),
    ]
    ids = [101, 102, 103]
    protocol = {
        "gallery_ids": ids,
        "validation_images": 3,
        "validation_id_sha256": id_digest(ids),
        "queries": [
            {
                "key": ["dog", "person", "bicycle", "horizontal"],
                "positive": [101],
                "foil": [102],
            }
        ],
    }
    return rows, protocol


def test_subset_rankings_metrics_and_shared_image_interval():
    rows, policy = fixture()
    report, judged = compare(SceneIndex.build(rows), policy, draws=25)
    assert report["gallery_size"] == 3
    assert report["detection_gallery_size"] == 4
    assert report["macro"]["bound"]["foil_auc"] == 1
    assert report["macro"]["independent"]["foil_auc"] == 0.5
    assert report["support"]["foil"]["lost_with_binding"] == 1
    assert report["exposure"]["unique_judged_photos"] == 2
    assert report["image_weighted_auc_difference"]["ci95"] == pytest.approx([0.5, 0.5])
    assert [x["id"] for x in judged[0]["photos"]] == [101, 102]


def test_image_reuse_is_resampled_together():
    photos = [
        {"id": 1, "judgment": "positive", "bound": 0.6, "independent": 0.6},
        {"id": 2, "judgment": "positive", "bound": 0, "independent": 0.5},
        {"id": 3, "judgment": "foil", "bound": 0.2, "independent": 0.3},
    ]
    one = [{"key": ["a", "b", "c", "horizontal"], "photos": photos}]
    assert image_interval(one, draws=100) == image_interval(one * 2, draws=100)
    lo, hi = image_interval(one, draws=100)["ci95"]
    assert lo < -0.5 < hi


def test_reject_malformed_gallery_or_judgments():
    rows, policy = fixture()
    idx = SceneIndex.build(rows)
    for changes in (
        {"gallery_ids": [101, 102]},
        {"validation_id_sha256": "wrong"},
        {"queries": []},
        {"queries": [{**policy["queries"][0], "foil": [101]}]},
        {"queries": [{**policy["queries"][0], "positive": [999]}]},
    ):
        with pytest.raises(ValueError):
            compare(idx, {**policy, **changes}, draws=2)


def test_public_cli_artifacts(tmp_path):
    rows, policy = fixture()
    idx = tmp_path / "i.npz"
    SceneIndex.build(rows).save(idx)
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(policy))
    report = tmp_path / "r.json"
    judged = tmp_path / "j.json"
    kwargs = [
        "--index",
        str(idx),
        "--protocol",
        str(protocol),
        "--report",
        str(report),
        "--judged",
        str(judged),
    ]
    main(kwargs)
    assert json.loads(report.read_text())["index_sha256"]
    assert len(json.loads(judged.read_text())["queries"]) == 1
    with pytest.raises(SystemExit):
        main(kwargs)


def test_literal_panel_retains_queries_without_foil_or_positive():
    from cir.scene_transfer import literal_transport

    rows, panel = fixture()
    panel["queries"] += [
        {"key": ["dog", "person", "car", "horizontal"], "positive": [101], "foil": []},
        {
            "key": ["bicycle", "person", "car", "horizontal"],
            "positive": [],
            "foil": [102],
        },
    ]
    results = literal_transport(SceneIndex.build(rows), panel, draws=25)
    assert len(results["queries"]) == 3
    assert results["positive_supported_queries"] == 2
    assert results["auc_estimable"]["query_count"] == 1
    assert results["original_support_threshold"]["query_count"] == 0
    assert results["queries"][1]["bound"]["foil_auc"] is None
    assert results["queries"][1]["bound"]["recall@10"] == 0
    assert results["queries"][2]["bound"]["recall@10"] is None
    assert results["queries"][2]["bound"]["ndcg@10"] is None
    assert (
        results["auc_estimable"]["bound_minus_independent"]["foil_auc"]["difference"]
        == 0.5
    )


def test_literal_cli_no_undefined_metric_imputation(tmp_path):
    rows, panel = fixture()
    panel["queries"][0]["foil"] = []
    idx = tmp_path / "index.npz"
    SceneIndex.build(rows).save(idx)
    protocol = tmp_path / "panel.json"
    protocol.write_text(json.dumps(panel))
    report = tmp_path / "score.json"
    main(
        [
            "--index",
            str(idx),
            "--protocol",
            str(protocol),
            "--report",
            str(report),
            "--literal",
        ]
    )
    doc = json.loads(report.read_text())
    assert doc["auc_estimable"]["query_count"] == 0
    assert doc["queries"][0]["independent"]["foil_auc"] is None
    assert doc["macro_over_queries_with_positive_judgments"]["bound"]["ndcg@10"] == 1
