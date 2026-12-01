import json
from zipfile import ZipFile

import numpy as np
import pytest

from cir import relation_eval as ev


def fixture_instances():
    def rect(i, category, xy, **overrides):
        return dict(
            image_id=i,
            category_id=category,
            bbox=[*xy, 10, 10],
            iscrowd=0,
            area=100,
            **overrides,
        )

    return dict(
        images=[dict(id=i, width=100, height=100) for i in range(1, 5)],
        categories=[dict(id=1, name="cat"), dict(id=2, name="dog")],
        annotations=[
            rect(1, 1, (0, 0)),
            rect(1, 2, (12, 12)),
            rect(2, 1, (40, 50)),
            rect(2, 2, (10, 20)),
            rect(3, 1, (0, 0)),
            rect(3, 1, (20, 0)),
            rect(3, 2, (80, 0)),
            rect(4, 1, (0, 0)),
            {**rect(4, 2, (80, 80)), "iscrowd": 1},
        ],
    )


def test_annotations_independent_of_detector_and_common_geometry():
    ids, queries = ev.judgments(fixture_instances(), minimum=1)
    assert ids == (1, 2, 3, 4)
    assert {(q.relation, q.relevant, q.reverse) for q in queries} == {
        ("left", (1,), (2,)),
        ("above", (1,), (2,)),
        ("right", (2,), (1,)),
        ("below", (2,), (1,)),
    }
    assert all((q.subject, q.object) == ("cat", "dog") for q in queries)
    assert ev.judgments(fixture_instances(), minimum=2)[1] == ()
    query = next(q for q in queries if q.relation == "below")
    assert query.prompt() == "the cat is below the dog"


def test_metrics_full_gallery_tiebreak_auc_and_multiple_positives():
    query = ev.Query("cat", "left", "dog", (11, 13), (12,))
    result = ev.query_metrics([11, 12, 13], [0.0, 0.0, 4.0], query, k=1)
    assert result["top"] == [13]
    assert result["ndcg@1"] == 1
    assert result["recall@1"] == 0.5
    assert result["reversal_auc"] == 0.75
    tied = ev.query_metrics([13, 12, 11], [0.0, 0.0, 0.0], query, k=1)
    assert tied["top"] == [11] and tied["reversal_auc"] == 0.5
    for scores in ([float("nan"), 1.0, 2.0], [1.0], [1.0, 2.0, 3.0, 4.0]):
        with pytest.raises(ValueError):
            ev.query_metrics([11, 12, 13], scores, query)


def test_bootstrap_keeps_axes_and_polarities_together():
    queries = [
        ev.Query("cat", "left", "dog", (1,), (2,)),
        ev.Query("cat", "right", "dog", (2,), (1,)),
        ev.Query("horse", "above", "person", (1,), (2,)),
    ]
    intervals = ev.paired_interval(queries, [1.0, -1.0, 1.0], draws=2000, seed=2026)
    assert intervals["delta"] == pytest.approx(1 / 3)
    assert intervals["ci95"] == [0.0, 1.0]


def test_audit_outputs_and_reject_partial_inputs(tmp_path):
    ids, qs = ev.judgments(fixture_instances(), minimum=1)
    raw = [[float(i in q.relevant) for i in ids] for q in qs]
    scores = {name: np.asarray(raw) for name in ev.METHODS}
    report, rows = ev.evaluate(ids, qs, scores)
    assert report["macro"]["pairs"]["ndcg@10"] == 1.0
    assert report["queries"] == len(rows) == 4
    assert report["queries_by_relation"] == {
        "above": 1,
        "below": 1,
        "left": 1,
        "right": 1,
    }
    assert report["unique_relevant_images"] == 2
    assert report["positive_assignments"] == 4
    assert report["differences_vs_regions"]["pairs"]["ndcg@10"]["delta"] == 0.0
    with pytest.raises(ValueError):
        ev.evaluate(ids, qs, {**scores, "bag": np.zeros((1, 3))})
    ann = tmp_path / "ann.zip"
    with ZipFile(ann, "w") as archive:
        archive.writestr(
            "annotations/instances_val2017.json", json.dumps(fixture_instances())
        )
    assert ev.load_instances(ann) == fixture_instances()
    with pytest.raises(ValueError):
        ev.evaluate(ids, (), scores)


class ToyRelationIndex:
    image_ids = (
        "000000000003.jpg",
        "000000000004.jpg",
        "000000000002.jpg",
        "000000000001.jpg",
    )

    def scores(self, subject, relation, obj, *, method):
        target = 1 if relation in {"left", "above"} else 2
        return np.asarray(
            [float(ev.numeric_id(path) == target) for path in self.image_ids]
        )

    def nbytes(self, method):
        return 96 * len(self.image_ids)


def test_score_alignment_shape_timing_and_invalid_ids():
    ids, queries = ev.judgments(fixture_instances(), minimum=1)
    idx = ToyRelationIndex()
    scores, timing = ev.relation_scores(idx, ids, queries)
    assert all(s.shape == (4, 4) for s in scores.values())
    assert timing["pairs"]["payload_bytes"] == 384
    for i, q in enumerate(queries):
        assert scores["pairs"][i].argmax() + 1 == q.relevant[0]
    with pytest.raises(ValueError):
        ev.relation_scores(idx, ids[:2], queries)
    with pytest.raises(ValueError):
        ev.numeric_id("dangerousname.png")


def test_global_scores_reorders_faiss_ids(tmp_path, monkeypatch):
    from cir import models
    from cir.search import SearchIndex

    ids, queries = ev.judgments(fixture_instances(), minimum=1)
    weights = tmp_path / "model"
    SearchIndex.build(
        [4, 3, 2, 1], [[1, 0], [0, 1], [-1, 0], [0, -1]], model_id=str(weights)
    ).save(tmp_path)

    class Encoder:
        def __init__(self, *args):
            pass

        def encode_texts(self, values):
            return np.tile([1.0, 0.0], (len(values), 1))

    monkeypatch.setattr(models, "CLIPEncoder", Encoder)
    matrix = ev.global_scores(ids, queries, tmp_path, weights, "cpu")
    assert matrix.shape == (4, 4) and matrix[0].tolist() == [0.0, -1.0, 0.0, 1.0]
    with pytest.raises(ValueError):
        ev.global_scores(ids[:1], queries, tmp_path, weights, "cpu")


def test_full_cli_filters_then_writes_fresh_result(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    data = fixture_instances()
    # Repeat the valid AB and BA examples three times in each direction for the default minimum.
    for new, old in [(5, 1), (6, 2), (7, 1), (8, 2)]:
        data["images"].append({**data["images"][old - 1], "id": new})
        data["annotations"].extend(
            [
                {**r, "image_id": new}
                for r in data["annotations"]
                if r["image_id"] == old
            ]
        )
    ann = tmp_path / "ann.json"
    ann.write_text(json.dumps(data))
    det = tmp_path / "det.jsonl"
    det.write_text("{}\n")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "index.npz").write_bytes(b"packed")
    output = tmp_path / "out"

    class Multi(ToyRelationIndex):
        image_ids = tuple(str(i) for i in range(1, 9))

    snapshot = tmp_path / "spatial.npz"
    model = Multi()
    model.save = lambda path: path.open("xb").close()
    build = Mock(return_value=model)
    monkeypatch.setitem(
        sys.modules,
        "cir.relation_index",
        SimpleNamespace(RelationIndex=SimpleNamespace(build=build)),
    )
    monkeypatch.setattr(
        ev, "global_scores", lambda ids, qs, *args: np.zeros((len(qs), len(ids)))
    )
    args = [
        "--annotations",
        str(ann),
        "--detections",
        str(det),
        "--index-dir",
        str(tmp_path),
        "--model",
        str(tmp_path),
        "--output",
        str(output),
        "--save-index",
        str(snapshot),
    ]
    assert ev.main(args) == 0
    assert snapshot.exists()
    with pytest.raises(SystemExit):
        ev.main([*args, "--output", str(tmp_path / "new")])
    assert not (tmp_path / "new").exists()
    report = json.loads((output / "summary.json").read_text())
    assert report["queries"] == 4 and report["protocol"]["judgments_sha256"]
    assert len((output / "queries.jsonl").read_text().splitlines()) == 4
    with pytest.raises(SystemExit):
        ev.main(args)


def test_serving_returns_only_grounded_rows_and_keeps_full_ideal_normalizer():
    query = ev.Query("cat", "left", "dog", (2, 3), (1,))
    d = ev.served_metrics([1, 2, 3], [0.2, 0.4, 0.0], query, abstain=True)
    assert d["returned"] == 2 and d["top"] == [2, 1]
    assert d["ndcg@10"] == pytest.approx(1 / (1 + 1 / np.log2(3)))
    assert d["recall@10"] == 0.5
    assert (
        ev.served_metrics([1, 2, 3], [0.0, 0.0, 0.0], query, abstain=True)["ndcg@10"]
        == 0.0
    )
    all_rows = ev.served_metrics([1, 2, 3], [0.0, 0.0, -0.3], query, abstain=False)
    assert all_rows["returned"] == 3 and all_rows["recall@10"] == 1
