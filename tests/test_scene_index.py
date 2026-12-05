from itertools import permutations

import numpy as np
import pytest

from cir.relation_index import RelationIndex
from cir.scene_index import SceneIndex, SceneQuery


def det(label, x, y=0.4, conf=1.0):
    return dict(label=label, score=conf, box=[x, y, x + 0.045, y + 0.045])


def row(image_id, *boxes):
    return dict(image_id=image_id, detections=list(boxes))


def query(objects, *relations):
    return SceneQuery.from_dict(dict(objects=objects, relations=list(relations)))


def test_different_people_cannot_fill_one_variable():
    q = query(
        {"a": "dog", "p": "person", "b": "bike"}, ["a", "left", "p"], ["p", "left", "b"]
    )
    rows = [
        row(
            "split",
            det("person", 0.1),
            det("dog", 0.4),
            det("bike", 0.6),
            det("person", 0.9),
        ),
        row("good", det("person", 0.5), det("dog", 0.1), det("bike", 0.9)),
        row("missing"),
    ]
    idx = SceneIndex.build(iter(rows))
    assert idx.image_ids == ("good", "missing", "split")
    np.testing.assert_array_equal(idx.scores(q, "bound"), [1, 0, 0])
    np.testing.assert_array_equal(idx.scores(q, "independent"), [1, 0, 1])
    (hit,) = idx.search(q)
    assert hit.image_id == "good" and hit.score == 1
    assert set(hit.boxes) == {"a", "p", "b"}
    assert hit.boxes["p"] == pytest.approx([0.5, 0.4, 0.545, 0.445], abs=0.002)
    assert len(idx.search(q, limit=1, method="independent")) == 1


def test_between_is_symmetric_and_uses_distinct_same_class_objects():
    index = SceneIndex.build(
        [
            row("right-first", det("bottle", 0.9), det("cup", 0.5), det("bottle", 0.1)),
            row("outside", det("bottle", 0.5), det("bottle", 0.2), det("cup", 0.1)),
            row("one", det("bottle", 0.4), det("cup", 0.6)),
        ]
    )
    q = query({"c": "cup", "x": "bottle", "y": "bottle"}, ["c", "between", "x", "y"])
    (hit,) = index.search(q)
    assert hit.image_id == "right-first"
    assert hit.boxes["x"] != hit.boxes["y"]
    assert (
        index.search(
            query(
                {"c": "dog", "x": "bottle", "y": "bottle"}, ["c", "between", "x", "y"]
            )
        )
        == []
    )


def test_distinct_roles_injectivity_and_tie_order():
    q = query(
        {"a": "dog", "b": "person", "c": "dog"}, ["a", "left", "b"], ["c", "left", "b"]
    )
    idx = SceneIndex.build(
        [
            row("one", det("dog", 0.2), det("person", 0.6)),
            row("two-z", det("dog", 0.1), det("dog", 0.2), det("person", 0.6)),
            row("two-a", det("dog", 0.1), det("dog", 0.2), det("person", 0.6)),
        ]
    )
    assert [h.image_id for h in idx.search(q)] == ["two-a", "two-z"]
    assert [h.image_id for h in idx.search(q, method="independent")] == [
        "one",
        "two-a",
        "two-z",
    ]
    assert idx.search(q, limit=0) == []


def test_roundtrip_and_equivalent_relation_payload(tmp_path):
    rows = [
        row("z", det("dog", 0.4, 0.1), det("person", 0.3, 0.6)),
        row("a", det("cup", 0.1)),
    ]
    idx = SceneIndex.build(rows)
    other = SceneIndex.from_relation_index(RelationIndex.build(rows))
    q = query({"dog": "dog", "p": "PERSON"}, ["dog", "above", "p"])
    assert idx.search(q) == other.search(q)
    out = tmp_path / "scene.npz"
    idx.save(out)
    assert SceneIndex.load(out).search(q) == idx.search(q)
    with pytest.raises(FileExistsError):
        idx.save(out)
    with pytest.raises(ValueError):
        SceneIndex.load(tmp_path / "missing")
    assert idx.region_nbytes == 2 * 96 and idx.posting_nbytes > 0


def test_four_roles_three_clauses_matches_independent_scalar_oracle():
    rng = np.random.default_rng(97)
    labels = ("dog", "cup", "dog", "bike", "dog", "cup")
    rows = [
        row(
            str(i),
            *[
                det(label, *rng.uniform(0, 0.8, 2), rng.uniform(0.4, 1))
                for label in labels
            ],
        )
        for i in range(40)
    ]
    q = query(
        {"a": "dog", "b": "cup", "c": "dog", "d": "bike"},
        ["a", "left", "b"],
        ["c", "below", "b"],
        ["d", "right", "c"],
    )
    index = SceneIndex.build(rows)
    for i, h in enumerate(index.scores(q)):
        boxes = next(
            r["detections"] for r in rows if r["image_id"] == index.image_ids[i]
        )
        best = 0
        for a, b, c, d in permutations(boxes, 4):
            if (a["label"], b["label"], c["label"], d["label"]) != (
                "dog",
                "cup",
                "dog",
                "bike",
            ):
                continue

            def score(first, second, axis):
                v, w = [
                    np.rint(255 * np.array(item["box"])) for item in (first, second)
                ]
                geom = np.clip(
                    (w[axis] + w[axis + 2] - v[axis] - v[axis + 2])
                    / (w[axis + 2] - w[axis] + v[axis + 2] - v[axis]),
                    0,
                    1,
                )
                return (
                    geom
                    * np.sqrt(
                        round(255 * first["score"]) * round(255 * second["score"])
                    )
                    / 255
                )

            best = max(best, min(score(a, b, 0), score(b, c, 1), score(c, d, 0)))
        assert h == pytest.approx(best, abs=1e-6)
    assert np.all(index.scores(q, method="independent") + 1e-7 >= index.scores(q))


@pytest.mark.parametrize(
    "objects,clauses",
    [
        ({"a": "x"}, []),
        ({"a": "x", "b": "y"}, [["a", "near", "b"]]),
        ({"a": "x", "b": "y"}, [["a", "left", "a"]]),
        ({"a": "x", "b": "y"}, [["a", "left", "c"]]),
        ({"a": "x", "b": "y"}, [["a", "between", "b"]]),
        ({"a": "x", "b": "y", "c": "z"}, [["a", "left", "b"]]),
        ({"": "x", "b": "y"}, [["", "left", "b"]]),
        ({"a": "x", "b": "y"}, [["a", "left", "b"]] * 4),
    ],
)
def test_invalid_query(objects, clauses):
    with pytest.raises(ValueError):
        query(objects, *clauses)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        SceneIndex.build([])
    with pytest.raises(ValueError):
        SceneIndex.build([row("x"), row("x")])
    with pytest.raises(ValueError):
        SceneIndex.build([row("x")], slots=0)
    with pytest.raises(ValueError):
        SceneIndex.build([row("x", dict(label="cup", score=2, box=[0, 0, 1, 1]))])
    idx = SceneIndex.build([row("x")])
    q = query({"a": "x", "b": "y"}, ["a", "right", "b"])
    for kw in (dict(method="bad"), dict(limit=-1)):
        with pytest.raises(ValueError):
            idx.search(q, **kw)


def test_build_cli_multiple_shards_and_no_clobber(tmp_path):
    import json
    from cir.scene_index import main

    shards = [tmp_path / "one.jsonl", tmp_path / "two.jsonl"]
    for shard, record in zip(
        shards, [row("a", det("cat", 0.1)), row("b", det("dog", 0.3))], strict=True
    ):
        shard.write_text(json.dumps(record) + "\n")
    target = tmp_path / "out.npz"
    args = ["--detections", *map(str, shards), "--output", str(target)]
    assert main(args) == 0
    assert SceneIndex.load(target).image_ids == ("a", "b")
    with pytest.raises(SystemExit):
        main(args)
    shards[0].write_text("not json")
    with pytest.raises(SystemExit):
        main(["--detections", str(shards[0]), "--output", str(tmp_path / "bad.npz")])


def test_top_k_pruning_preserves_order_and_skips_irrelevant_images(monkeypatch):
    import cir.scene_index as module

    q = query(
        {"a": "dog", "p": "person", "b": "cup"}, ["a", "left", "p"], ["p", "left", "b"]
    )
    records = [
        row(
            f"{i:04}",
            det("dog", 0.1, conf=0.3 if i % 3 else 1),
            det("person", 0.5),
            det("cup", 0.8),
        )
        for i in range(600)
    ]
    idx = SceneIndex.build(records)
    reference = idx.search(q, limit=None)
    scored = []
    actual = module._bound

    def count(regions, docs, *args):
        scored.extend(docs)
        return actual(regions, docs, *args)

    monkeypatch.setattr(module, "_bound", count)
    assert idx.search(q, limit=7) == reference[:7]
    assert len(scored) < len(records) // 2


def test_between_and_additional_clause_share_the_middle_object():
    # The first cup lies between the bottles but below the dog. The other
    # cup is above the dog and outside the two bottles.
    q = query(
        {"cup": "cup", "a": "bottle", "b": "bottle", "dog": "dog"},
        ["cup", "between", "a", "b"],
        ["cup", "above", "dog"],
    )
    unrelated = [
        det("cup", 0.5, 0.8),
        det("cup", 0.9, 0.1),
        det("bottle", 0.3),
        det("bottle", 0.7),
        det("dog", 0.45, 0.5),
    ]
    idx = SceneIndex.build(
        [row("wrong", *unrelated), row("right", det("cup", 0.5, 0.1), *unrelated[1:])]
    )
    assert [h.image_id for h in idx.search(q, method="bound")] == ["right"]
    assert [h.image_id for h in idx.search(q, method="independent")] == [
        "right",
        "wrong",
    ]


def test_single_object_ranks_each_image_by_its_best_matching_detection():
    index = SceneIndex.build(
        [
            row("a", det("bicycle", 0.2, conf=0.9), det("car", 0.6, conf=0.7)),
            row("b", det("bus", 0.1, conf=0.9), det("person", 0.6, conf=1.0)),
            row("c", det("person", 0.2)),
            row("d", det("car", 0.4, conf=1.0)),
            row("e"),
        ]
    )
    labels = ("car", "bus", "bicycle")
    hits = index.search_objects(labels, limit=None)
    assert [(hit.image_id, label) for hit, label in hits] == [
        ("d", "car"),
        ("a", "bicycle"),
        ("b", "bus"),
    ]
    assert hits[1][0].score == pytest.approx(0.9, abs=0.002)
    assert hits[1][0].boxes["subject"] == pytest.approx(
        [0.2, 0.4, 0.245, 0.445], abs=0.002
    )
    assert index.search_objects(reversed(labels), 2) == hits[:2]
    assert index.search_objects([], 2) == []
    assert index.search_objects(["unknown"]) == []
    assert index.search_objects(labels, 0) == []
    with pytest.raises(ValueError):
        index.search_objects(labels, -1)


def test_group_search_agrees_with_concrete_queries_and_returns_witness_labels():
    from itertools import product

    index = SceneIndex.build(
        [
            row("a", det("bus", 0.05), det("truck", 0.5), det("car", 0.85)),
            row("b", det("truck", 0.05), det("truck", 0.5), det("car", 0.85)),
            row("c", det("bus", 0.05), det("car", 0.85)),
            row("d", det("bus", 0.05), det("person", 0.5), det("car", 0.85)),
        ]
    )
    spec = query(
        {"mid": "vehicle", "one": "vehicle", "two": "vehicle"},
        ["mid", "between", "one", "two"],
    )
    groups = {
        "mid": ["car", "truck"],
        "one": ["car", "bus", "truck"],
        "two": ["car", "bus"],
    }
    expected = {}
    for choices in product(*groups.values()):
        concrete = query(dict(zip(groups, choices, strict=True)), *spec.relations)
        for hit in index.search(concrete):
            expected[hit.image_id] = max(expected.get(hit.image_id, 0), hit.score)
    matches = index.search_groups(spec, groups, limit=None)
    assert [(hit.image_id, hit.score) for hit, _ in matches] == sorted(
        expected.items(), key=lambda item: (-item[1], item[0])
    )
    assert [hit.image_id for hit, _ in matches] == ["a", "b"]
    for hit, labels in matches:
        assert labels["mid"] == "truck"
        assert labels["one"] in groups["one"] and labels["two"] in groups["two"]
        assert len(set(hit.boxes.values())) == 3
    assert index.search_groups(spec, groups, limit=1) == matches[:1]
    assert index.search_groups(spec, {**groups, "mid": []}) == []


def test_preferred_object_rows_filter_nonmatches_then_append_remaining_detections():
    index = SceneIndex.build(
        [
            row("a", det("person", 0.5, conf=0.8)),
            row("b", det("car", 0.1)),
            row("c", det("person", 0.5, conf=0.3)),
            row("d", det("person", 0.5, conf=0.7)),
        ]
    )

    def ids(limit, preferred):
        return [
            h.image_id
            for h, _ in index.search_objects(
                ["person"], limit, preferred_rows=preferred
            )
        ]

    assert ids(3, [1, 2]) == ["c", "a", "d"]
    assert ids(2, [3, 1, 2, 0]) == ["d", "c"]
    assert ids(1, []) == ["a"]
    assert ids(0, [2]) == []
    for invalid in ([4], [-1], [[1]], [2, 2], [1.5]):
        with pytest.raises(ValueError, match="row"):
            ids(1, invalid)
