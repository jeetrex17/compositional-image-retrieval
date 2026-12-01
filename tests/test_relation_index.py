from dataclasses import asdict

import numpy as np
import pytest

from cir.relation_index import RelationIndex


def det(label, score, box):
    return {"label": label, "score": score, "box": box}


def row(image_id, *detections):
    return {"image_id": image_id, "detections": list(detections)}


LEFT, RIGHT, TOP = (
    [0.05, 0.5, 0.25, 0.8],
    [0.7, 0.5, 0.95, 0.8],
    [0.05, 0.05, 0.25, 0.2],
)


@pytest.fixture
def index():
    return RelationIndex.build(
        [
            row("right", det("dog", 0.81, RIGHT), det("cup", 1, LEFT)),
            row("left", det("cup", 1, RIGHT), det("dog", 0.81, LEFT)),
            row("empty"),
        ],
        bytes_per_image=24,
    )


@pytest.mark.parametrize("method", ["regions", "pairs"])
def test_rank_and_ground_roles(index, method):
    hits = index.search("dog", "left", "cup", method=method)
    assert [h.image_id for h in hits] == ["left", "empty", "right"]
    assert hits[0].score == pytest.approx(0.9, abs=0.002)
    assert hits[0].subject_box == pytest.approx(LEFT, abs=0.002)
    assert hits[0].object_box == pytest.approx(RIGHT, abs=0.002)
    assert all(h.subject_box is None and h.object_box is None for h in hits[1:])
    expected = index.scores("cup", "right", "dog", method=method)
    np.testing.assert_array_equal(
        index.scores("dog", "left", "cup", method=method), expected
    )
    assert (
        index.search("cup", "left", "dog", method=method, limit=1)[0].image_id
        == "right"
    )
    assert index.search("cup", "above", "dog", method=method)[0].score == 0


def test_bag_actual_storage_and_unknown_objects(index):
    assert index.labels == ("cup", "dog")
    assert index.image_ids == ("empty", "left", "right")
    assert {index.nbytes(m) for m in ("pairs", "regions", "bag")} == {3 * 24}
    np.testing.assert_array_equal(
        index.scores("dog", "above", "cup", "bag"),
        index.scores("cup", "left", "dog", "bag"),
    )
    assert index.scores("dog", "left", "dog", "bag").max() == 0
    assert index.scores("umbrella", "left", "dog").max() == 0
    assert index.search("dog", "left", "cup", limit=0) == []


def test_storage_selection_and_vertical_same_category():
    detections = [
        det("dog", 1, LEFT),
        det("dog", 0.95, RIGHT),
        det("dog", 0.90, RIGHT),
        det("cup", 0.80, TOP),
    ]
    idx = RelationIndex.build([row("d", *detections)], bytes_per_image=24)
    for method in ("pairs", "regions"):
        assert idx.scores("dog", "left", "dog", method)[0] > 0
        assert idx.scores("cup", "above", "dog", method)[0] > 0
        assert idx.scores("dog", "below", "cup", method)[0] > 0
    reversed_idx = RelationIndex.build(
        [row("d", *reversed(detections))], bytes_per_image=24
    )
    assert idx.search("dog", "left", "dog") == reversed_idx.search("dog", "left", "dog")


def test_tiny_boxes_and_ambiguous_positions():
    idx = RelationIndex.build(
        [
            row(
                "tiny",
                det("a", 1, [0.001, 0.001, 0.0011, 0.0011]),
                det("b", 1, [0.5, 0.5, 0.6, 0.6]),
            )
        ]
    )
    for method in ("pairs", "regions"):
        assert idx.scores("a", "left", "b", method)[0] > 0
    idx = RelationIndex.build(
        [row("overlap", det("a", 1, [0, 0, 0.8, 0.5]), det("b", 1, [0.2, 0, 1, 0.5]))]
    )
    assert idx.scores("a", "left", "b")[0] == pytest.approx(0.25, abs=0.01)


def test_persistence(index, tmp_path):
    path = tmp_path / "compact.npz"
    index.save(path)
    with pytest.raises(FileExistsError):
        index.save(path)
    other = RelationIndex.load(path)
    for method in ("pairs", "regions", "bag"):
        assert [asdict(h) for h in index.search("cup", "right", "dog", method)] == [
            asdict(h) for h in other.search("cup", "right", "dog", method)
        ]
    broken = tmp_path / "broken.npz"
    np.savez(broken, version=100)
    with pytest.raises(ValueError):
        RelationIndex.load(broken)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [row("a"), row("a")],
        [row("")],
        [row("x", det("", 1, LEFT))],
        [row("a", det("cat", np.nan, LEFT))],
        [row("a", det("cat", 1, [1, 0, 0, 1]))],
        [row("a", det("cat", 1, [0, 0, 1, 2]))],
    ],
)
def test_invalid_detections(rows):
    with pytest.raises(ValueError):
        RelationIndex.build(rows)


def test_invalid_arguments(index):
    for size in (-1, 13, 0):
        with pytest.raises(ValueError):
            RelationIndex.build([row("a")], bytes_per_image=size)
    for s, r, o, m in [
        ("dog", "over", "cup", "regions"),
        ("", "left", "cup", "bag"),
        ("dog", "left", "cat", "clip"),
    ]:
        with pytest.raises(ValueError):
            index.scores(s, r, o, m)
    with pytest.raises(ValueError):
        index.search("cup", "right", "dog", limit=-1)


def test_exhaustive_equal_payload_scores_match_independent_join():
    rng = np.random.default_rng(907)
    rows = []
    for image in range(9):
        detections = []
        for label in ["cup", "cup", "dog", "car"]:
            xy = rng.uniform(0, 0.7, 2)
            box = np.r_[xy, xy + rng.uniform(0.07, 0.29, 2)]
            detections.append(det(label, rng.uniform(0.2, 1.0), box.tolist()))
        rows.append(row(str(image), *detections))
    idx = RelationIndex.build(rows, bytes_per_image=72)  # six pairs cover four boxes
    for subject in idx.labels:
        for obj in idx.labels:
            for direction in ("above", "below", "left", "right"):
                axis = 1 if direction in ("above", "below") else 0
                sign = -1 if direction in ("right", "below") else 1
                expected = []
                for entry in rows:
                    best = 0.0
                    for i, first in enumerate(entry["detections"]):
                        for j, second in enumerate(entry["detections"]):
                            if (
                                i == j
                                or first["label"] != subject
                                or second["label"] != obj
                            ):
                                continue
                            a, b = [
                                np.rint(255 * np.array(d["box"]))
                                for d in (first, second)
                            ]
                            confidence = (
                                np.sqrt(
                                    round(255 * first["score"])
                                    * round(255 * second["score"])
                                )
                                / 255
                            )
                            delta = (
                                (b[axis] + b[axis + 2]) - (a[axis] + a[axis + 2])
                            ) * sign
                            width = (b[axis + 2] - b[axis]) + (a[axis + 2] - a[axis])
                            best = max(best, confidence * np.clip(delta / width, 0, 1))
                    expected.append(best)
                for method in ("pairs", "regions"):
                    np.testing.assert_allclose(
                        idx.scores(subject, direction, obj, method), expected, rtol=1e-6
                    )
