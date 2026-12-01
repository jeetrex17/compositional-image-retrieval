import numpy as np
import pytest

from cir.relation_index import RelationIndex


@pytest.fixture
def index():
    left = {"label": "cup", "score": 0.9, "box": [0.1, 0.1, 0.2, 0.2]}
    right = {"label": "bottle", "score": 0.8, "box": [0.4, 0.3, 0.8, 0.9]}
    return RelationIndex.build(
        [
            {"image_id": "a", "detections": [left, right]},
            {
                "image_id": "b",
                "detections": [
                    dict(left, box=right["box"]),
                    dict(right, box=left["box"]),
                ],
            },
            {"image_id": "c", "detections": [right]},
        ]
    )


@pytest.mark.parametrize("method", ["regions", "pairs"])
def test_recover_evidence_for_only_requested_rows_in_input_order(index, method):
    expected = {
        hit.image_id: hit
        for hit in index.search("cup", "left", "bottle", method=method)
    }
    indices = np.array([2, 0, 1, 0], dtype=np.uint16)
    hits = index.evidence_for(indices, "cup", "left", "bottle", method)
    assert hits == [expected[index.image_ids[i]] for i in indices]
    assert not index.evidence_for([], "cup", "left", "bottle", method)


@pytest.mark.parametrize("bad", [[3], [-1], [True], [[0]], ["1"]])
def test_recover_evidence_rejects_invalid_ids(index, bad):
    with pytest.raises(ValueError):
        index.evidence_for(bad, "cup", "left", "bottle", "regions")
