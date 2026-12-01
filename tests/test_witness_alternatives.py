import numpy as np

from cir.voc_transfer import AnnotationBox
from cir.witness_alternatives import compatible_slots


def test_search_all_slots_finds_lower_scored_chain_keeps_instances_distinct():
    gold = [
        AnnotationBox("car", (0, 0, 0.2, 0.2), (0.1, 0.1)),
        AnnotationBox("person", (0.45, 0, 0.55, 0.2), (0.5, 0.1)),
        AnnotationBox("car", (0.8, 0, 1, 0.2), (0.9, 0.1)),
    ]
    matrix = np.array(
        [
            [1, 240, 0, 0, 51, 51],
            [2, 255, 85, 0, 95, 51],
            [2, 128, 115, 0, 140, 51],
            [1, 240, 204, 0, 255, 51],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    key = ["car", "person", "car", "horizontal"]
    assert compatible_slots(key, matrix, ("car", "person"), gold) == (0, 2, 3)
    assert compatible_slots(key, matrix[[0, 1, 3]], ("car", "person"), gold) is None
    assert compatible_slots(key, matrix[[0, 2, 4]], ("car", "person"), gold) is None
    assert (
        compatible_slots([*key[:3], "vertical"], matrix, ("car", "person"), gold)
        is None
    )


def test_zero_confidence_candidate_cannot_support_positive_chain():
    from cir.scene_index import SceneIndex

    gold = [
        AnnotationBox(x, (a, 0, a + 0.1, 0.1), (a + 0.05, 0.05))
        for x, a in zip("abc", [0.1, 0.4, 0.8])
    ]
    idx = SceneIndex.build(
        [
            {
                "image_id": "1.jpg",
                "detections": [
                    {"label": g.label, "score": int(g.label != "b"), "box": g.box}
                    for g in gold
                ],
            }
        ]
    )
    assert (
        compatible_slots(
            ["a", "b", "c", "horizontal"], idx._regions[0], idx.labels, gold
        )
        is None
    )
