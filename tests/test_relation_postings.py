from itertools import product

import numpy as np
import pytest

from cir.relation_index import DIRECTIONS, RelationIndex
from cir.relation_postings import CategoryPostings, SpatialPostings


def test_all_postings_reproduce_exhaustive_topk_including_ties():
    rng = np.random.default_rng(2026)
    rows = []
    for image in range(25):
        detections = []
        for i in range(image % 7):
            x, y = rng.uniform(0, 0.75, 2)
            detections.append(
                dict(
                    label=("dog", "cup", "box")[i % 3],
                    score=0.8,
                    box=[x, y, x + 0.2, y + 0.2],
                )
            )
        rows.append(dict(image_id=f"{image:02}", detections=detections))
    idx = RelationIndex.build(rows, bytes_per_image=36)
    for method in ("regions", "pairs"):
        table = SpatialPostings.build(idx, method)
        candidates = CategoryPostings.build(idx, method)
        assert table.nbytes > 0 and candidates.nbytes > 0
        for s, r, o in product((*idx.labels, "missing"), DIRECTIONS, idx.labels):
            scores = idx.scores(s, r, o, method)
            order = np.argsort(-scores, kind="stable")
            order = order[scores[order] > 0][:4]
            for engine in (table, candidates):
                hits, values = engine.top(s, r, o, 4)
                np.testing.assert_array_equal(hits, order)
                np.testing.assert_array_equal(values, scores[order])
        with pytest.raises(ValueError):
            table.top("dog", "near", "cup", 10)


def test_empty_dictionary_and_no_detections():
    idx = RelationIndex.build([dict(image_id="empty", detections=[])])
    for cls in (SpatialPostings, CategoryPostings):
        engine = cls.build(idx, "regions")
        assert not len(engine.top("cat", "right", "dog", 10)[0])
        with pytest.raises(ValueError):
            engine.top("cat", "right", "dog", 0)
