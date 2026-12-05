import json
from zipfile import ZipFile

import pytest

from cir.coco import Caption
from cir.holding_candidates import HoldingCandidates


def test_selects_human_interactions_and_keeps_semantic_candidates():
    captions = [
        Caption(12, "Giraffes in a holding pen."),
        Caption(16, "A desk with a pen."),
        Caption(8, "A man at a laptop with a pen in his hand."),
        Caption(2, "A woman writes a note with a pen."),
        Caption(6, "She holds two pens above a table."),
        Caption(9, "A child hugging a penguin."),
        Caption(17, "A visitor is holding a pen."),
    ]
    selector = HoldingCandidates(captions, [2, 6, 8, 9, 10, 12, 16])
    hits = selector.select("pen", [10, 8, 9, 10, 17], limit=4)
    assert hits[0] in (2, 6, 8)
    assert 10 in hits
    assert {2, 6, 8}.issubset(hits)
    assert selector.select("pen", [], 20)[-2:] == (12, 16)
    assert 9 not in selector.select("pen", [], 20)


def test_multiword_query_matches_contiguous_tokens_and_falls_back():
    captions = [
        Caption(1, "The man holds a blue fountain pen."),
        Caption(2, "A pen falls in the fountain."),
    ]
    selector = HoldingCandidates(captions, [1, 2, 3])
    assert selector.select("Fountain Pen", [], 4) == (1,)
    assert selector.select("object .*", [3, 3, 4, 2], limit=4) == (3, 2)
    assert selector.select("fountain pen", [], 0) == ()
    with pytest.raises(ValueError):
        selector.select("pen", [], -1)


def test_archive_uses_all_captions_from_both_splits(tmp_path):
    path = tmp_path / "annotations.zip"
    with ZipFile(path, "w") as archive:
        for split, ids in (("train", [5, 9]), ("val", [3])):
            rows = [{"image_id": i, "caption": "A man holding a pen."} for i in ids]
            archive.writestr(
                f"annotations/captions_{split}2017.json",
                json.dumps({"annotations": rows}),
            )
    selector = HoldingCandidates.from_archive(path, [3, 5, 8])
    assert selector.select("pen", [], 8) == (3, 5)


def test_caption_prioritizes_holding_the_object_over_incidental_mentions():
    selector = HoldingCandidates(
        [
            Caption(1, "A man holding a cow in a pen."),
            Caption(2, "A woman stands in front of a pen holding giraffes."),
            Caption(3, "A girl holding a racket rides a horse in a pen."),
            Caption(4, "A man behind a cashier holding a red pen."),
            Caption(5, "A woman writing on paper with a pen."),
        ],
        range(1, 6),
    )
    assert set(selector.select("pen", [], 2)) == {4, 5}
