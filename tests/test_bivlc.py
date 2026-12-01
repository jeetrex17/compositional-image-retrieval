from __future__ import annotations

import json

import numpy as np
from PIL import Image
import pytest

from cir import bivlc


def example(first, second, category="replace", subtype="rel"):
    return {
        "image": Image.new("RGB", (2, 2), color=(first, 0, 0)),
        "negative_image": Image.new("RGB", (2, 2), color=(second, 0, 0)),
        "caption": f"Caption for object {first}",
        "negative_caption": f"Caption for object {second}",
        "type": category,
        "subtype": subtype,
    }


class Encoder:
    def encode_images(self, images):
        values = {1: (3.0, 0.0), 2: (0.0, 5.0), 3: (6.0, 0.0)}
        return np.array([values[image.getpixel((0, 0))[0]] for image in images])

    def encode_texts(self, texts):
        values = {"1": (10.0, 0.0), "2": (0.0, 0.1), "3": (11.0, 0.0)}
        return np.array([values[caption[-1]] for caption in texts])


class Reranker:
    def score_pairs(self, images, texts):
        return np.array(
            [
                float(str(image.getpixel((0, 0))[0]) == caption[-1])
                for image, caption in zip(images, texts, strict=True)
            ]
        )


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ([[0.8, 0.1], [0.2, 0.7]], (1, 1, 1)),
        ([[0.9, 0.2], [0.8, 0.5]], (0, 1, 0)),
        ([[0.9, 0.8], [0.2, 0.5]], (1, 0, 0)),
        ([[0.9, 0.7], [0.1, 0.7]], (1, 0, 0)),
        ([[0.6, 0.6], [0.6, 0.6]], (0, 0, 0)),
    ],
)
def test_official_pair_rules_require_two_strictly_correct_choices(scores, expected):
    assert bivlc.pair_results(np.array([scores])).tolist() == [list(expected)]


@pytest.mark.parametrize("batch_size", [1, 2])
def test_evaluator_compares_models_on_the_same_normalized_examples(
    monkeypatch, batch_size
):
    rows = [example(1, 2), example(1, 3, category="add", subtype="obj")]
    monkeypatch.setattr(bivlc, "_load_bivlc", lambda **kwargs: iter(rows))

    report = bivlc.evaluate_bivlc(Encoder(), Reranker(), batch_size=batch_size)

    assert report["samples"] == 2
    assert report["baseline"] == {
        "text_to_image": 0.5,
        "image_to_text": 0.5,
        "group": 0.5,
    }
    assert report["reranker"] == {
        "text_to_image": 1.0,
        "image_to_text": 1.0,
        "group": 1.0,
    }
    assert report["by_category"]["add/obj"]["baseline"]["group"] == 0.0
    assert report["by_category"]["replace/rel"]["baseline"]["group"] == 1.0
    assert json.loads(json.dumps(report)) == report


def test_limit_does_not_read_more_dataset_rows(monkeypatch):
    def limited_rows():
        yield example(1, 2)
        pytest.fail("a one-row evaluation read another row")

    monkeypatch.setattr(bivlc, "_load_bivlc", lambda **kwargs: limited_rows())

    report = bivlc.evaluate_bivlc(Encoder(), limit=1, batch_size=4)

    assert report["samples"] == 1
    assert "reranker" not in report


def test_reject_empty_data(monkeypatch):
    monkeypatch.setattr(bivlc, "_load_bivlc", lambda **kwargs: iter([]))

    with pytest.raises(ValueError, match="no samples"):
        bivlc.evaluate_bivlc(Encoder())


@pytest.mark.parametrize("options", [{"limit": 0}, {"batch_size": 0}])
def test_reject_nonpositive_limits_before_loading_data(options):
    with pytest.raises(ValueError, match="positive"):
        bivlc.evaluate_bivlc(Encoder(), **options)


def test_viewer_smoke_reads_matching_revision_and_scores_returned_pairs(monkeypatch):
    from io import BytesIO

    row = example(1, 2)
    photos = {}
    for key in ("image", "negative_image"):
        location = f"https://datasets-server.huggingface.co/assets/{key}.png"
        content = BytesIO()
        row[key].save(content, format="PNG")
        photos[location] = content.getvalue()
        row[key] = {"src": location}

    def fixture_response(url, timeout):
        if url.endswith("/api/datasets/imirandam/BiVLC"):
            return BytesIO(json.dumps({"sha": bivlc.BIVLC_REVISION}).encode())
        if url.startswith("https://datasets-server.huggingface.co/rows?"):
            assert "length=1" in url
            return BytesIO(json.dumps({"rows": [{"row_idx": 0, "row": row}]}).encode())
        return BytesIO(photos[url])

    monkeypatch.setattr(bivlc, "urlopen", fixture_response, raising=False)

    report = bivlc.evaluate_bivlc(Encoder(), limit=1, viewer=True)

    assert report["source"] == "dataset_viewer"
    assert report["samples"] == 1
    assert report["baseline"]["text_to_image"] == 1


def test_viewer_smoke_refuses_to_score_a_different_revision(monkeypatch):
    from io import BytesIO

    monkeypatch.setattr(
        bivlc,
        "urlopen",
        lambda url, timeout: BytesIO(b'{"sha":"newer"}'),
        raising=False,
    )
    with pytest.raises(ValueError, match="revision"):
        bivlc.evaluate_bivlc(Encoder(), limit=1, viewer=True)


def test_raw_reranker_matrices_keep_source_and_caption_order():
    class OrderedReranker:
        def score_pairs(self, images, texts):
            assert images == [1, 1, 2, 2, 3, 3, 4, 4]
            assert texts == ["a", "b", "a", "b", "c", "d", "c", "d"]
            return np.arange(8)

    assert bivlc.reranker_pair_scores(
        OrderedReranker(), [1, 2, 3, 4], ["a", "b", "c", "d"]
    ).tolist() == [[[0, 1], [2, 3]], [[4, 5], [6, 7]]]
