from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from cir.search import SearchIndex
from cir.web import create_app


def test_holding_search_requires_pixel_evidence_and_reuses_it(tmp_path):
    calls = []

    class Detector:
        def detect(self, images, object_term):
            calls.append(object_term)
            outputs = []
            for image in images:
                hand = [0.28, 0.45, 0.38, 0.55]
                person = {
                    "label": "person",
                    "score": 0.97,
                    "box": [0.1, 0.1, 0.68, 0.95],
                }
                if image.getpixel((0, 0))[0] > 200:
                    person["wrists"] = [
                        {"side": "right", "point": [0.32, 0.50], "score": 0.99}
                    ]
                outputs.append(
                    [
                        person,
                        {"label": "hand", "score": 0.82, "box": hand},
                        {
                            "label": "object",
                            "score": 0.77,
                            "box": [0.34, 0.48, 0.42, 0.53],
                        },
                    ]
                )
            return outputs

    photos = {}
    for i, color in [(1, "white"), (2, "black")]:
        photos[i] = tmp_path / f"{i}.png"
        Image.new("RGB", (100, 100), color).save(photos[i])
    index = SearchIndex.build([1, 2], np.eye(2))
    encoder = SimpleNamespace(encode_texts=lambda _: np.array([[0.0, 1.0]]))
    app = create_app(
        SimpleNamespace(images=photos, captions=()),
        index,
        encoder,
        holding_detector_factory=Detector,
    )
    with TestClient(app) as client:
        params = {"q": "a person holding a pen"}
        for route in ["/api/search", "/api/scenes/search"]:
            response = client.get(route, params=params)
            assert response.status_code == 200
            data = response.json()
            assert data["holding"]["object"] == "pen"
            assert data["results"][0]["similarity_score"] == 0.0
            assert "wrist" in data["interpretation"].lower()
            assert data["results"][0]["wrist"] == [0.32, 0.50]
            assert data["candidate_count"] == data["image_count"] == 2
            assert [r["image_id"] for r in data["results"]] == [1]
            evidence = data["results"][0]["evidence"]
            assert set(evidence) == {"person", "hand", "object"}
            assert evidence["object"]["label"] == "pen"
        assert len(calls) <= 2
        calls_before = list(calls)
        dense = client.get(
            "/api/search", params={**params, "method": "similarity"}
        ).json()
        assert "holding" not in dense and calls == calls_before


def test_detector_failure_can_be_retried_and_empty_is_reported(tmp_path):
    path = tmp_path / "1.png"
    Image.new("RGB", (10, 10)).save(path)
    calls = []

    class Detector:
        def detect(self, images, object_term):
            calls.append(object_term)
            if len(calls) == 1:
                raise RuntimeError("private runtime diagnostic")
            return [[] for _ in images]

    client = TestClient(
        create_app(
            SimpleNamespace(images={1: path}, captions=()),
            SearchIndex.build([1], [[1.0]]),
            SimpleNamespace(encode_texts=lambda _: [[1.0]]),
            holding_detector_factory=Detector,
        )
    )
    params = {"q": "a person holding a pen"}
    error = client.get("/api/search", params=params)
    assert error.status_code == 503 and "private" not in error.text
    response = client.get("/api/search", params=params)
    assert response.status_code == 200
    assert response.json()["results"] == [] and response.json()["candidate_count"] == 1


def test_strong_scene_conflicts_abstain_without_losing_alternate_objects(tmp_path):
    from cir.scene_index import SceneIndex

    contact = [0.34, 0.48, 0.42, 0.53]
    nearby = [0.30, 0.465, 0.35, 0.50]
    photos = {}
    for i in [1, 2, 3]:
        photos[i] = tmp_path / f"{i:012d}.png"
        Image.new("RGB", (100, 100), (i, 0, 0)).save(photos[i])
    scenes = SceneIndex.build(
        [
            {
                "image_id": f"{i:012d}.jpg",
                "detections": [{"label": "cell phone", "score": score, "box": contact}],
            }
            for i, score in ((1, 0.93), (2, 0.93), (3, 0.5))
        ]
    )

    class Detector:
        def detect(self, images, object_term):
            items = [
                {
                    "label": "person",
                    "score": 0.98,
                    "box": [0.1, 0.1, 0.68, 0.95],
                    "wrists": [{"point": [0.32, 0.50], "score": 0.99}],
                },
                {"label": "hand", "score": 0.9, "box": [0.28, 0.45, 0.38, 0.55]},
                {"label": "object", "score": 0.9, "box": contact},
            ]
            if images[0].getpixel((0, 0))[0] == 2:
                items.append({"label": "object", "score": 0.7, "box": nearby})
            return [items]

    app = create_app(
        SimpleNamespace(images=photos, captions=()),
        SearchIndex.build([1, 2, 3], np.eye(3)),
        SimpleNamespace(encode_texts=lambda _: [[1.0, 0.0, 0.0]]),
        scenes=scenes,
        holding_detector_factory=Detector,
    )
    with TestClient(app) as client:

        def search(term):
            return client.get(
                "/api/search", params={"q": f"a person holding a {term}"}
            ).json()

        pen = search("pen")
        assert pen["conflict_image_count"] == 2
        rows = {r["image_id"]: r for r in pen["results"]}
        assert set(rows) == {2, 3}
        assert rows[2]["evidence"]["object"]["box"] == nearby
        assert "disagree" in pen["interpretation"].lower()
        for term in ("cell phone", "mobile phone", "black mobile phone"):
            data = search(term)
            assert data["conflict_image_count"] == 0
            assert {r["image_id"] for r in data["results"]} == {1, 2, 3}
