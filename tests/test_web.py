from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cir.coco import Caption
from cir.search import SearchIndex
from cir.web import create_app


class FixtureEncoder:
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        assert texts == ["a blue cup"]
        return np.array([[0, 1]], dtype=np.float32)


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    images = {image_id: tmp_path / f"{image_id}.jpg" for image_id in (13, 21, 34)}
    for image_id, color in [(13, "green"), (21, "blue"), (34, "red")]:
        Image.new("RGB", (12, 8), color=color).save(images[image_id])
    collection = SimpleNamespace(
        images=images,
        captions=(Caption(21, "A cup."), Caption(21, "A second caption.")),
    )
    index = SearchIndex.build([13, 21], np.array([[1, 0], [0, 1]], dtype=np.float32))
    return TestClient(create_app(collection, index, FixtureEncoder()))


def test_search_returns_ranked_images_with_original_captions(client: TestClient):
    response = client.get("/api/search", params={"q": " a blue cup ", "k": 1})

    assert response.status_code == 200
    assert response.json() == {
        "query": "a blue cup",
        "results": [
            {
                "image_id": 21,
                "image_url": "/images/21",
                "caption": "A cup.",
                "score": 1.0,
            },
        ],
    }


@pytest.mark.parametrize(
    ("query", "result_count"),
    [("   ", 1), ("a" * 301, 1), ("a blue cup", 0), ("a blue cup", 25)],
)
def test_search_rejects_invalid_queries(
    client: TestClient, query: str, result_count: int
):
    response = client.get("/api/search", params={"q": query, "k": result_count})

    assert response.status_code == 422


def test_gallery_preview_contains_only_indexed_images(client: TestClient):
    response = client.get("/api/gallery")

    assert response.status_code == 200
    assert response.json() == {
        "image_count": 2,
        "results": [
            {"image_id": 13, "image_url": "/images/13", "caption": None, "score": None},
            {
                "image_id": 21,
                "image_url": "/images/21",
                "caption": "A cup.",
                "score": None,
            },
        ],
    }


def test_image_endpoint_serves_only_indexed_photos(client: TestClient):
    response = client.get("/images/21")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content.startswith(b"\xff\xd8")
    assert client.get("/images/34").status_code == 404


def test_home_serves_search_page_and_dependencies(client: TestClient):
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert '<form id="search-form"' in response.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_disabled_relationship_endpoint_preserves_gallery(client):
    assert client.get("/api/relations").json()["available"] is False
    response = client.get(
        "/api/relations/search",
        params={"subject": "cup", "relation": "left", "object": "bottle"},
    )
    assert response.status_code == 503
    assert "relationship index" in response.json()["detail"].lower()
    assert client.get("/api/gallery").status_code == 200


def test_relationship_search_returns_only_grounded_hits_with_role_boxes(
    tmp_path, monkeypatch
):
    images = {n: tmp_path / f"{n:012}.jpg" for n in (13, 21)}
    collection = SimpleNamespace(images=images, captions=(Caption(21, "Two objects."),))
    index = SearchIndex.build([13, 21], np.eye(2, dtype=np.float32))
    from cir.relation_index import RelationIndex

    detections = [
        {"label": "cup", "score": 0.9, "box": [0, 0, 0.2, 0.2]},
        {"label": "bottle", "score": 0.8, "box": [0.6, 0.6, 0.8, 0.8]},
    ]
    relations = RelationIndex.build(
        [
            {"image_id": images[13].name, "detections": []},
            {"image_id": images[21].name, "detections": detections},
        ]
    )
    expected = relations.search("cup", "left", "bottle", method="regions")[0]
    box1, box2 = expected.subject_box, expected.object_box

    def no_full_scan(*args, **kwargs):
        pytest.fail("The web search must use precomputed spatial postings")

    monkeypatch.setattr(RelationIndex, "search", no_full_scan)
    client = TestClient(create_app(collection, index, FixtureEncoder(), relations))
    assert client.get("/api/relations").json() == {
        "available": True,
        "labels": ["bottle", "cup"],
        "image_count": 2,
    }
    params = {"subject": " Cup ", "relation": "left", "object": "bottle", "k": 2}
    found = client.get("/api/relations/search", params=params)
    assert found.status_code == 200
    assert found.json()["results"] == [
        {
            "image_id": 21,
            "image_url": "/images/21",
            "caption": "Two objects.",
            "score": expected.score,
            "evidence": {
                "subject": {"label": "cup", "box": list(box1)},
                "object": {"label": "bottle", "box": list(box2)},
            },
        }
    ]
    for invalid in ({"subject": "unknown"}, {"relation": "chasing"}, {"k": 25}):
        assert (
            client.get(
                "/api/relations/search", params={**params, **invalid}
            ).status_code
            == 422
        )
    assert "relationship-form" in client.get("/").text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a dog to the left of a person", ("dog", "left", "person")),
        ("the cup below the bottle", ("cup", "below", "bottle")),
        (
            "The hot dog IS to the RIGHT of a traffic light.",
            ("hot dog", "right", "traffic light"),
        ),
        ("a dog above a dog", ("dog", "above", "dog")),
        ("person above a cup and a bottle", None),
        ("dog is not left of a person", None),
        ("dog chasing a person", None),
        ("unknown right of person", None),
        ("the dog to the left of the person without a bottle", None),
    ],
)
def test_exact_spatial_phrase_parser(text, expected):
    from cir.web import parse_relation_query

    labels = ("dog", "person", "cup", "bottle", "hot dog", "traffic light")
    assert parse_relation_query(text, labels) == expected


def test_description_mode_grounded_routing_and_ordinary_fallback(tmp_path):
    from cir.relation_index import RelationIndex

    image = tmp_path / "000000000021.jpg"
    collection = SimpleNamespace(images={21: image}, captions=())
    index = SearchIndex.build([21], np.array([[0.0, 1.0]]))
    rel = RelationIndex.build(
        [
            {
                "image_id": image.name,
                "detections": [
                    {"label": "cup", "score": 0.9, "box": [0, 0, 0.2, 0.2]},
                    {"label": "bottle", "score": 0.8, "box": [0.6, 0.7, 0.9, 0.9]},
                ],
            }
        ]
    )
    app = TestClient(create_app(collection, index, FixtureEncoder(), rel))
    data = app.get("/api/search", params={"q": "the cup above a bottle"}).json()
    assert data["relationship"] == {
        "subject": "cup",
        "relation": "above",
        "object": "bottle",
    }
    assert data["results"][0]["evidence"]["subject"]["label"] == "cup"
    assert (
        app.get("/api/search", params={"q": "a blue cup"}).json()["results"][0]["score"]
        == 1
    )
    assert 'id="reverse-query"' in app.get("/").text
