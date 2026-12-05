from hashlib import sha256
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
        assert texts in (["a blue cup"], ["cup left of bottle"], ["the cup above a bottle"])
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
        "image_count": 2,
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
    assert response.headers["cache-control"] == "no-cache"
    for asset in ("app.js", "style.css"):
        content = client.get(f"/static/{asset}").content
        version = sha256(content).hexdigest()[:16]
        assert f'/static/{asset}?v={version}"' in response.text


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
            "similarity_score": 1.0,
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


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("a bike on the right side of a human being", ("bicycle", "right", "person")),
        ("a cup underneath the table", ("cup", "below", "table")),
        ("a small cup under the table", None),
        ("two bikes left of a human", None),
    ],
)
def test_direction_paraphrases_preserve_every_requested_constraint(query, expected):
    from cir.web import parse_relation_query

    assert (
        parse_relation_query(query, ("bicycle", "person", "cup", "table")) == expected
    )


def test_expanded_vocabulary_ranks_full_wording_with_concrete_boxes(tmp_path):
    from cir.scene_index import SceneIndex

    wording = []

    class Encoder:
        def encode_texts(self, texts):
            wording.extend(texts)
            return np.array([[0, 1]], dtype=np.float32)

    def row(i, nouns):
        return {
            "image_id": f"{i:012}.jpg",
            "detections": [
                {"label": noun, "score": 1, "box": [j * 0.32, 0, j * 0.32 + 0.2, 0.4]}
                for j, noun in enumerate(nouns)
            ],
        }

    rows = [
        row(1, ("car", "person", "car")),
        row(2, ("truck", "person", "bus")),
        row(3, ("person", "dog", "bus")),
    ]
    images = {i: tmp_path / row_["image_id"] for i, row_ in enumerate(rows, 1)}
    gallery = SearchIndex.build([1, 2, 3], np.array([[1, 0], [0, 1], [0, 1]]))
    app = create_app(
        SimpleNamespace(images=images, captions=()),
        gallery,
        Encoder(),
        scenes=SceneIndex.build(rows),
    )
    with TestClient(app) as client:
        q = "a woman between two vehicles"
        data = client.get("/api/search", params={"q": q, "k": 1}).json()
        assert data["scene"]["objects"]["first"] == "woman"
        assert "person" in data["interpretation"].lower()
        assert [r["image_id"] for r in data["results"]] == [2]
        assert {v["label"] for v in data["results"][0]["evidence"].values()} == {
            "truck",
            "person",
            "bus",
        }
        assert wording == [q]
        q = "a vehicle left of a man"
        data = client.get("/api/search", params={"q": q}).json()
        assert [r["image_id"] for r in data["results"]] == [2, 1]
        assert data["relationship"]["subject"] == "vehicle"
        assert [r["evidence"]["subject"]["label"] for r in data["results"]] == [
            "truck",
            "car",
        ]
        assert wording == ["a woman between two vehicles", q]
        data = client.get(
            "/api/search", params={"q": "an automobile left of a person"}
        ).json()
        assert [r["image_id"] for r in data["results"]] == [1]
        q = "a woman"
        data = client.get("/api/search", params={"q": q}).json()
        assert data["object_query"] == "woman"
        assert data["results"][0]["evidence"]["subject"]["label"] == "person"
        assert data["results"][0]["similarity_score"] == 1
        assert wording[-1] == q
        data = client.get("/api/search", params={"q": "a vehicle"}).json()
        assert data["object_query"] == "vehicle"
        assert {r["evidence"]["subject"]["label"] for r in data["results"]} <= {
            "car",
            "truck",
            "bus",
        }


def test_vehicle_between_vehicles_keeps_geometry_for_all_eight_classes(tmp_path):
    from cir.scene_index import SceneIndex

    labels = (
        "car",
        "truck",
        "bus",
        "motorcycle",
        "bicycle",
        "train",
        "boat",
        "airplane",
    )
    boxes = [
        {"label": noun, "score": 1, "box": [j / 8, 0, j / 8 + 0.1, 0.5]}
        for j, noun in enumerate(labels)
    ]
    scenes = SceneIndex.build([{"image_id": "000000000001.jpg", "detections": boxes}])
    index = SearchIndex.build([1], np.array([[0, 1]]))
    with TestClient(
        create_app(
            SimpleNamespace(images={1: tmp_path / "000000000001.jpg"}, captions=()),
            index,
            None,
            scenes=scenes,
        )
    ) as client:
        data = client.get(
            "/api/search", params={"q": "a vehicle between two vehicles"}
        ).json()
        evidence = data["results"][0]["evidence"]
        assert len({entry["label"] for entry in evidence.values()}) == 3


def test_object_wording_reaches_eligible_photos_beyond_confidence_ties(tmp_path):
    from cir.scene_index import SceneIndex

    ids = list(range(1, 272))
    val_ids = ids[:-1]
    names = {i: tmp_path / f"{i:012d}.jpg" for i in ids}
    names[271].write_bytes(b"scene-only preview")
    scene = SceneIndex.build(
        [
            {
                "image_id": path.name,
                "detections": [
                    {
                        "label": "dog" if i == 269 else "person",
                        "score": 1,
                        "box": [0, 0, 0.4, 0.4],
                    }
                ],
            }
            for i, path in names.items()
        ]
    )
    vectors = [[1, 0] if i < 269 else [0, 1] for i in val_ids]
    index = SearchIndex.build(val_ids, vectors)

    class Encoder:
        def encode_texts(self, texts):
            assert texts == ["a woman"]
            return np.array([[0, 1]], np.float32)

    app = create_app(
        SimpleNamespace(images={i: names[i] for i in val_ids}, captions=()),
        index,
        Encoder(),
        scenes=scene,
        scene_images=tmp_path,
    )
    with TestClient(app) as client:
        data = client.get("/api/search", params={"q": "a woman", "k": 1}).json()
        assert data["results"][0]["image_id"] == 270
        assert data["results"][0]["similarity_score"] == 1
    partial_scene = SceneIndex.build(
        [
            {
                "image_id": names[i].name,
                "detections": [
                    {
                        "label": "person",
                        "box": [0, 0, 0.4, 0.4],
                        "score": 0.6 if i == 270 else 1,
                    }
                ],
            }
            for i in (270, 271)
        ]
    )
    app = create_app(
        SimpleNamespace(images={i: names[i] for i in val_ids}, captions=()),
        index,
        Encoder(),
        scenes=partial_scene,
        scene_images=tmp_path,
    )
    with TestClient(app) as client:
        rows = client.get("/api/search", params={"q": "a woman", "k": 2}).json()[
            "results"
        ]
        assert [row["image_id"] for row in rows] == [270, 271]
        assert rows[0]["score"] < rows[1]["score"]
        assert rows[0]["similarity_score"] == 1 and "similarity_score" not in rows[1]


def test_model_category_linking_preserves_evidence_and_full_query(tmp_path):
    from cir.scene_index import SceneIndex

    class Vocabulary:
        def resolve(self, noun, labels):
            if noun in {"roadster", "saloon"}:
                return "car"
            if noun == "hounds":
                return "dog"
            return None

    seen = []

    class Encoder:
        def encode_texts(self, texts):
            seen.extend(texts)
            return np.array([[0, 1]])

    detections = [
        dict(label=label, score=1, box=[x, 0, x + 0.1, 0.6])
        for x, label in [(0.1, "dog"), (0.4, "car"), (0.7, "dog")]
    ]
    name = "000000000001.jpg"
    app = create_app(
        SimpleNamespace(images={1: tmp_path / name}, captions=()),
        SearchIndex.build([1], [[0, 1]]),
        Encoder(),
        scenes=SceneIndex.build([dict(image_id=name, detections=detections)]),
        semantic_vocabulary=Vocabulary(),
    )
    with TestClient(app) as client:
        for query, field, count in [
            ("a roadster", "object_query", 1),
            ("a roadster left of a dog", "relationship", 2),
            ("a roadster between two hounds", "scene", 3),
            ("a dog left of a roadster with a dog right of that same car", "scene", 3),
        ]:
            data = client.get("/api/search", params={"q": query}).json()
            assert field in data and seen[-1] == query
            assert data["inferred_categories"]["roadster"] == "car"
            assert "roadster" in data["interpretation"]
            assert len(data["results"][0]["evidence"]) == count
            assert data["results"][0]["similarity_score"] == 1
        for query in (
            "a roadster left of an unrecognized term",
            "a roadster between two clouds",
            "a dog left of a roadster with a dog right of that same saloon",
        ):
            data = client.get("/api/search", params={"q": query}).json()
            if "unrecognized term" in query:
                assert "unrecognized term" in data["interpretation"]
            assert "inferred_categories" not in data
            assert "evidence" not in data["results"][0]
            assert seen[-1] == query
        data = client.get(
            "/api/search", params={"q": "roadster", "method": "similarity"}
        ).json()
        assert "inferred_categories" not in data
