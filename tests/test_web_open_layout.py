from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image

from cir.coco import Caption
from cir.search import SearchIndex
from cir.web import create_app


def test_layout_detector_uses_named_objects_geometry_cache_and_explicit_retry(tmp_path):
    calls = []

    class Detector:
        def detect_objects(self, images, terms):
            calls.append(tuple(terms))
            x = 0.39 if images[0].getpixel((0, 0))[0] else 0.9
            return [
                [
                    {"label": "person", "score": 0.87, "box": [0.15, 0.3, 0.37, 0.65]},
                    {
                        "label": "potty box",
                        "score": 0.75,
                        "box": [x, 0.45, x + 0.08, 0.64],
                    },
                ]
            ]

    images = {}
    for i, color in [(10, "black"), (20, "white")]:
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (100, 100), color).save(path)
        images[i] = path
    client = TestClient(
        create_app(
            SimpleNamespace(images=images, captions=()),
            SearchIndex.build(list(images), [[1.0, 0.5], [1.0, 0.3]]),
            SimpleNamespace(encode_texts=lambda texts: [[1.0, 0.0] for _ in texts]),
            layout_detector_factory=Detector,
        )
    )
    for endpoint in ("/api/search", "/api/scenes/search"):
        r = client.get(endpoint, params={"q": "human next to potty box"})
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["image_count"] == data["candidate_count"] == 2
        assert data["open_layout"]["objects"]["object"] == "potty box"
        assert [row["image_id"] for row in data["results"]] == [20]
        assert 0.95 < data["results"][0]["similarity_score"] < 0.96
        boxes = data["results"][0]["evidence"]
        assert {v["label"] for v in boxes.values()} == {"person", "potty box"}
    assert len(calls) == 2
    dense = client.get(
        "/api/search", params={"q": "human next to potty box", "method": "similarity"}
    ).json()
    assert "open_layout" not in dense and len(calls) == 2


def test_layout_errors_are_distinct_from_verified_empty(tmp_path):
    class Detector:
        def detect_objects(self, images, terms):
            if not hasattr(self, "retried"):
                self.retried = True
                raise RuntimeError("secret error")
            return [[] for _ in images]

    path = tmp_path / "x.png"
    Image.new("RGB", (8, 8)).save(path)
    client = TestClient(
        create_app(
            SimpleNamespace(images={21: path}, captions=()),
            SearchIndex.build([21], [[1]]),
            SimpleNamespace(encode_texts=lambda texts: [[1] for _ in texts]),
            layout_detector_factory=Detector,
        )
    )
    q = {"q": "pen left of a mug"}
    error = client.get("/api/search", params=q)
    assert error.status_code == 503 and "secret" not in error.text
    data = client.get("/api/search", params=q).json()
    assert data["candidate_count"] == 1 and data["results"] == []


def test_pixel_verifiers_shortlist_by_query_and_rank_before_truncation(tmp_path):
    visited = []

    class Detector:
        def object_score(self, image):
            image_id = image.getpixel((0, 0))[0]
            visited.append(image_id)
            return 0.95 if image_id in (1, 13, 14) else 0.6

        def detect_objects(self, images, terms):
            return [
                [
                    {
                        "label": "pen",
                        "score": self.object_score(images[0]),
                        "box": [0.1, 0.2, 0.2, 0.4],
                    },
                    {"label": "notebook", "score": 1, "box": [0.5, 0.2, 0.8, 0.4]},
                ]
            ]

        def detect(self, images, term):
            return [
                [
                    {
                        "label": "person",
                        "score": 1,
                        "box": [0.1, 0.1, 0.68, 0.95],
                        "wrists": [{"point": [0.32, 0.50], "score": 1}],
                    },
                    {"label": "hand", "score": 1, "box": [0.28, 0.45, 0.38, 0.55]},
                    {
                        "label": "object",
                        "score": self.object_score(images[0]),
                        "box": [0.34, 0.48, 0.42, 0.53],
                    },
                ]
            ]

    images = {}
    for i in range(1, 26):
        images[i] = tmp_path / f"{i}.png"
        Image.new("RGB", (10, 10), (i, 0, 0)).save(images[i])
    index = SearchIndex.build(list(images), [[i, 26 - i] for i in images])
    queries = ("pen left of a notebook", "a person holding a pen")
    encoder = SimpleNamespace(
        encode_texts=lambda texts: [[1, 0] if t in queries else [0, 1] for t in texts]
    )
    with TestClient(
        create_app(
            SimpleNamespace(
                images=images, captions=[Caption(1, "A person holding a pen")]
            ),
            index,
            encoder,
            holding_detector_factory=Detector,
        )
    ) as client:
        for query in queries:
            visited.clear()
            response = client.get("/api/search", params={"q": query, "k": 1})
            assert response.status_code == 200, response.text
            assert sorted(visited) == list(range(2, 26))
            (row,) = response.json()["results"]
            assert row["image_id"] == 14


def test_layout_only_cli_accepts_a_detector_without_pose(tmp_path):
    from cir.cli import make_parser

    model = tmp_path / "grounding"
    args = make_parser().parse_args(["serve", "--layout-model", str(model)])
    assert args.layout_model == model and args.holding_model is None
