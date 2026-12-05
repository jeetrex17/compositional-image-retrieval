from types import SimpleNamespace

from fastapi.testclient import TestClient
from cir.scene_index import SceneIndex
from cir.search import SearchIndex
from cir.web import create_app


def test_counted_support_filters_wrong_top_result_and_can_retry_similarity(tmp_path):
    bench = dict(label="bench", score=0.99, box=[0.05, 0.52, 0.95, 0.83])
    p1 = dict(label="person", score=0.97, box=[0.17, 0.25, 0.42, 0.90])
    p2 = dict(label="person", score=0.96, box=[0.52, 0.25, 0.77, 0.90])
    images = {i: tmp_path / f"{i:012d}.jpg" for i in [1, 2, 3]}
    scenes = SceneIndex.build(
        [
            dict(image_id=images[i].name, detections=d)
            for i, d in [(1, [bench, p1]), (2, [bench, p1, p2]), (3, [bench])]
        ]
    )
    index = SearchIndex.build(list(images), [[1, 0], [0.9, 0.1], [0.7, 0.3]])
    encoder = SimpleNamespace(encode_texts=lambda texts: [[1, 0] for _ in texts])
    with TestClient(
        create_app(
            SimpleNamespace(images=images, captions=()), index, encoder, scenes=scenes
        )
    ) as client:
        q = {"q": "two people on a bench"}
        for endpoint in ["/api/search", "/api/scenes/search"]:
            res = client.get(endpoint, params=q)
            assert res.status_code == 200, res.text
            body = res.json()
            assert body["candidate_count"] == 3
            assert [row["image_id"] for row in body["results"]] == [2]
            assert sorted(
                e["label"] for e in body["results"][0]["evidence"].values()
            ) == ["bench", "person", "person"]
            assert body["results"][0]["similarity_score"] > 0.9
        retry = client.get("/api/search", params={**q, "method": "similarity"}).json()
        assert retry["results"][0]["image_id"] == 1
        assert "evidence" not in retry["results"][0]
        empty = client.get(
            "/api/search", params={"q": "three people on a bench"}
        ).json()
        assert empty["results"] == [] and empty["candidate_count"] == 3


def test_counted_relation_score_precedes_cosine_and_ties_use_cosine(tmp_path):
    images = {i: tmp_path / f"{i:012}.jpg" for i in (1, 2, 3)}
    scenes = SceneIndex.build(
        [
            {
                "image_id": path.name,
                "detections": [
                    dict(label="bench", score=confidence, box=[0.05, 0.52, 0.95, 0.83]),
                    dict(label="person", score=0.99, box=[0.17, 0.25, 0.42, 0.90]),
                    dict(label="person", score=0.99, box=[0.52, 0.25, 0.77, 0.90]),
                ],
            }
            for (i, path), confidence in zip(
                images.items(), [0.7, 0.95, 0.95], strict=True
            )
        ]
    )
    app = create_app(
        SimpleNamespace(images=images, captions=()),
        SearchIndex.build(list(images), [[1, 0], [0.6, 0.8], [0.8, 0.6]]),
        SimpleNamespace(encode_texts=lambda texts: [[1, 0] for _ in texts]),
        scenes=scenes,
    )
    with TestClient(app) as client:
        q = {"q": "two people on a bench", "k": 2}
        rows = client.get("/api/search", params=q).json()["results"]
        assert [row["image_id"] for row in rows] == [3, 2]
        assert rows[0]["score"] == rows[1]["score"]
        dense = client.get("/api/search", params={**q, "method": "similarity"}).json()
        assert [row["image_id"] for row in dense["results"]] == [1, 3]
