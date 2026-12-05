from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cir.scene_web import SceneImages, parse_scene_query
from cir.search import SearchIndex
from cir.web import create_app

LABELS = ("dog", "person", "bicycle", "cup", "bottle", "traffic light", "bus")
CHAIN = "a dog left of a person with a bicycle to the right of that same person"


def test_same_witness_and_between_parse_without_losing_identity():
    chain = parse_scene_query(CHAIN, LABELS)
    assert chain == {
        "objects": {"first": "dog", "anchor": "person", "last": "bicycle"},
        "relations": [["first", "left", "anchor"], ["last", "right", "anchor"]],
    }
    between = parse_scene_query("a cup between two bottles", LABELS)
    assert between == {
        "objects": {"first": "cup", "anchor": "bottle", "last": "bottle"},
        "relations": [["first", "between", "anchor", "last"]],
    }
    different = parse_scene_query("the cup between a bus and a traffic light.", LABELS)
    assert list(different["objects"].values()) == ["cup", "bus", "traffic light"]
    assert (
        parse_scene_query("a cup between two buses", LABELS)["objects"]["anchor"]
        == "bus"
    )
    for invalid in (
        CHAIN + " wearing a hat",
        CHAIN.replace("same person", "same cup"),
        "a cup is not between two bottles",
        "a dog between two aliens",
    ):
        assert parse_scene_query(invalid, LABELS) is None


def test_photo_store_allows_only_indexed_coco_members(tmp_path):
    archive = tmp_path / "train.zip"
    with ZipFile(archive, "w") as f:
        f.writestr("train2017/000000000042.jpg", b"jpg")
        f.writestr("train2017/000000000043.jpg", b"outside index")
        f.writestr("../oops.jpg", b"bad")
    with SceneImages(["000000000042.jpg"], {}, archive) as store:
        assert store.read(42) == b"jpg"
        assert store.read(43) is None
    for names in (["../000000000042.jpg"], ["000000000044.jpg"]):
        with pytest.raises(ValueError):
            SceneImages(names, {}, archive)
    root = tmp_path / "photos"
    root.mkdir()
    (root / "000000000042.jpg").write_bytes(b"jpeg")
    with SceneImages(["train2017/000000000042.jpg"], {}, root) as store:
        assert store.read(42) == root / "000000000042.jpg"
    (root / "000000000043.jpg").symlink_to(archive)
    with pytest.raises(ValueError):
        SceneImages(["000000000043.jpg"], {}, root)


def test_natural_and_structured_scene_search_match_expanded_jpeg(tmp_path):
    from cir.scene_index import SceneIndex

    val = tmp_path / "000000000001.jpg"
    image = BytesIO()
    Image.new("RGB", (24, 12), "red").save(image, format="JPEG")
    val.write_bytes(image.getvalue())
    archive = tmp_path / "train2017.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("train2017/000000000002.jpg", image.getvalue())
    boxes = [
        dict(label=label, score=1, box=box)
        for label, box in zip(
            ("dog", "person", "bicycle"),
            ((0, 0, 0.2, 1), (0.4, 0, 0.6, 1), (0.8, 0, 1, 1)),
            strict=True,
        )
    ]
    scenes = SceneIndex.build(
        [
            dict(image_id=val.name, detections=[]),
            dict(image_id="000000000002.jpg", detections=boxes),
        ]
    )
    collection = SimpleNamespace(images={1: val}, captions=())
    index = SearchIndex.build([1], np.array([[1, 0]], np.float32))
    with TestClient(
        create_app(collection, index, None, scenes=scenes, scene_images=archive)
    ) as client:
        meta = client.get("/api/scenes").json()
        assert meta["available"] and meta["image_count"] == 2
        response = client.get("/api/search", params={"q": CHAIN})
        assert response.status_code == 200, response.text
        body = response.json()
        assert (
            body["scene"]["objects"]["anchor"] == "person" and body["image_count"] == 2
        )
        row = body["results"][0]
        assert row["image_id"] == 2 and row["caption"] is None
        assert row["original_url"] == (
            "https://s3.amazonaws.com/images.cocodataset.org/train2017/000000000002.jpg"
        )
        assert "original_url" not in client.get("/api/gallery").json()["results"][0]
        assert {v["label"] for v in row["evidence"].values()} == {
            "person",
            "dog",
            "bicycle",
        }
        assert client.get(row["image_url"]).content == image.getvalue()
        assert client.get("/images/9999").status_code == 404
        assert (
            client.post("/api/scenes/search", json=body["scene"]).json()["results"]
            == body["results"]
        )
        assert (
            client.get(
                "/api/scenes/search", params={"q": "something undefined"}
            ).status_code
            == 503
        )
        assert (
            client.post(
                "/api/scenes/search", json={"objects": {}, "relations": []}
            ).status_code
            == 422
        )
        assert client.get("/api/gallery").json()["image_count"] == 1


def test_cli_scene_flags_and_real_web_unavailable(tmp_path):
    from cir.cli import make_parser

    args = make_parser().parse_args(
        ["serve", "--scene-index", "combined.npz", "--scene-images", "train.zip"]
    )
    assert (args.scene_index, args.scene_images) == (
        Path("combined.npz"),
        Path("train.zip"),
    )
    index = SearchIndex.build([1], np.array([[1, 0]], np.float32))
    app = create_app(
        SimpleNamespace(images={1: tmp_path / "x.jpg"}, captions=()), index, None
    )
    with TestClient(app) as client:
        assert client.get("/api/scenes").json()["available"] is False
        assert client.get("/api/scenes/search", params={"q": CHAIN}).status_code == 503


def test_serve_cli_loads_expanded_scene_archive(tmp_path, monkeypatch):
    import json
    import uvicorn

    from cir import cli
    from cir.coco import Caption
    from cir.scene_index import SceneIndex

    val = tmp_path / "000000000001.jpg"
    val.write_bytes(b"val-photo")
    training = tmp_path / "train.zip"
    with ZipFile(training, "w") as z:
        z.writestr("train2017/000000000002.jpg", b"training-photo")

    (tmp_path / "downloads").mkdir()
    with ZipFile(tmp_path / "downloads/annotations_trainval2017.zip", "w") as archive:
        archive.writestr(
            "annotations/captions_train2017.json",
            json.dumps(
                {
                    "annotations": [
                        {"image_id": 2, "caption": "A cup stands between two bottles."},
                        {"image_id": 2, "caption": "A second annotation."},
                    ]
                }
            ),
        )
    index = SceneIndex.build(
        [
            dict(
                image_id="000000000002.jpg",
                detections=[
                    dict(label="cup", score=1, box=[0.4, 0, 0.6, 1]),
                    dict(label="bottle", score=1, box=[0, 0, 0.2, 1]),
                    dict(label="bottle", score=1, box=[0.8, 0, 1, 1]),
                ],
            )
        ]
    )
    packed = tmp_path / "scenes.npz"
    index.save(packed)
    gallery = SearchIndex.build([1], np.array([[1, 0]], np.float32))
    monkeypatch.setattr(
        cli,
        "open_gallery",
        lambda _: (
            SimpleNamespace(
                images={1: val}, captions=(Caption(1, "Validation caption."),)
            ),
            gallery,
            None,
        ),
    )
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: apps.append(app))
    assert (
        cli.main(
            [
                "serve",
                "--data-dir",
                str(tmp_path),
                "--scene-index",
                str(packed),
                "--scene-images",
                str(training),
            ]
        )
        == 0
    )
    with TestClient(apps[0]) as client:
        r = client.get(
            "/api/search", params={"q": "the cup between two bottles"}
        ).json()
        assert r["results"][0]["caption"] == "A cup stands between two bottles."
        assert (
            client.get("/api/gallery").json()["results"][0]["caption"]
            == "Validation caption."
        )
        assert client.get(r["results"][0]["image_url"]).content == b"training-photo"


@pytest.mark.parametrize("use_archive", [False, True])
def test_original_png_with_official_jpg_name_is_served_as_png(tmp_path, use_archive):
    filename = "000000320612.jpg"
    png = BytesIO()
    Image.new("RGB", (3, 2), "blue").save(png, format="PNG")
    if use_archive:
        source = tmp_path / "train2017.zip"
        with ZipFile(source, "w") as z:
            z.writestr("train2017/" + filename, png.getvalue())
    else:
        source = tmp_path
        (source / filename).write_bytes(png.getvalue())
    index = SearchIndex.build([1], np.array([[1, 0]], np.float32))
    scenes = SimpleNamespace(image_ids=(filename,))
    gallery = SimpleNamespace(images={1: tmp_path / "val.jpg"}, captions=())
    with TestClient(
        create_app(gallery, index, None, scenes=scenes, scene_images=source)
    ) as client:
        image = client.get("/images/320612")
        assert image.status_code == 200
        assert image.headers["content-type"] == "image/png"
        assert image.content == png.getvalue()


def test_expanded_pairs_and_description_fallback_across_search_forms(tmp_path):
    from cir.relation_index import RelationIndex
    from cir.scene_index import SceneIndex

    val = tmp_path / "000000000001.jpg"
    extra = tmp_path / "000000000002.jpg"
    extra.write_bytes(b"photo")
    boxes = [
        dict(label=label, score=1, box=box)
        for label, box in (("bear", [0, 0, 0.2, 1]), ("person", [0.7, 0, 1, 1]))
    ]
    val_row = dict(image_id=val.name, detections=list(reversed(boxes)))
    scenes = SceneIndex.build([dict(image_id=extra.name, detections=boxes), val_row])
    relations = RelationIndex.build([val_row])
    gallery = SearchIndex.build([1], np.array([[1, 0]], np.float32))

    class Encoder:
        def encode_texts(self, texts):
            assert texts in (["a person holding a pen"], ["A bear left of human"], ["A bear right of human"], ["bear left of person"])
            return np.array([[1, 0]], np.float32)

    app = create_app(
        SimpleNamespace(images={1: val}, captions=()),
        gallery,
        Encoder(),
        relations=relations,
        scenes=scenes,
        scene_images=tmp_path,
    )
    with TestClient(app) as client:
        for endpoint in ("/api/search", "/api/scenes/search"):
            params = {"q": "A bear left of human"}
            body = client.get(endpoint, params=params).json()
            assert body["relationship"] == dict(
                subject="bear", relation="left", object="person"
            )
            assert body["image_count"] == 2
            scores = {row["image_id"]: row.get("similarity_score") for row in body["results"]}
            assert scores == {1: 1.0}
            assert body["candidate_count"] == 1
            assert body["results"][0]["evidence"]["object"]["label"] == "person"
            assert (
                client.get(endpoint, params={"q": "A bear right of human"}).json()[
                    "results"
                ]
                == []
            )
            semantic = client.get(
                endpoint, params={"q": "a person holding a pen"}
            ).json()
            assert semantic["image_count"] == 1
            assert semantic["results"][0]["image_id"] == 1
            assert "evidence" not in semantic["results"][0]
        pair = client.get(
            "/api/relations/search",
            params=dict(subject="bear", relation="left", object="human"),
        ).json()
        assert (
            pair["image_count"]
            == client.get("/api/relations").json()["image_count"]
            == 2
        )


def test_opposite_sides_surface_form_binds_the_same_person():
    result = parse_scene_query(
        "A dog and bicycle on opposite sides of the same human", LABELS
    )
    assert result == {
        "objects": {"first": "person", "anchor": "dog", "last": "bicycle"},
        "relations": [["first", "between", "anchor", "last"]],
    }
    assert (
        parse_scene_query("a cup between two humans", LABELS)["objects"]["last"]
        == "person"
    )
    assert parse_scene_query("a man between two women", LABELS)["objects"] == {
        "first": "man",
        "anchor": "woman",
        "last": "woman",
    }


def test_expanded_dense_ids_use_only_servable_photos(tmp_path):
    extra = tmp_path / "000000000002.jpg"
    extra.write_bytes(b"training example")
    val = tmp_path / "000000000001.jpg"
    gallery = SearchIndex.build([1, 2], np.eye(2, dtype=np.float32))
    collection = SimpleNamespace(images={1: val}, captions=())
    scenes = SimpleNamespace(image_ids=(extra.name,), labels=())
    with TestClient(
        create_app(collection, gallery, None, scenes=scenes, scene_images=tmp_path)
    ) as client:
        assert client.get("/health").json()["image_count"] == 2
        body = client.get("/api/gallery").json()
        assert body["image_count"] == 2
        assert (
            client.get(body["results"][1]["image_url"]).content == b"training example"
        )
    with pytest.raises(ValueError, match="dense index"):
        create_app(collection, gallery, None)


def test_explicit_pair_method_uses_only_the_index_that_supports_it(
    tmp_path, monkeypatch
):
    from cir.relation_index import RelationIndex
    from cir.scene_index import SceneIndex

    name = "000000000001.jpg"
    boxes = [
        dict(label=label, score=1, box=box)
        for label, box in (("dog", [0, 0, 0.2, 0.2]), ("person", [0.7, 0, 0.9, 0.2]))
    ]
    row = dict(image_id=name, detections=boxes)
    scenes, pairs = SceneIndex.build([row]), RelationIndex.build([row])
    gallery = SearchIndex.build([1], np.array([[1, 0]], np.float32))
    app = create_app(
        SimpleNamespace(images={1: tmp_path / name}, captions=()),
        gallery,
        None,
        relations=pairs,
        relation_method="pairs",
        scenes=scenes,
    )

    def unexpected_search(*args, **kwargs):
        pytest.fail("The pairs scorer was explicitly requested")

    monkeypatch.setattr(SceneIndex, "search", unexpected_search)
    with TestClient(app) as client:
        data = client.get("/api/search", params={"q": "dog left of person"}).json()
        assert data["results"][0]["evidence"]["object"]["label"] == "person"


def test_pair_coverage_uses_only_indexes_supporting_both_labels(tmp_path):
    from cir.relation_index import RelationIndex
    from cir.scene_index import SceneIndex

    def row(name, left, right):
        return dict(
            image_id=name,
            detections=[
                dict(label=left, score=1, box=[0, 0, 0.2, 1]),
                dict(label=right, score=1, box=[0.8, 0, 1, 1]),
            ],
        )

    val = tmp_path / "000000000001.jpg"
    train = tmp_path / "000000000002.jpg"
    train.write_bytes(b"photo")
    scenes = SceneIndex.build([row(train.name, "bear", "person")])
    relations = RelationIndex.build([row(val.name, "cup", "person")])
    gallery = SearchIndex.build([1], np.array([[1, 0]], np.float32))

    class Encoder:
        def encode_texts(self, texts):
            assert texts in (["bear left of cup"], ["cup left of person"], ["bear left of person"])
            return np.array([[1, 0]], np.float32)

    app = create_app(
        SimpleNamespace(images={1: val}, captions=()),
        gallery,
        Encoder(),
        relations=relations,
        scenes=scenes,
        scene_images=tmp_path,
    )
    with TestClient(app) as client:
        assert client.get("/api/relations").json()["image_count"] == 2
        for label in ("bear", "cup"):
            body = client.get(
                "/api/search", params={"q": f"{label} left of person"}
            ).json()
            assert body["relationship"]["subject"] == label
            assert body["image_count"] == 1
        params = {"subject": "bear", "relation": "left", "object": "cup"}
        assert client.get("/api/relations/search", params=params).status_code == 422
        data = client.get("/api/search", params={"q": "bear left of cup"}).json()
        assert "relationship" not in data
        assert data["results"][0]["image_id"] == 1


@pytest.mark.parametrize(
    "prefix, clause",
    [
        ("Show me photos of ", "a bear to the left of a human"),
        ("Is there ", "a bear to the left of a human?"),
        ("Find images of ", "a cup between two bottles!"),
        ("Please show me a picture of ", "a cup between two bottles."),
        ("", "a dog and bicycle on opposite sides of the same person?!"),
    ],
)
def test_retrieval_wrappers_and_terminal_punctuation(prefix, clause):
    from cir.scene_web import parse_relation_query

    labels = (*LABELS, "bear")
    parser = parse_relation_query if "bear" in clause else parse_scene_query
    expected = parser(clause.rstrip(".!?"), labels)
    assert expected is not None
    assert parser(prefix + clause, labels) == expected


@pytest.mark.parametrize(
    "query",
    [
        "Show me photos of a red cup between two bottles",
        "Find images of a cup not between two bottles.",
        "Is there a bear to the left of a human holding a pen?",
        "Show me photos without a bear to the left of a human",
    ],
)
def test_retrieval_wrappers_preserve_visual_constraints(query):
    from cir.scene_web import parse_relation_query

    labels = (*LABELS, "bear")
    assert parse_relation_query(query, labels) is None
    assert parse_scene_query(query, labels) is None


def test_explicit_similarity_retry_keeps_query_and_skips_grounding(tmp_path):
    from cir.scene_index import SceneIndex

    path = tmp_path / "000000000001.jpg"
    query = "Is there a bear to the left of a human?"
    scenes = SceneIndex.build(
        [
            dict(
                image_id=path.name,
                detections=[
                    dict(label="person", score=1, box=[0, 0, 0.2, 0.2]),
                    dict(label="bear", score=1, box=[0.8, 0, 1, 0.2]),
                ],
            )
        ]
    )
    index = SearchIndex.build([1], np.array([[1, 0]], np.float32))

    class Encoder:
        def encode_texts(self, texts):
            assert texts == [query]
            return np.array([[1, 0]], np.float32)

    app = create_app(
        SimpleNamespace(images={1: path}, captions=()), index, Encoder(), scenes=scenes
    )
    with TestClient(app) as client:
        for endpoint in ("/api/search", "/api/scenes/search"):
            params = {"q": query}
            exact = client.get(endpoint, params=params).json()
            assert "relationship" in exact and exact["results"] == []
            similar = client.get(
                endpoint, params={**params, "method": "similarity"}
            ).json()
            assert similar["query"] == query
            assert (
                "relationship" not in similar
                and "evidence" not in similar["results"][0]
            )
            assert (
                client.get(endpoint, params={**params, "method": "invalid"}).status_code
                == 422
            )


def test_indexed_relationship_shortlist_precedes_relation_ranking(tmp_path):
    from cir.scene_index import SceneIndex
    from cir.relation_index import RelationIndex

    def row(i):
        confidence = 0.5 if i == 1 else 0.9 if i in (2, 3) else 1
        return dict(
            image_id=f"{i:012}.jpg",
            detections=[
                dict(label="bear", score=confidence, box=[0, 0, 0.2, 1]),
                dict(label="person", score=confidence, box=[0.8, 0, 1, 1]),
            ]
            if i <= 3 or i == 257
            else [],
        )

    rows = [row(i) for i in range(1, 258)]
    images = {i: tmp_path / r["image_id"] for i, r in enumerate(rows, 1)}
    vectors = [[1, 0], [0.7, 0.7], [0.9, 0.1]] + [[0.3, 0.7]] * 253 + [[0, 1]]
    gallery = SearchIndex.build(list(images), vectors)
    encoder = SimpleNamespace(encode_texts=lambda _: [[1, 0]])
    collection = SimpleNamespace(images=images, captions=())
    params = dict(subject="bear", relation="left", object="person", k=2)
    for kwargs in [
        dict(scenes=SceneIndex.build(rows)),
        dict(relations=RelationIndex.build(rows), relation_method="pairs"),
    ]:
        with TestClient(create_app(collection, gallery, encoder, **kwargs)) as client:
            data = client.get("/api/relations/search", params=params).json()
            assert [hit["image_id"] for hit in data["results"]] == [3, 2]
            assert data["candidate_count"] == 256
