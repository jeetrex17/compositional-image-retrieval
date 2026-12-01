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
            == 422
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
    import uvicorn

    from cir import cli
    from cir.scene_index import SceneIndex

    val = tmp_path / "000000000001.jpg"
    val.write_bytes(b"val-photo")
    training = tmp_path / "train.zip"
    with ZipFile(training, "w") as z:
        z.writestr("train2017/000000000002.jpg", b"training-photo")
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
        lambda _: (SimpleNamespace(images={1: val}, captions=()), gallery, None),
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
