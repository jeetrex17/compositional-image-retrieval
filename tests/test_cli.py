import json

import numpy as np
from PIL import Image

from cir.cli import main


class FixtureEncoder:
    def __init__(self, model_id, device):
        pass

    def encode_images(self, images):
        return np.array(
            [[1, 0] if image.getpixel((0, 0))[0] > 128 else [0, 1] for image in images]
        )

    def encode_texts(self, texts):
        return np.array([[1, 0] if text == "red" else [0, 1] for text in texts])


def test_cli_builds_index_and_evaluates_it_in_a_second_invocation(
    tmp_path, monkeypatch, capsys
):
    from cir import models

    monkeypatch.setattr(models, "CLIPEncoder", FixtureEncoder)
    data_dir = tmp_path / "coco"
    (data_dir / "val2017").mkdir(parents=True)
    (data_dir / "annotations").mkdir()
    images = [{"id": 11, "file_name": "red.jpg"}, {"id": 22, "file_name": "blue.jpg"}]
    captions = [
        {"id": 1, "image_id": 11, "caption": "red"},
        {"id": 2, "image_id": 22, "caption": "blue"},
    ]
    for image in images:
        filename = image["file_name"]
        Image.new("RGB", (2, 2), filename.split(".")[0]).save(
            data_dir / "val2017" / filename
        )
    (data_dir / "annotations" / "captions_val2017.json").write_text(
        json.dumps({"images": images, "annotations": captions}), encoding="utf-8"
    )
    shared = [
        "--data-dir",
        str(data_dir),
        "--index-dir",
        str(tmp_path / "index"),
        "--batch-size",
        "1",
    ]

    assert main(["index", *shared]) == 0
    capsys.readouterr()
    assert main(["eval-coco", *shared]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["images"] == 2
    assert report["queries"] == 2
    assert report["recall@1"] == 1

    assert main(["eval-coco", *shared, "--model", "different-model"]) == 1
    assert "built with" in capsys.readouterr().err


def test_cli_rejects_missing_index_before_loading_a_model(tmp_path, capsys):
    assert main(["eval-coco", "--index-dir", str(tmp_path / "absent")]) == 1
    assert "index" in capsys.readouterr().err.lower()


def test_explicit_relationship_index_is_available_to_serve_parser(tmp_path):
    from cir.cli import make_parser

    path = tmp_path / "relations.npz"
    args = make_parser().parse_args(["serve", "--relation-index", str(path)])
    assert args.relation_index == path
    assert args.relation_method == "regions"
    assert (
        make_parser()
        .parse_args(["serve", "--relation-method", "pairs"])
        .relation_method
        == "pairs"
    )


def test_serve_loads_packed_relationship_index_for_selected_gallery(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    import uvicorn
    from fastapi.testclient import TestClient

    from cir import cli
    from cir.relation_index import RelationIndex
    from cir.search import SearchIndex

    path = tmp_path / "000000000021.jpg"
    collection = SimpleNamespace(images={21: path}, captions=())
    gallery = SearchIndex.build([21], np.array([[0.0, 1.0]]))
    monkeypatch.setattr(cli, "open_gallery", lambda _: (collection, gallery, None))
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: apps.append(app))
    relation_path = tmp_path / "pairs.npz"
    RelationIndex.build(
        [
            {
                "image_id": path.name,
                "detections": [
                    {"label": "cup", "score": 0.8, "box": [0, 0, 0.3, 0.4]},
                    {"label": "bottle", "score": 0.9, "box": [0.5, 0.4, 0.8, 0.9]},
                ],
            }
        ]
    ).save(relation_path)
    assert cli.main(["serve", "--relation-index", str(relation_path)]) == 0
    client = TestClient(apps[0])
    results = client.get(
        "/api/relations/search",
        params={"subject": "cup", "relation": "left", "object": "bottle"},
    ).json()["results"]
    assert [result["image_id"] for result in results] == [21]
    assert results[0]["evidence"]["subject"]["label"] == "cup"


def test_expanded_dense_gallery_requires_a_preview_source(monkeypatch):
    from types import SimpleNamespace
    from pathlib import Path

    import pytest
    from cir import cli, coco, models, search

    index = SimpleNamespace(model_id="tinyclip", image_ids=(1, 2, 3))
    validation = SimpleNamespace(images={1: Path("000000000001.jpg")})
    monkeypatch.setattr(search.SearchIndex, "load", lambda _: index)
    monkeypatch.setattr(coco, "load_coco", lambda *_, **__: validation)
    monkeypatch.setattr(models, "CLIPEncoder", FixtureEncoder)
    args = cli.make_parser().parse_args(["serve", "--model", "tinyclip"])
    with pytest.raises(ValueError, match="image IDs"):
        cli.open_gallery(args)
    args.scene_images = Path("previews.zip")
    args.scene_index = Path("scenes.npz")
    assert cli.open_gallery(args)[:2] == (validation, index)
    validation.images = {4: Path("000000000004.jpg")}
    with pytest.raises(ValueError, match="image IDs"):
        cli.open_gallery(args)


def test_holding_detector_is_configured_lazily(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import uvicorn
    from cir import cli, web

    model = tmp_path / "detector"
    model.mkdir()
    pose = tmp_path / "pose.pth"
    captions = tmp_path / "annotations.zip"
    captions.touch()
    captured = {}
    monkeypatch.setattr(
        cli, "open_gallery", lambda _: (None, None, SimpleNamespace(device="cpu"))
    )
    monkeypatch.setattr(web, "create_app", lambda *_, **kwargs: captured.update(kwargs))
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    assert (
        cli.main(
            ["serve", "--index-dir", str(tmp_path), "--holding-captions", str(captions)]
        )
        == 1
    )
    base = ["serve", "--index-dir", str(tmp_path), "--holding-model", str(model)]
    assert cli.main(base) == 1
    pose.touch()
    assert (
        cli.main(
            [
                "serve",
                "--index-dir",
                str(tmp_path),
                "--holding-pose",
                str(pose),
                "--holding-model",
                str(model),
                "--holding-captions",
                str(captions),
            ]
        )
        == 0
    )
    assert captured["holding_caption_archive"] == captions
    assert callable(captured["holding_detector_factory"])
