import json

import pytest

from cir.coco import load_coco


@pytest.fixture()
def coco_dir(tmp_path):
    directory = tmp_path / "coco"
    (directory / "annotations").mkdir(parents=True)
    images = directory / "val2017"
    images.mkdir()
    (images / "000000000003.jpg").touch()
    (images / "000000000007.jpg").touch()
    payload = {
        "images": [
            {"id": 7, "file_name": "000000000007.jpg"},
            {"id": 3, "file_name": "000000000003.jpg"},
        ],
        "annotations": [
            {"id": 13, "image_id": 7, "caption": "a parked car"},
            {"id": 10, "image_id": 3, "caption": " a dog on grass "},
            {"id": 11, "image_id": 3, "caption": "a dog in a field"},
        ],
    }
    (directory / "annotations/captions_val2017.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    return directory


def test_load_keeps_image_ids_and_all_captions(coco_dir):
    collection = load_coco(coco_dir)

    assert dict(collection.images) == {
        3: coco_dir / "val2017/000000000003.jpg",
        7: coco_dir / "val2017/000000000007.jpg",
    }
    assert set(collection.captions) == {
        (3, "a dog on grass"),
        (3, "a dog in a field"),
        (7, "a parked car"),
    }


def test_limit_selects_sorted_ids_and_filters_captions(coco_dir):
    collection = load_coco(coco_dir, limit=1)

    assert list(collection.images) == [3]
    assert set(collection.captions) == {(3, "a dog on grass"), (3, "a dog in a field")}


def test_missing_image_reports_the_missing_path(coco_dir):
    image = coco_dir / "val2017/000000000003.jpg"
    image.unlink()

    with pytest.raises(FileNotFoundError, match=image.name):
        load_coco(coco_dir)


def test_relative_parent_references_are_rejected(coco_dir):
    captions_file = coco_dir / "annotations/captions_val2017.json"
    payload = json.loads(captions_file.read_text(encoding="utf-8"))
    payload["images"][1]["file_name"] = "../annotations/captions_val2017.json"
    captions_file.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="file_name"):
        load_coco(coco_dir)


def test_outbound_image_symlinks_are_rejected(coco_dir, tmp_path):
    target = tmp_path / "outside.jpg"
    target.touch()
    image = coco_dir / "val2017/000000000003.jpg"
    image.unlink()
    image.symlink_to(target)

    with pytest.raises(ValueError, match="outside"):
        load_coco(coco_dir)


@pytest.mark.parametrize("limit", [0, -1, True])
def test_rejects_nonpositive_or_boolean_limit(coco_dir, limit):
    with pytest.raises(ValueError, match="limit"):
        load_coco(coco_dir, limit=limit)


def test_rejects_duplicate_image_id(coco_dir):
    captions_file = coco_dir / "annotations/captions_val2017.json"
    payload = json.loads(captions_file.read_text(encoding="utf-8"))
    payload["images"][1]["id"] = 7
    captions_file.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="unique"):
        load_coco(coco_dir)


def test_rejects_captions_for_unlisted_images(coco_dir):
    captions_file = coco_dir / "annotations/captions_val2017.json"
    payload = json.loads(captions_file.read_text(encoding="utf-8"))
    payload["annotations"][1]["image_id"] = 1
    captions_file.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown image ID"):
        load_coco(coco_dir)
