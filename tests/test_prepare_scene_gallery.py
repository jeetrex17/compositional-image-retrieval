from hashlib import sha256
import json
from struct import pack
from zipfile import ZipFile

import pytest


def member(image_id):
    return f"train2017/{image_id:012d}.jpg"


def local_gallery(tmp_path, monkeypatch, image_ids, *, expected=None):
    from scripts import prepare_scene_gallery as preparation

    archive = tmp_path / "coco-local.zip"
    with ZipFile(archive, "w") as photos:
        photos.writestr("train2017/", b"")
        for image_id in image_ids:
            photos.writestr(member(image_id), b"fixture pixels")
    expected = image_ids if expected is None else expected
    monkeypatch.setattr(preparation, "TRAIN_BYTES", archive.stat().st_size)
    monkeypatch.setattr(
        preparation, "TRAIN_SHA256", sha256(archive.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(preparation, "TRAIN_IMAGES", len(expected))
    ids = b"".join(pack("<q", image_id) for image_id in sorted(expected))
    monkeypatch.setattr(preparation, "TRAIN_ID_SHA256", sha256(ids).hexdigest())
    return preparation, archive


def test_manifests_split_archive_order_without_extraction(
    tmp_path, monkeypatch, capsys
):
    preparation, archive = local_gallery(tmp_path, monkeypatch, [90, 7, 21, 3, 80])
    destination = tmp_path / "manifests"

    assert (
        preparation.main(
            [
                "--archive",
                str(archive),
                "--manifest-dir",
                str(destination),
                "--shards",
                "2",
            ]
        )
        == 0
    )

    paths = sorted(destination.iterdir())
    assert [p.name for p in paths] == ["train-00.json", "train-01.json"]
    assert [json.loads(p.read_text()) for p in paths] == [
        [member(90), member(7)],
        [member(21), member(3), member(80)],
    ]
    report = json.loads(capsys.readouterr().out)
    assert report["jpeg_members"] == 5
    assert report["id_match"] is True
    assert report["shard_counts"] == [2, 3]
    assert archive.is_file()
    assert not (tmp_path / "train2017").exists()


def test_verify_only_leaves_archive_as_the_only_file(tmp_path, monkeypatch, capsys):
    preparation, archive = local_gallery(tmp_path, monkeypatch, [9, 4])

    assert preparation.main(["--archive", str(archive)]) == 0

    assert list(tmp_path.iterdir()) == [archive]
    assert json.loads(capsys.readouterr().out)["jpeg_members"] == 2


def test_checksum_mismatch_writes_no_manifests(tmp_path, monkeypatch, capsys):
    preparation, archive = local_gallery(tmp_path, monkeypatch, [1, 2])
    checksum_input = archive.read_bytes().replace(
        b"fixture pixels", b"changed pixels", 1
    )
    archive.write_bytes(checksum_input)
    destination = tmp_path / "manifests"

    with pytest.raises(SystemExit) as error:
        preparation.main(
            ["--archive", str(archive), "--manifest-dir", str(destination)]
        )

    assert error.value.code != 0
    assert "SHA-256" in capsys.readouterr().err
    assert not destination.exists()
    assert archive.read_bytes() == checksum_input


def test_matching_archive_checksum_cannot_hide_wrong_image_ids(
    tmp_path, monkeypatch, capsys
):
    preparation, archive = local_gallery(
        tmp_path, monkeypatch, [11, 42], expected=[11, 74]
    )
    destination = tmp_path / "manifests"

    with pytest.raises(SystemExit):
        preparation.main(
            ["--archive", str(archive), "--manifest-dir", str(destination)]
        )

    assert "image IDs" in capsys.readouterr().err
    assert not destination.exists()


def test_existing_manifest_directory_is_preserved(tmp_path, monkeypatch, capsys):
    preparation, archive = local_gallery(tmp_path, monkeypatch, [2, 3])
    destination = tmp_path / "manifests"
    destination.mkdir()
    existing = destination / "train-00.json"
    existing.write_text("existing manifest")

    with pytest.raises(SystemExit):
        preparation.main(
            ["--archive", str(archive), "--manifest-dir", str(destination)]
        )

    assert "fresh" in capsys.readouterr().err
    assert existing.read_text() == "existing manifest"
