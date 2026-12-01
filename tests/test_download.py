import hashlib
from io import BytesIO
from urllib.error import URLError
from zipfile import ZipFile

import pytest

from cir import download


def zipped(entries):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


@pytest.fixture
def coco_archives(monkeypatch):
    image_archive = zipped(
        {
            "val2017/000000000139.jpg": b"image",
            "val2017/../outside.jpg": b"unexpected path",
            "train2017/000000000140.jpg": b"training image",
        }
    )
    annotations_archive = zipped(
        {
            "annotations/captions_val2017.json": b'{"annotations": []}',
            "annotations/captions_train2017.json": b"training captions",
            "annotations/instances_val2017.json": b"instance annotations",
        }
    )
    payloads = {
        "val2017.zip": image_archive,
        "annotations_trainval2017.zip": annotations_archive,
    }
    monkeypatch.setattr(
        download,
        "_ARCHIVES",
        tuple(
            download._Archive(
                url=f"http://images.example/{name}",
                sha256=hashlib.sha256(data).hexdigest(),
                member_pattern=spec.member_pattern,
            )
            for (name, data), spec in zip(
                payloads.items(), download._ARCHIVES, strict=True
            )
        ),
    )
    return payloads


def test_reuses_verified_archives_and_extracts_only_validation_files(
    tmp_path, monkeypatch, coco_archives
):
    cache = tmp_path / "downloads"
    cache.mkdir()
    for name, data in coco_archives.items():
        (cache / name).write_bytes(data)
    monkeypatch.setattr(
        download,
        "urlopen",
        lambda *_args, **_kwargs: pytest.fail("unexpected download"),
    )

    download.download_coco(tmp_path)
    download.download_coco(tmp_path)

    assert (tmp_path / "val2017/000000000139.jpg").read_bytes() == b"image"
    assert [entry.name for entry in (tmp_path / "val2017").iterdir()] == [
        "000000000139.jpg"
    ]
    assert [entry.name for entry in (tmp_path / "annotations").iterdir()] == [
        "captions_val2017.json"
    ]
    assert (
        tmp_path / "annotations/captions_val2017.json"
    ).read_bytes() == b'{"annotations": []}'
    assert not (tmp_path / "outside.jpg").exists()
    assert not (tmp_path / "train2017").exists()


def test_retries_download_after_transient_failure(tmp_path, monkeypatch, coco_archives):
    calls = []

    def response(url, timeout):
        name = url.rsplit("/", 1)[1]
        calls.append(name)
        if len(calls) == 1:
            raise URLError("transient test failure")
        return BytesIO(coco_archives[name])

    monkeypatch.setattr(download, "urlopen", response)

    download.download_coco(tmp_path)

    assert calls == ["val2017.zip", "val2017.zip", "annotations_trainval2017.zip"]
    assert (tmp_path / "downloads/val2017.zip").read_bytes() == coco_archives[
        "val2017.zip"
    ]


def test_cannot_extract_or_cache_a_download_with_the_wrong_checksum(
    tmp_path, monkeypatch, coco_archives
):
    monkeypatch.setattr(
        download,
        "urlopen",
        lambda *_args, **_kwargs: BytesIO(
            zipped({"val2017/000000000139.jpg": b"forged"})
        ),
    )
    cache = tmp_path / "downloads"
    cache.mkdir()
    (cache / "val2017.zip").write_bytes(b"corrupted cache")

    with pytest.raises(ValueError, match="SHA-256.*val2017.zip"):
        download.download_coco(tmp_path)

    assert not (tmp_path / "val2017").exists()
    assert list(cache.iterdir()) == [cache / "val2017.zip"]
    assert (cache / "val2017.zip").read_bytes() == b"corrupted cache"
