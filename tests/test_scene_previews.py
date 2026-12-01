import io
from zipfile import ZipFile

import pytest
from PIL import Image

from cir.scene_previews import build, merge, read_jpeg


def jpeg(size):
    stream = io.BytesIO()
    Image.new("RGB", size).save(stream, format="JPEG")
    return stream.getvalue()


def test_previews_preserve_size_aspect_ids_and_require_all_members(tmp_path):
    names = [f"train2017/{i:012d}.jpg" for i in (23, 54)]
    raw = tmp_path / "images.zip"
    with ZipFile(raw, "w") as archive:
        for name, size in zip(names, [(640, 320), (80, 180)], strict=True):
            archive.writestr(name, jpeg(size))
    parts = [tmp_path / "part0", tmp_path / "part1"]
    for name, path in zip(names, parts, strict=True):
        build(raw, path, [name])
    output = tmp_path / "gallery.zip"
    for invalid_parts in (parts[:1], [parts[1], parts[1]]):
        with pytest.raises(ValueError):
            merge(invalid_parts, output, names)
        assert not output.exists()
    merge(parts, output, names)
    with ZipFile(output) as archive:
        assert archive.namelist() == names
        assert [Image.open(io.BytesIO(archive.read(n))).size for n in names] == [
            (384, 192),
            (80, 180),
        ]
    with pytest.raises(FileExistsError):
        merge(parts, output, names)
    for invalid in ([], [names[0], names[0]], ["bad.jpg"], ["train2017/../evil.jpg"]):
        with pytest.raises(ValueError):
            build(raw, tmp_path / "bad", invalid)


def test_corrupt_source_does_not_publish_partial_archive(tmp_path):
    raw = tmp_path / "images.zip"
    names = [f"train2017/{i:012d}.jpg" for i in range(3)]
    with ZipFile(raw, "w") as archive:
        archive.writestr(names[0], jpeg((24, 24)))
        archive.writestr(names[1], b"not a jpeg")
        archive.writestr(names[2], b"")
    with pytest.raises(ValueError, match="Invalid photo"):
        build(raw, tmp_path / "new.zip", names)
    assert not (tmp_path / "new.zip").exists()
    with ZipFile(raw) as archive, pytest.raises(ValueError, match="member size"):
        read_jpeg(archive, names[2])


def test_cli_build_and_merge_preserve_detector_orientation(tmp_path, monkeypatch):
    import json
    import sys

    from cir.scene_previews import main

    tag = "train2017/000000000001.jpg"
    names = tmp_path / "names.json"
    names.write_text(json.dumps([tag]))
    raw = tmp_path / "source.zip"
    encoded = io.BytesIO()
    img = Image.new("RGB", (101, 201))
    exif = Image.Exif()
    exif[274] = 6
    img.save(encoded, "JPEG", exif=exif)
    with ZipFile(raw, "w") as archive:
        archive.writestr(tag, encoded.getvalue())
    part = tmp_path / "one.zip"
    end = tmp_path / "all.zip"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "previews",
            "build",
            "--archive",
            str(raw),
            "--members",
            str(names),
            "--output",
            str(part),
        ],
    )
    main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "previews",
            "merge",
            "--parts",
            str(part),
            "--member-lists",
            str(names),
            "--output",
            str(end),
        ],
    )
    main()
    with ZipFile(end) as archive, Image.open(io.BytesIO(archive.read(tag))) as preview:
        assert preview.size == (101, 201)
        assert 274 not in preview.getexif()


def test_coco_photo_with_png_bytes_and_jpg_name_is_encoded_as_jpeg(tmp_path):
    # Official train member 000000320612.jpg is a PNG, despite its suffix.
    name = "train2017/000000320612.jpg"
    raw = tmp_path / "original.zip"
    encoded = io.BytesIO()
    Image.new("RGB", (500, 375)).save(encoded, "PNG")
    with ZipFile(raw, "w") as archive:
        archive.writestr(name, encoded.getvalue())
    output = tmp_path / "preview.zip"
    build(raw, output, [name])
    with (
        ZipFile(output) as archive,
        Image.open(io.BytesIO(archive.read(name))) as photo,
    ):
        assert photo.format == "JPEG"
        assert photo.size == (384, 288)
