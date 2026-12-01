import hashlib
import io
import json
import tarfile

from PIL import Image
import pytest

from cir import relation_benchmark as rb


def fixture_rows():
    labels = ("to the left of", "to the right of", "on", "under")
    names = ("left_of", "right_of", "on", "under")
    captions = [f"A beer bottle {label} a table" for label in labels]
    return [
        {
            "image_path": f"data/controlled_images/beer-bottle_{name}_table.jpeg",
            "caption_options": [cap, *[c for c in captions if c != cap]],
        }
        for name, cap in zip(names, captions, strict=True)
    ]


def test_annotation_and_group_integrity():
    rows = rb.annotations("A", fixture_rows())
    assert {r["relation"] for r in rows} == {"on", "under", "left", "right"}
    assert len({r["group"] for r in rows}) == 1
    row = rows[0]
    assert row["subject"] == "beer bottle" and row["object"] == "table"
    assert row["path"] == f"images/{row['image_id']}.jpg"
    assert row["subset"] == "A"
    assert row["caption"] == "A beer bottle to the left of a table"


@pytest.mark.parametrize("case", ["missing", "repeated", "swapped", "path", "caption"])
def test_reject_corrupt_annotation(case):
    rows = fixture_rows()
    if case == "missing":
        rows.pop()
    if case == "repeated":
        rows.append(rows[0])
    if case == "swapped":
        rows[0] = dict(rows[0], caption_options=rows[1]["caption_options"])
    if case == "path":
        rows[0] = dict(rows[0], image_path="/outside.jpeg")
    if case == "caption":
        rows[0] = dict(rows[0], caption_options=["A near B"])
    with pytest.raises(ValueError):
        rb.annotations("A", rows)


def test_materialize_and_refuse_collision(tmp_path):
    raw = fixture_rows()
    rows = rb.annotations("A", raw)
    src = tmp_path / "assets.tar.gz"
    img = io.BytesIO()
    Image.new("RGB", (4, 4)).save(img, format="JPEG")
    with tarfile.open(src, "w:gz") as archive:
        for record in raw:
            data = img.getvalue()
            member = tarfile.TarInfo(record["image_path"].removeprefix("data/"))
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    output = tmp_path / "run"
    output.mkdir()
    rb.extract(src, raw, rows, output)
    assert all((output / r["path"]).read_bytes() == img.getvalue() for r in rows)
    with pytest.raises(FileExistsError):
        rb.extract(src, raw, rows, output)
    assert rb.sha256(src) == hashlib.sha256(src.read_bytes()).hexdigest()


def test_missing_member(tmp_path):
    with tarfile.open(tmp_path / "a.tar", "w"):
        pass
    raw = fixture_rows()
    with pytest.raises(ValueError, match="missing"):
        rb.extract(tmp_path / "a.tar", raw, rb.annotations("A", raw), tmp_path)


def test_cli_build(tmp_path, monkeypatch):
    raw = fixture_rows()
    (tmp_path / "a.json").write_text(json.dumps(raw))
    (tmp_path / "a.tar.gz").write_bytes(b"fixture")
    hashes = {p.name: rb.sha256(p) for p in tmp_path.iterdir()}
    monkeypatch.setattr(rb, "DIGESTS", hashes)
    monkeypatch.setattr(rb, "GROUP_COUNTS", {"A": 1})
    monkeypatch.setattr(rb, "extract", lambda *args: None)
    rb.main(["--root", str(tmp_path)])
    rows = [
        json.loads(line)
        for line in (tmp_path / "manifest.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 4
    assert len({r["image_id"] for r in rows}) == 4
    with pytest.raises(FileExistsError):
        rb.main(["--root", str(tmp_path)])


def test_pinned_download_and_tamper_detection(tmp_path, monkeypatch):
    payload = b"official data fixture"
    monkeypatch.setitem(rb.DIGESTS, "a.json", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(rb, "urlopen", lambda url, timeout: io.BytesIO(payload))
    rb._obtain(tmp_path, "a.json", True)
    assert (tmp_path / "a.json").read_bytes() == payload
    (tmp_path / "a.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        rb._obtain(tmp_path, "a.json", False)


def test_bad_download_preserves_output(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "urlopen", lambda url, timeout: io.BytesIO(b"wrong"))
    with pytest.raises(ValueError, match="Download failed"):
        rb._obtain(tmp_path, "a.json", True)
    assert not (tmp_path / "a.json").exists()
