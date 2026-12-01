import io
import json
from zipfile import ZipFile

from PIL import Image
import pytest

from cir.scene_archive_detect import extract_archive, select_members


def archive(path):
    data = io.BytesIO()
    Image.new("RGB", (4, 6)).save(data, format="PNG")
    with ZipFile(path, "w") as out:
        out.writestr("images/one.png", data.getvalue())
        out.writestr("images/two.png", data.getvalue())


def test_image_bytes_match_original_and_resuming_preserves_results(tmp_path):
    src = tmp_path / "images.zip"
    archive(src)
    out = tmp_path / "det.jsonl"
    calls = []

    def score(items):
        calls.append([Image.open(item).size for item in items])
        return [[] for _ in items]

    with ZipFile(src) as z:
        members = select_members(z, None, None)
        extract_archive(z, members, out, {"detector": "fixed"}, score, 1)
        extract_archive(z, members, out, {"detector": "fixed"}, score, 1)
        with pytest.raises(ValueError):
            extract_archive(z, members, out, {"detector": "fixed"}, score, 2)
    assert calls == [[(4, 6)], [(4, 6)]]
    assert [json.loads(line)["image_id"] for line in out.read_text().splitlines()] == [
        "images/one.png",
        "images/two.png",
    ]


def test_subset_and_prefix_are_exact_with_no_duplicate_ids(tmp_path):
    src = tmp_path / "images.zip"
    archive(src)
    with ZipFile(src) as z:
        assert [x[0] for x in select_members(z, ["images/two.png"], "images")] == [
            "two.png"
        ]
        for requested in (["images/one.png"] * 2, ["../one.png"], ["missing.png"], []):
            with pytest.raises(ValueError):
                select_members(z, requested, "images")


def test_archive_cli_rejects_unknown_weights_and_keeps_original_ids(
    tmp_path, monkeypatch
):
    import sys
    from types import SimpleNamespace

    from cir import scene_archive_detect as detector

    src = tmp_path / "photos.zip"
    archive(src)
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"fixture")
    members = tmp_path / "members.json"
    members.write_text(json.dumps(["images/two.png"]))
    output = tmp_path / "result.jsonl"
    args = [
        "--archive",
        str(src),
        "--weights",
        str(weights),
        "--output",
        str(output),
        "--device",
        "cpu",
        "--members",
        str(members),
        "--strip-prefix",
        "images",
    ]
    with pytest.raises(SystemExit):
        detector.main(args)
    assert not output.exists()
    monkeypatch.setattr(detector, "WEIGHTS_SHA256", detector.digest(weights))
    monkeypatch.setitem(
        sys.modules, "torchvision", SimpleNamespace(__version__="fixture")
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            __version__="fixture",
            backends=SimpleNamespace(cudnn=SimpleNamespace(enabled=False)),
        ),
    )
    monkeypatch.setattr(detector, "load_detector", lambda *_: (None, []))
    monkeypatch.setattr(
        detector, "infer_batch", lambda _, __, images, *args: [[] for item in images]
    )
    detector.main(args)
    assert json.loads(output.read_text()) == {"image_id": "two.png", "detections": []}
