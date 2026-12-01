import json

import pytest
from PIL import Image

from cir import relation_detect as detect


def test_normalized_boxes_order_cap_and_coco_placeholders():
    labels = ["__background__", "mouse", "N/A", "cup"]
    records = detect.normalize_detections(
        [[-3, 3, 12, 30], [2, 2, 5, 5], [4, 2, 10, 10], [1, 1, 1, 3]],
        [1, 2, 3, 1],
        [0.2, 0.99, 0.8, 1],
        labels,
        (10, 20),
        0.2,
        2,
    )
    assert records == [
        {"label": "cup", "score": 0.8, "box": [0.4, 0.1, 1.0, 0.5]},
        {"label": "mouse", "score": 0.2, "box": [0.0, 0.15, 1.0, 1.0]},
    ]
    assert detect.normalize_detections([], [], [], labels, (10, 10), 0.2, 24) == []
    with pytest.raises(ValueError):
        detect.normalize_detections([[1, 2, 3, 4]], [3], [], labels, (10, 10), 0.2, 24)


def test_recovers_interrupted_batches_and_preserves_published_result(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    Image.new("L", (3, 4)).save(root / "b.JPG")
    (root / "nested").mkdir()
    Image.new("RGB", (3, 4)).save(root / "nested" / "c.png")
    (root / "other.txt").write_text("ignore")
    output = tmp_path / "output.jsonl"
    files = detect.image_files(root)
    assert [p.relative_to(root).as_posix() for p in files] == ["b.JPG", "nested/c.png"]
    seen = []

    def score(batch):
        seen.extend(p.name for p in batch)
        if batch[0].name == "c.png":
            raise RuntimeError("interrupted")
        return [[] for p in batch]

    with pytest.raises(RuntimeError):
        detect.extract(root, files, output, {"id": 1}, score, 1)
    assert not output.exists()
    partial = tmp_path / "output.jsonl.partial"
    with partial.open("ab") as f:
        f.write(b'{"image_i')

    def recovered(batch):
        assert [p.name for p in batch] == ["c.png"]
        return [[]]

    detect.extract(root, files, output, {"id": 1}, recovered, 1)
    original = output.read_bytes()
    assert [json.loads(line)["image_id"] for line in original.splitlines()] == [
        "b.JPG",
        "nested/c.png",
    ]
    detect.extract(root, files, output, {"id": 1}, lambda _: pytest.fail(), 1)
    with pytest.raises(ValueError, match="settings"):
        detect.extract(root, files, output, {"id": 1}, lambda _: pytest.fail(), 4)
    assert output.read_bytes() == original
    with pytest.raises(ValueError, match="settings"):
        detect.extract(root, files, output, {"id": 2}, lambda _: pytest.fail(), 4)
    with pytest.raises(ValueError):
        detect.image_files(tmp_path / "void")


def test_cli_records_pinned_inputs_and_uses_relative_image_ids(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    root = tmp_path / "gallery"
    root.mkdir()
    Image.new("RGB", (3, 4)).save(root / "a.jpg")
    weights = tmp_path / "weights"
    weights.write_bytes(b"example")
    out = tmp_path / "test.jsonl"
    args = [
        "--images",
        str(root),
        "--weights",
        str(weights),
        "--output",
        str(out),
        "--device",
        "cpu",
    ]
    with pytest.raises(SystemExit):
        detect.main(args)
    monkeypatch.setattr(detect, "WEIGHTS_SHA256", detect.digest(weights))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            __version__="x",
            backends=SimpleNamespace(cudnn=SimpleNamespace(enabled=False)),
        ),
    )
    monkeypatch.setitem(sys.modules, "torchvision", SimpleNamespace(__version__="y"))
    monkeypatch.setattr(detect, "load_detector", lambda *args: ("model", ["cat"]))

    def score(model, categories, paths, device, threshold, limit):
        assert (model, categories, device, threshold, limit) == (
            "model",
            ["cat"],
            "cpu",
            0.2,
            24,
        )
        return [[{"label": "cat", "box": [0, 0, 1, 1], "score": 0.55}] for _ in paths]

    monkeypatch.setattr(detect, "infer_batch", score)
    detect.main(args)
    assert json.loads(out.read_text())["image_id"] == "a.jpg"
    assert json.loads((tmp_path / "test.jsonl.meta.json").read_text())[
        "weights_sha256"
    ] == detect.digest(weights)
    metadata = json.loads((tmp_path / "test.jsonl.meta.json").read_text())
    assert metadata["cudnn_enabled"] is False
    assert metadata["batch_size"] == 4
    with pytest.raises(SystemExit):
        detect.main([*args, "--batch-size", "0"])


def test_invalid_boxes_and_unowned_output_are_rejected(tmp_path):
    for q in [([0, 0, float("nan"), 3], 1, 0.5), ([0, 0, 2, 2], 5, 0.6)]:
        with pytest.raises(ValueError):
            detect.normalize_detections(
                [q[0]], [q[1]], [q[2]], ["NA", "cup"], (10, 10), 0.2, 2
            )
    p = tmp_path / "img.jpg"
    Image.new("RGB", (1, 1)).save(p)
    final = tmp_path / "old.jsonl"
    final.write_text("unowned")
    with pytest.raises(ValueError, match="no matching settings"):
        detect.extract(tmp_path, [p], final, {}, lambda _: [], 1)
    assert final.read_text() == "unowned"


def test_fake_detector_inference_batch_decodes_rgb_images(monkeypatch, tmp_path):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace
    import numpy as np

    real = tmp_path / "test.png"
    Image.new("L", (10, 20)).save(real)

    class Tensor:
        def to(self, device):
            assert device == "cpu"
            return self

    def to_tensor(image):
        assert image.mode == "RGB"
        return Tensor()

    def model(tensors):
        assert len(tensors) == 1
        return [
            {
                "boxes": np.array([[1, 2, 5, 8]]),
                "labels": np.array([1]),
                "scores": np.array([0.55]),
            }
        ]

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext)
    )
    monkeypatch.setitem(
        sys.modules,
        "torchvision.transforms.functional",
        SimpleNamespace(to_tensor=to_tensor),
    )
    assert detect.infer_batch(model, ["background", "cup"], [real], "cpu", 0.2, 24) == [
        [{"label": "cup", "score": 0.55, "box": [0.1, 0.1, 0.5, 0.4]}]
    ]
