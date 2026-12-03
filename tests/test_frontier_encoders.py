import numpy as np
import pytest
from PIL import Image

from cir.frontier_encoders import pixel_bounds, score_layout, stage_images, read_panel


def test_crops_round_outwards_and_preserve_pixels(tmp_path):
    image = Image.new("RGB", (10, 20), color=(1, 3, 5))
    image.save(tmp_path / "1.png")
    slots = np.zeros((1, 16, 6), dtype=np.uint8)
    slots[0, 3] = [1, 2, 51, 26, 128, 230]
    images, positions = stage_images([{"image": "1.png"}], tmp_path, slots, tmp_path)
    assert positions == [(0, -1), (0, 3)]
    assert images[0] == tmp_path / "1.png"
    assert pixel_bounds(slots[0, 3, 2:], image.size) == (2, 2, 6, 19)
    with Image.open(images[1]) as crop:
        assert crop.size == (4, 17)
        assert crop.getpixel((0, 0)) == (1, 3, 5)


def test_matrix_preserves_slots_and_negatives():
    matrix = np.array([[0.2, -0.1, 0.5], [-0.3, 0.3, -0.5]], dtype=np.float32)
    whole, crops = score_layout(matrix, [(0, -1), (0, 5), (1, -1)], 2)
    np.testing.assert_array_equal(whole, matrix[:, [0, 2]])
    np.testing.assert_array_equal(crops[:, 0, 5], matrix[:, 1])
    assert np.isneginf(crops[:, 1]).all()


def test_reject_duplicate_ids_and_escaping_path(tmp_path):
    import json

    p = tmp_path / "panel.json"
    row = dict(image_id=1, sent_id=2, text="woman in blue", image="a.jpg")
    p.write_text(json.dumps([row, row]))
    with pytest.raises(ValueError):
        read_panel(p)
    p.write_text(json.dumps([{**row, "image": "../hidden.jpg"}]))
    with pytest.raises(ValueError):
        read_panel(p)


def test_pipeline_persists_full_gallery_and_original_slot_ids(tmp_path, monkeypatch):
    from argparse import Namespace
    import json
    from cir import frontier_encoders as mod

    panel = tmp_path / "panel.json"
    rows = [
        {"image_id": i, "sent_id": i + 10, "text": "a target", "image": f"{i}.jpg"}
        for i in (1, 2)
    ]
    for r in rows:
        Image.new("RGB", (4, 4)).save(tmp_path / r["image"])
    panel.write_text(json.dumps(rows))
    index = tmp_path / "index.npz"
    slots = np.zeros((2, 16, 6), np.uint8)
    slots[0, 3] = [1, 200, 0, 0, 255, 255]
    np.savez(index, image_ids=["000000000002.jpg", "000000000001.jpg"], regions=slots)
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"mock")
    monkeypatch.setattr(mod, "TINY_WEIGHTS", mod.file_hash(weights))

    class Encoder:
        def __init__(self, model, device):
            pass

        def encode_images(self, images):
            return np.tile([0.6, 0.8], (len(images), 1))

        def encode_texts(self, texts):
            return np.tile([0.0, 1.0], (len(texts), 1))

    monkeypatch.setattr(mod, "CLIPEncoder", Encoder)
    a = Namespace(
        panel=panel,
        index=index,
        encoder="tinyclip",
        model=tmp_path,
        device="cpu",
        out=tmp_path / "out.npz",
        report=tmp_path / "report.json",
    )
    mod.run(a)
    with np.load(a.out) as d:
        np.testing.assert_allclose(d["whole_scores"], 0.8)
        np.testing.assert_allclose(d["crop_scores"][:, 1, 3], 0.8)
        assert np.isneginf(d["crop_scores"][:, 0]).all()
        assert d["image_ids"].tolist() == [1, 2]
    assert json.loads(a.report.read_text())["crops"] == 1
    with pytest.raises(ValueError):
        mod.score_layout(np.zeros((3, 3)), [], 3)
