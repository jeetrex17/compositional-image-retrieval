import numpy as np
import pytest
from PIL import Image

from cir.layout_crops import CropVerifier


def row(box, label="instrument", score=0.8):
    return {"box": box, "label": label, "score": score}


def test_plain_labels_competing_regions_and_invalid_proposal():
    labels = ("instrument", "notepad")
    regions = [
        row([0, 0, 0.3, 0.3]),
        row([0.4, 0, 0.8, 0.4], score=0.4),
        row([0, 0.5, 0.7, 1], "notepad"),
        row([0.4, 0.5, 1, 1], "notepad"),
        row([0, 0, 0, 0]),
        row([1, 1, 2, 2]),
    ]

    def logits(images, terms):
        assert terms == (*labels, "object")
        assert [image.size for image in images] == [
            (30, 30),
            (40, 40),
            (70, 50),
            (60, 50),
            (100, 100),
        ]
        return np.array(
            [[-5, -9, -8], [-2, -8, -8], [-8, -6, -6.1], [-9, -7, -11], [-5, -8, -11]]
        )

    found = CropVerifier(logits).verify(Image.new("RGB", (100, 100)), regions, labels)
    assert [r["box"] for r in found] == [regions[1]["box"], regions[3]["box"]]
    assert found[0]["score"] <= 0.4 and regions[1]["score"] == 0.4


def test_two_clear_instances_survive_relative_score_gap():
    rows = [row([0, 0, 0.3, 0.3]), row([0.5, 0, 1, 0.5])]
    crop = CropVerifier(lambda *_: np.array([[-5, -9], [-1, -7], [-7, -10]]))
    assert len(crop.verify(Image.new("RGB", (50, 50)), rows, ("instrument",))) == 2


def test_missing_role_short_circuits_and_model_errors_are_visible():
    image = Image.new("RGB", (10, 10))
    rows = [row([0, 0, 1, 1])]
    crop = CropVerifier(lambda *_: np.full((2, 2), np.nan))
    assert crop.verify(image, rows, ("instrument", "notepad")) == []
    with pytest.raises(ValueError):
        crop.verify(image, rows, ("instrument",))


def test_checkpoint_batches_crops_and_reuses_text_weights(monkeypatch, tmp_path):
    import torch
    from types import SimpleNamespace
    from transformers import AutoModel, AutoProcessor
    from cir.layout_crops import load_crop_verifier

    calls = []

    class Processor:
        def __call__(self, *, text=None, images=None, **kwargs):
            count = len(text if text else images)
            calls.append(("text" if text else "images", count))
            from transformers.feature_extraction_utils import BatchFeature

            return BatchFeature({"x": torch.ones(count, 3)})

    class Model(torch.nn.Module):
        config = SimpleNamespace(
            text_config=SimpleNamespace(max_position_embeddings=64)
        )
        logit_scale = torch.tensor(1)
        logit_bias = torch.tensor(0)

        def get_image_features(self, x):
            return x

        def get_text_features(self, x):
            return x

    monkeypatch.setattr(AutoModel, "from_pretrained", lambda *a, **kw: Model())
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *a, **kw: Processor())
    verify = load_crop_verifier(tmp_path, "cpu")
    images = [Image.new("RGB", (8, 8))] * 6
    for _ in range(2):
        assert verify.logits(images, ("cat", "dog")).shape == (6, 2)
    assert calls == [
        ("text", 2),
        ("images", 4),
        ("images", 2),
        ("images", 4),
        ("images", 2),
    ]


def test_cli_checks_crop_model_and_passes_lazy_factory(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import uvicorn
    from cir import cli, layout_crops, web

    monkeypatch.setattr(
        cli, "open_gallery", lambda _: (None, None, SimpleNamespace(device="cpu"))
    )
    received = {}
    monkeypatch.setattr(web, "create_app", lambda *a, **kw: received.update(kw))
    monkeypatch.setattr(uvicorn, "run", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        layout_crops, "load_crop_verifier", lambda path, device: (path, device)
    )
    args = [
        "serve",
        "--index-dir",
        str(tmp_path),
        "--layout-crop-model",
        str(tmp_path / "crop"),
    ]
    assert cli.main(args) == 1
    args += ["--layout-model", str(tmp_path)]
    assert cli.main(args) == 1
    (tmp_path / "crop").mkdir()
    assert cli.main(args) == 0
    assert received["layout_crop_factory"]() == (tmp_path / "crop", "cpu")


def test_contextual_class_disagreement_filters_larger_object_fragments():
    rows = [row([0, 0.1, 0.5, 0.9], "parcel"), row([0.65, 0.3, 0.85, 0.7], "vehicle")]
    suitcase = row([0.2, 0, 1, 1], "suitcase", 0.95)

    def logits(images, labels):
        assert labels == ("parcel", "vehicle", "object", "suitcase")
        assert images[-1].size == (100, 100)
        return np.array(
            [[-2, -9, -6, -4], [-8, -2, -8, -7], [-8, -8, -9, -1], [-10, -9, -9, -2]]
        )

    candidates = CropVerifier(logits).verify(
        Image.new("RGB", (100, 100)), rows, ("parcel", "vehicle"), [suitcase]
    )
    assert [r["label"] for r in candidates] == ["vehicle"]


def test_smaller_foreground_item_does_not_veto_its_background_object():
    photo = Image.new("RGB", (40, 40))
    page = row([0, 0, 1, 1], "notebook")
    scissors = row([0, 0.2, 0.8, 0.9], "scissors", 0.98)

    def logits(images, labels):
        assert labels == ("notebook", "object")
        return np.array([[-4.0, -8.0], [-6.0, -8.0]])

    assert CropVerifier(logits).verify(photo, [page], ("notebook",), [scissors])
