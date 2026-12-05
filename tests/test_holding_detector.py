import numpy as np
import pytest
from PIL import Image

from cir import holding_detector as detector


def test_image_grounding_suppresses_overlaps_only_within_each_role():
    # Square padded OWL coordinates, in an image twice as wide as tall.
    boxes = np.array(
        [
            [0.3, 0.2, 0.4, 0.4],
            [0.31, 0.2, 0.4, 0.4],
            [0.5, 0.5, 0.1, 0.2],
            [0.2, 0.97, 0.1, 0.01],
        ]
    )
    logits = np.array([[6, 4], [4, -20], [-20, 5], [10, 10]])
    hits = detector.decode_detections(logits, boxes, (200, 100))
    assert [hit["label"] for hit in hits] == ["hand", "object", "object"]
    assert hits[0]["score"] > 0.99
    assert hits[0]["box"] == pytest.approx([0.1, 0, 0.5, 0.8])
    assert hits[1]["box"] == pytest.approx([0.45, 0.8, 0.55, 1])


def test_detector_grounds_dynamic_object_and_reuses_checkpoint(monkeypatch, tmp_path):
    loads, calls = [], []

    def load(path, device):
        loads.append((path, device))
        return object(), object(), object()

    def forward(model, processor, dtype, device, image, texts):
        calls.append((image.mode, texts))
        return np.array([[3.0, 4.0]]), np.array([[0.5, 0.5, 0.4, 0.4]])

    class Pose:
        def __init__(self, path, device):
            assert device == "cpu"

        def detect(self, image):
            return [{"label": "person", "box": [0, 0, 1, 1], "wrists": []}]

    monkeypatch.setattr(detector, "WristPose", Pose)
    monkeypatch.setattr(detector, "load_owl", load)
    monkeypatch.setattr(detector, "forward", forward)
    model = detector.HoldingDetector(tmp_path, device="cpu")
    with Image.new("RGBA", (2, 2)) as image:
        assert len(model.detect([image, image], "spatula")) == 2
        assert len(model.detect([image], "stylus")[0]) == 3
    assert len(loads) == 1
    assert all(mode == "RGB" for mode, _ in calls)
    assert "spatula" in calls[0][1][1] and "stylus" in calls[-1][1][1]


def test_detector_rejects_invalid_term_before_loading_model():
    model = detector.HoldingDetector(device="cpu")
    with pytest.raises(ValueError, match="object"):
        model.detect([], " ")


def test_layout_prompts_keep_actual_names_and_skip_pose(monkeypatch, tmp_path):
    calls, loads = [], []

    def load(*args):
        loads.append(args)
        return object(), object(), object()

    def forward(model, processor, dtype, device, image, prompts):
        calls.append(prompts)
        return np.array([[4.0, 4.0]]), np.array([[0.3, 0.2, 0.4, 0.4]])

    monkeypatch.setattr(detector, "load_owl", load)
    monkeypatch.setattr(detector, "forward", forward)
    model = detector.HoldingDetector(tmp_path, device="cpu")
    with Image.new("RGB", (200, 100)) as image:
        rows = model.detect_objects([image, image], ["easel", "canvas", "easel"])
        assert [d["label"] for d in rows[1]] == ["easel", "canvas"]
        assert rows[0][0]["box"] == pytest.approx([0.1, 0, 0.5, 0.8])
        model.detect_objects([image], ["pen", "notebook"])
    assert calls == [("an easel", "a canvas")] * 2 + [("a pen", "a notebook")]
    assert len(loads) == 1 and model._pose is None


@pytest.mark.parametrize("terms", [[], [""], ["a" * 121], "pencil"])
def test_bad_layout_prompt_rejected_before_loading(terms):
    with pytest.raises(ValueError):
        detector.HoldingDetector().detect_objects([], terms)
