import numpy as np
from PIL import Image
import pytest
from cir.frontier_intervention import bounds, edits, geometry, summarize


def test_edit_uses_same_pixels_outside_gold_region():
    arr = np.arange(6 * 6 * 3, dtype=np.uint8).reshape(6, 6, 3)
    im = Image.fromarray(arr)
    box = bounds([0, 0.2, 0.5, 1], im.size)
    assert box == (0, 1, 3, 6)
    for name, edited in edits(im, box).items():
        values = np.asarray(edited)
        assert (values[:, 3:] == arr[:, 3:]).all()
        assert (values[0] == arr[0]).all()
        assert not (values[1:, :3] == arr[1:, :3]).all()
        if name == "grey":
            assert (values[1:, :3] == 128).all()
    assert np.array_equal(np.asarray(im), arr)


def test_geometry_and_additive_image_only_shift():
    assert geometry((0, 0, 3, 2), (2, 0, 4, 3)) == pytest.approx((0.2, 1.0))
    x = np.array([[[0.3, 0.5], [0.7, 0.2]], [[0.4, 0.6], [0.1, 0.3]]])
    swapped = x + np.array([[[3.0, 7.0], [3.0, 7.0]]])
    a = summarize(x)
    b = summarize(swapped)
    assert a["mean_D"] == pytest.approx(b["mean_D"])
    assert a["both_correct"] == 1
    assert a["mean_D"] == pytest.approx(0.35)
    assert summarize(x[:0]) is None


def test_full_scoring_report_preserves_paired_matrices(tmp_path, monkeypatch):
    import json
    from argparse import Namespace
    from cir import frontier_intervention as mod

    files = []
    for i in range(2):
        img = Image.new("RGB", (12, 8), color=(i * 120, 0, 3))
        img.save(tmp_path / f"{i}.jpg")
        rows = [
            dict(
                image_id=i,
                category_id=2,
                ann_id=i * 2 + j,
                sent_id=i * 2 + j,
                target_box=[j * 0.5, 0, j * 0.5 + 0.4, 0.8],
                text=f"target {j}",
                image=f"{i}.jpg",
            )
            for j in range(2)
        ]
        files.append(rows)
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps(files))
    (tmp_path / "model.safetensors").write_bytes(b"mock")
    monkeypatch.setattr(
        mod, "TINY_WEIGHTS", mod.file_hash(tmp_path / "model.safetensors")
    )
    scores = np.arange(32, dtype=np.float32).reshape(4, 8)

    def forward(paths, texts, model, device, batch):
        assert len(paths) == 8 and len(texts) == 4 and batch == 8
        assert all(p.is_file() for p in paths)
        return scores

    monkeypatch.setattr(mod, "tiny_scores", forward)
    result = tmp_path / "report.json"
    mod.run(
        Namespace(
            encoder="tinyclip", model=tmp_path, panel=panel, out=result, device="cpu"
        )
    )
    report = json.loads(result.read_text())
    grey = report["methods"]["grey"]
    assert grey["summary"]["all"]["D_zero"] == 2
    assert grey["summary"]["overlap"] is None
    np.testing.assert_array_equal(grey["score_matrices"][1], scores[2:4, 4:8:2])
    np.testing.assert_array_equal(
        report["methods"]["blur"]["score_matrices"][0], scores[0:2, 1:4:2]
    )
    with pytest.raises(ValueError):
        mod.evaluate(np.zeros((2, 2)), report["cases"])
    with pytest.raises(ValueError):
        bounds([1, 2], (10, 10))
    with pytest.raises(ValueError):
        bounds([1, 1, 0, 0], (10, 10))


def test_joint_diagnostic_checks_matching_expressions():
    from cir.frontier_intervention import association

    swap = dict(
        rows=[dict(image_id=1, sent_ids=[7, 8], available=True, both_grounded=False)]
    )
    masked = dict(
        cases=[dict(image_id=1, sent_ids=[7, 8])],
        methods={"grey": {"score_matrices": [[[0, 1], [1, 0]]]}},
    )
    table = association(swap, masked)["grey"]["all"]
    assert (
        table["crop_missed"]["both_expected"] == 1 and table["rate_difference"] is None
    )
    masked["cases"][0]["sent_ids"] = [8, 7]
    with pytest.raises(ValueError):
        association(swap, masked)
