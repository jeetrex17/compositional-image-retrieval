import numpy as np
from cir.ref_prior import unary, choose
from cir.witness_rerank import features


def test_single_role_contributions_equal_original_features():
    slots = np.array(
        [[1, 50, 0, 0, 20, 20], [2, 80, 30, 20, 60, 70], [3, 90, 160, 30, 220, 240]],
        dtype=np.uint8,
    )
    m = {
        "coefficient": np.arange(28) * 0.01,
        "mean": np.arange(28) * 0.05,
        "scale": np.arange(28) + 1,
    }
    actual = unary(slots, m)
    for i in range(3):
        contributions = []
        for r in range(3):
            triples = np.array([np.roll(np.arange(3), r - i)])
            x = features(slots, triples, 0)[0]
            col = slice(r * 4, r * 4 + 4)
            contributions.append(
                ((x - m["mean"]) / m["scale"] * m["coefficient"])[col].sum()
            )
        np.testing.assert_allclose(actual[i], np.mean(contributions))


def test_candidates_ties_and_empty():
    assert choose(
        np.array([0.9, 0.9, 0.8, 0.1]),
        np.array([0.2, 0.3, 0.4, 1]),
        np.array([0.1, 0.6, 0.6, 0.8]),
        np.arange(4),
    ) == ([0, 1, 2], 0, 2, 1)
    assert choose(np.array([]), np.array([]), np.array([]), np.array([], int)) == (
        [],
        None,
        None,
        None,
    )


def test_prior_cli_endpoints_and_reproduction(tmp_path, monkeypatch):
    import json
    import sys
    from cir.ref_prior import main, report

    slots = np.array(
        [[[1, 80, 0, 0, 128, 128], [1, 150, 128, 128, 255, 255]]], dtype=np.uint8
    )
    scores = {
        "image_ids": np.array([8]),
        "sent_ids": np.array([7]),
        "slots": slots,
        "crop_scores": np.array([[[1.0, 0.0]]]),
        "whole_scores": np.ones((1, 1)),
    }
    panel = [{"image_id": 8, "sent_id": 7, "target_box": [0, 0, 0.5, 0.5]}]
    model = {
        "mean": [0.0] * 28,
        "scale": [1.0] * 28,
        "coefficient": ([1.0, 0.0, 0.0, 0.0] * 7),
    }
    panel_path = tmp_path / "panel.json"
    panel_path.write_text(json.dumps(panel))
    model_path = tmp_path / "model.json"
    model_path.write_text(json.dumps(model))
    score_path = tmp_path / "score.npz"
    np.savez(score_path, **scores)
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "--panel",
            str(panel_path),
            "--model",
            str(model_path),
            "--scores",
            str(score_path),
            "--output",
            str(output),
        ],
    )
    main()
    j = json.loads(output.read_text())
    assert j["whole_joint_at_5"]["counts"] == {
        "confidence": 0,
        "prior": 0,
        "text": 1,
        "oracle": 1,
    }
    assert j["source_grounding"]["prior_minus_text"]["lost"] == 1
    with np.testing.assert_raises(ValueError):
        report(panel, dict(scores, sent_ids=np.array([4])), model)
