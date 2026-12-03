import numpy as np
import pytest

from cir.grounding_frontier import evaluate, swaps


def example():
    ids = [2, 1, 3]
    panel = [
        {
            "image_id": i,
            "sent_id": i + 5,
            "category_id": 1 if i != 3 else 2,
            "target_box": [0, 0, 0.5, 0.5],
        }
        for i in ids
    ]
    return panel, dict(
        image_ids=np.array(ids),
        sent_ids=np.array(ids) + 5,
        whole_scores=np.eye(3),
        crop_scores=np.array(
            [
                [[0.2, 0.8], [0.8, 0.2], [-np.inf, -np.inf]],
                [[0.8, 0.2], [0.8, 0.2], [-np.inf, -np.inf]],
                [[0.2, 0.8], [0.2, 0.8], [-np.inf, -np.inf]],
            ]
        ),
        boxes=np.array([[[0.5, 0.5, 1, 1], [0, 0, 0.5, 0.5]]] * 3),
        confidences=np.array([[0.9, 0.7], [0.9, 0.7], [0, 0]]),
    )


def test_paired_metrics_and_empty_image_and_ties():
    panel, scores = example()
    result = evaluate(panel, scores)
    rows = result["rows"]
    assert [r["crop_slot"] for r in rows] == [1, 0, None]
    assert [r["rank_crop"] for r in rows] == [2, 1, 3]
    assert result["primary"]["corrected"] == 1
    assert result["primary"]["gained_fraction"] == pytest.approx(1 / 3)
    assert result["rankings"]["whole"]["1"]["source_count"] == 3
    assert result["rankings"]["whole"]["1"]["oracle"]["joint_count"] == 2
    assert result["control"]["eligible"] == 2


def test_swaps_and_mismatched_ids():
    assert swaps([8, 2, 1], [5, 5, 4]) == [1, 0, None]
    panel, scores = example()
    with pytest.raises(ValueError):
        evaluate(panel, dict(scores, image_ids=np.array([1, 2, 3])))


def test_cli_writes_fingerprinted_public_rows(tmp_path, monkeypatch):
    import json
    import sys
    from cir.grounding_frontier import main

    panel, scores = example()
    for row in panel:
        row["text"] = "private human expression"
    p = tmp_path / "panel.json"
    s = tmp_path / "scores.npz"
    out = tmp_path / "out.json"
    p.write_text(json.dumps(panel))
    np.savez(s, **scores)
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval", "--panel", str(p), "--scores", str(s), "--output", str(out)],
    )
    main()
    report = json.loads(out.read_text())
    assert report["queries"] == 3 and len(report["scores_sha256"]) == 64
    assert "private human" not in out.read_text()


def test_rejects_invalid_crop_mask():
    panel, scores = example()
    invalid = np.zeros_like(scores["crop_scores"])
    with pytest.raises(ValueError, match="missing slot"):
        evaluate(panel, dict(scores, crop_scores=invalid))


def test_report_matches_sorting_all_images_and_every_candidate_tie():
    rng = np.random.default_rng(772)
    n, k = 13, 5
    ids = rng.permutation(n)
    whole = rng.integers(0, 3, size=(n, n)).astype(float)
    crop = rng.integers(0, 4, size=(n, n, k)).astype(float)
    confidences = rng.integers(0, 3, size=(n, k)).astype(float) / 3
    crop[:, confidences == 0] = -np.inf
    boxes = np.broadcast_to([0.0, 0.0, 0.6, 0.6], (n, k, 4)).copy()
    boxes[:, -1] = [0.5, 0.5, 1.0, 1.0]
    panel = [
        {
            "image_id": int(i),
            "sent_id": 100 + int(i),
            "category_id": int(i % 2),
            "target_box": [0.0, 0.0, 0.6, 0.6],
        }
        for i in ids
    ]
    result = evaluate(
        panel,
        dict(
            image_ids=ids,
            sent_ids=100 + ids,
            boxes=boxes,
            confidences=confidences,
            crop_scores=crop,
            whole_scores=whole,
        ),
    )
    for i, row in enumerate(result["rows"]):
        for name, values in [("whole", whole[i]), ("crop", crop[i].max(axis=1))]:
            ordering = sorted(range(n), key=lambda j: (-values[j], ids[j]))
            assert row["rank_" + name] == 1 + ordering.index(i)
        live = [s for s in range(k) if confidences[i, s] > 0]
        slot = min(live, key=lambda s: (-crop[i, i, s], s)) if live else None
        assert row["crop_slot"] == slot
        assert row["crop_iou"] == (
            1.0
            if slot is not None and slot < k - 1
            else pytest.approx(0.01 / 0.60)
            if slot == k - 1
            else 0.0
        )


def test_category_free_external_panel_excludes_wording_control():
    panel, scores = example()
    external = [{k: v for k, v in row.items() if k != "category_id"} for row in panel]
    result = evaluate(external, scores)
    assert result["control"] == {
        "eligible": 0,
        "matched": 0,
        "swapped": 0,
        "difference": None,
    }
    assert result["rankings"]["whole"]["1"]["source_count"] == 3
    with pytest.raises(ValueError, match="partial category"):
        evaluate([panel[0], *external[1:]], scores)
