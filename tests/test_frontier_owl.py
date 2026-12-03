import numpy as np
import pytest
from cir.frontier_owl import choose_boxes, evaluate, input_rows


def test_patch_selection_padded_box_and_tie_order():
    logits = np.array([[3, 0], [3, 4]])
    proposals = np.array([[0.25, 0.25, 0.5, 0.5], [0.75, 0.75, 0.5, 0.5]])
    scores, boxes = choose_boxes(logits, proposals, (200, 100))
    np.testing.assert_equal(scores, [3, 4])
    np.testing.assert_equal(boxes, [[0, 0, 0.5, 1], [0.5, 1, 1, 1]])


def test_source_joint_does_not_credit_wrong_box():
    gold = np.array([[0, 0, 1, 1]] * 2)
    scores = np.array([[1, 2], [3, 4]])
    boxes = np.zeros((2, 2, 4))
    boxes[0, 0] = gold[0]
    result = evaluate([10, 11], [20, 21], gold, scores, boxes)
    assert result["metrics"]["1"]["source_hits"] == 1
    assert result["metrics"]["1"]["joint_hits"] == 0
    assert result["metrics"]["5"]["joint_hits"] == 1
    assert result["grounded_given_source"] == 1


def test_scoring_projection_excludes_annotation_and_checks_identity():
    row = dict(
        image_id=1,
        sent_id=5,
        text="dog",
        image="images/1.jpg",
        target_box=[1] * 4,
        category="dog",
    )
    assert input_rows([row]) == [(1, 5, "dog", "images/1.jpg")]
    with pytest.raises(ValueError):
        input_rows([row, row])


def test_fixed_rank_respects_empty_slots_and_duplicate_source(tmp_path):
    from cir.frontier_owl import fixed_rank

    rows = [
        dict(
            image_id=i,
            sent_id=5 + i,
            text="a",
            image=f"{i}.jpg",
            target_box=[0, 0, 1, 1],
        )
        for i in (0, 1)
    ]
    common = dict(
        image_ids=[0, 1],
        sent_ids=[5, 6],
        whole_scores=np.eye(2),
        crop_scores=np.full((2, 2, 16), -np.inf),
        boxes=np.ones((2, 16, 4)),
    )
    owl = tmp_path / "owl.npz"
    enc = tmp_path / "model.npz"
    np.savez(
        owl, image_id=[0, 1], sent_id=[5, 6], boxes=np.tile([0, 0, 1, 1], (2, 2, 1))
    )
    np.savez(enc, **common)
    assert fixed_rank(rows, owl, enc)["metrics"]["5"]["corrected"] == 2
    np.savez(enc, **{**common, "image_ids": [1, 0]})
    with pytest.raises(ValueError):
        fixed_rank(rows, owl, enc)


def test_distinct_objectives_match_exhaustive():
    from itertools import permutations
    from cir.frontier_twins import assignment
    from cir.witness_audit import iou

    rng = np.random.default_rng(14)
    for _ in range(20):
        xy = rng.random((8, 2)) * 0.7
        boxes = np.c_[xy, xy + 0.3]
        s = rng.integers(0, 4, (8, 2)).astype(float)
        expected = min(
            (
                (i, j)
                for i, j in permutations(range(8), 2)
                if iou(boxes[i], boxes[j]) < 0.5
            ),
            key=lambda ij: (-s[ij[0], 0] - s[ij[1], 1], ij),
        )
        assert assignment(s, boxes) == expected


def test_twin_sparse_unavailable():
    from cir.frontier_twins import assignment

    assert assignment(np.ones((2, 2)), np.array([[0, 0, 0.5, 0.5]] * 2)) is None


def test_full_inference_path_roundtrip_with_fixed_network_outputs(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    import json
    from PIL import Image
    import cir.frontier_owl as evaluator

    im = Image.new("RGB", (10, 10), "blue")
    rows = []
    for i in range(2):
        im.save(tmp_path / f"{i}.png")
        rows.append(
            dict(
                image_id=i,
                sent_id=i + 10,
                text="a region",
                image=f"{i}.png",
                target_box=[0, 0, 1, 1],
            )
        )
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps(rows))
    model = SimpleNamespace(
        config=SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=16))
    )
    proc = SimpleNamespace(
        tokenizer=lambda texts, **kw: {"input_ids": [[1, 2, 3]] * len(texts)}
    )
    monkeypatch.setattr(evaluator, "load_owl", lambda *args: (model, proc, "float32"))
    monkeypatch.setattr(
        evaluator,
        "forward",
        lambda *args: (np.array([[1.0, 2.0]]), np.array([[0.5, 0.5, 1.0, 1.0]])),
    )
    result = tmp_path / "report.json"
    evaluator.run(panel, tmp_path, "cpu", tmp_path / "out.npz", result)
    j = json.loads(result.read_text())
    assert j["grounded_given_source"] == 2 and j["truncated_queries"] == 0
    assert [r["source_rank"] for r in j["rows"]] == [1, 2]


def test_twin_full_run_with_fixed_network_outputs(tmp_path, monkeypatch):
    from PIL import Image
    import json
    import cir.frontier_twins as twins

    Image.new("RGB", (10, 10), "blue").save(tmp_path / "im.png")
    targets = [[0, 0, 0.5, 1], [0.5, 0, 1, 1]]
    pair = [
        dict(image_id=4, image="im.png", text=s, sent_id=i, target_box=t)
        for i, (s, t) in enumerate(zip(["left", "right"], targets))
    ]
    (tmp_path / "swap-panel.json").write_text(json.dumps([pair]))
    monkeypatch.setattr(twins, "load_owl", lambda *args: (None, None, None))
    monkeypatch.setattr(
        twins,
        "forward",
        lambda *args: (
            np.array([[5, 1], [2, 4]]),
            np.array([[0.25, 0.5, 0.5, 1], [0.75, 0.5, 0.5, 1]]),
        ),
    )
    result = tmp_path / "report.json"
    twins.owl_twins(tmp_path, result, tmp_path, "cpu")
    j = json.loads(result.read_text())
    assert all(m["both"] == 1 for m in j["methods"].values())
    assert j["rows"][0]["contrastive"]["indices"] == [0, 1]
    assert j["ceiling"] == {"distinct": 1, "overlap_constrained": 1}
    assert j["posthoc_selected_rank"]["distinct"] == {"top10": 2, "median": 1.0}
    result.unlink()
    twins.replay(tmp_path, result)
    assert json.loads(result.read_text()) == j


def test_twin_abstention_has_no_grounded_predictions():
    from cir.frontier_twins import outcome

    row = outcome(None, np.empty((0, 4)), [[0, 0, 1, 1]] * 2)
    assert not row["both"] and row["correct"] == [False, False]


def test_distinct_ceiling_rejects_duplicate_patch_geometry():
    from cir.frontier_twins import ceiling

    assert ceiling(np.array([[0, 0, 1, 1]] * 2), [[0, 0, 1, 1]] * 2) == (False, False)
    p = [[0, 0, 0.4, 1], [0.6, 0, 1, 1]]
    assert ceiling(np.array(p), p) == (True, True)


def test_fixed_rank_cli_protects_primary_output(tmp_path, monkeypatch):
    import json
    import sys
    import cir.frontier_owl as evaluator

    panel = tmp_path / "panel.json"
    panel.write_text("[]")
    argv = ["owl", "--fixed-rank", "model.npz", "--panel", str(panel), "--output"]
    primary = tmp_path / "owl.json"
    primary.write_text("keep")
    monkeypatch.setattr(sys, "argv", argv + [str(primary)])
    with pytest.raises(SystemExit):
        evaluator.main()
    assert primary.read_text() == "keep"
    dest = tmp_path / "comparison.json"
    monkeypatch.setattr(sys, "argv", argv + [str(dest)])
    monkeypatch.setattr(evaluator, "fixed_rank", lambda *args: {"queries": 128})
    evaluator.main()
    assert json.loads(dest.read_text()) == {"model": {"queries": 128}}
