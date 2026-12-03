from itertools import combinations
from math import comb

import numpy as np

from cir.ref_consensus import choose, remaining_bound, selective


def test_agreement_resolves_an_outlier_and_skips_absence():
    left, right = [0, 0, 0.4, 0.4], [0.6, 0.6, 1, 1]
    box, confidence = choose([left, right, right])
    np.testing.assert_equal(box, right)
    assert confidence == 0.5
    assert choose([None, left, right]) == (left, 0.0)
    assert choose([None, None, None]) == (None, 0.0)


def test_bound_covers_the_finite_population_under_random_sampling():
    n, k, failures = 12, 6, 5
    bad = 0
    for indices in combinations(range(n), k):
        seen = sum(i < failures for i in indices)
        bad += failures - seen > remaining_bound(n, k, seen, 0.1)
    assert bad / comb(n, k) <= 0.1
    assert remaining_bound(8, 0, 0, 0.01) == 8


def test_selective_uses_only_revealed_labels_for_decision():
    ids = np.arange(128)
    perfect = np.ones(128, dtype=bool)
    plan = selective(ids, ids / 128, perfect, 377)
    assert plan["chosen_prefix"] == 128
    changed = np.array([i in plan["calibration_image_ids"] for i in ids])
    assert selective(ids, ids / 128, changed, 377)["chosen_prefix"] == 128
    assert selective(ids, ids / 128, ~perfect, 377)["chosen_prefix"] == 0


def test_replay_rejects_misaligned_scores(tmp_path, monkeypatch):
    import json
    import sys
    import pytest
    from cir.ref_consensus import main, crop_diagonal

    n = 128
    ids = np.arange(n)
    box = [0.0, 0.0, 1.0, 1.0]
    panel = [dict(image_id=i, sent_id=i + 500, target_box=box) for i in range(n)]
    (tmp_path / "panel.json").write_text(json.dumps(panel))
    (tmp_path / "consensus-policy.json").write_text('{"partition_seed":2026}')
    all_boxes = np.broadcast_to(box, (n, n, 4))
    np.savez(tmp_path / "owl.npz", image_id=ids, sent_id=ids + 500, boxes=all_boxes)
    for name in ("siglip2", "tinyclip"):
        np.savez(
            tmp_path / (name + ".npz"),
            image_ids=ids,
            sent_ids=ids + 500,
            crop_scores=np.ones((n, n, 1)),
            boxes=all_boxes[:, :1, :],
        )
    monkeypatch.setattr(
        sys, "argv", ["replay", "--data", str(tmp_path), "--results", str(tmp_path)]
    )
    main()
    out = json.loads((tmp_path / "consensus-results.json").read_text())
    assert out["counts"]["consensus"] == 128
    assert out["selective"]["chosen_prefix"] == 128
    with pytest.raises(ValueError, match="order"):
        crop_diagonal(tmp_path / "tinyclip.npz", ids[::-1], ids + 500)
