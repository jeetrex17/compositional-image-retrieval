import numpy as np
import pytest

from cir.relation_fusion import align, rank_votes


def test_tied_items_share_rank_and_missing_evidence_abstains():
    values = np.array([[4, 0, 4, 2], [0, 0, 0, 0]], dtype=float)
    votes = rank_votes(values, positive_only=True)
    np.testing.assert_allclose(votes[0], [1 / 61.5, 0, 1 / 61.5, 1 / 63])
    assert not votes[1].any()
    np.testing.assert_allclose(rank_votes(np.ones((1, 2))), [[1 / 61.5] * 2])


def test_alignment_uses_query_and_image_identity_independently():
    x = np.array([[1, 2], [3, 4]])
    np.testing.assert_array_equal(
        align(x, ["b", "a"], ["a", "b"], ["a", "b"]), [[3, 4], [1, 2]]
    )
    with pytest.raises(ValueError):
        align(x, ["b", "b"], ["a", "b"], ["a", "b"])


def test_cli_joins_independent_files_and_writes_new_report(tmp_path):
    import json
    from cir.relation_fusion import main

    manifest = tmp_path / "manifest.jsonl"
    ids = ["photo-L", "photo-R"]
    rows = [
        dict(
            group="g",
            image_id=i,
            path=i + ".jpg",
            subject="cup",
            object="dog",
            relation=r,
        )
        for i, r in zip(ids, ["left", "right"], strict=True)
    ]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    np.savez(tmp_path / "moment.npz", fused=np.eye(2), image_ids=ids)
    np.savez(
        tmp_path / "regions.npz",
        owlv2_regions_96B=np.eye(2),
        image_ids=ids[::-1],
        query_ids=ids[::-1],
    )
    output = tmp_path / "report.json"
    args = [
        "--manifest",
        str(manifest),
        "--moment",
        str(tmp_path / "moment.npz"),
        "--grounded",
        str(tmp_path / "regions.npz"),
        "--output",
        str(output),
    ]
    assert main(args) == 0
    assert json.loads(output.read_text())["fusion"]["strict_correct"] == 1
    with pytest.raises(SystemExit):
        main(args)
