import json
from collections import Counter

import numpy as np
import pytest

from cir import scene_transfer_dense as dense


def query(a, axis):
    return {"key": [a, "person", a, axis], "positive": [1, 2], "foil": [3, 4]}


def test_annotation_candidate_selection_repeatability_and_explicit_zeros():
    rows = [
        query(a, axis)
        for a in ("cat", "car", "cow", "dog", "bicycle")
        for axis in ("horizontal", "vertical")
    ]
    counts = {
        i: Counter({"person": 1, "dog": 2, "cat": 2, "car": 2, "bicycle": 2, "cow": 2})
        for i in range(1, 15)
    }
    counts[15] = Counter({"person": 2, "cat": 1})
    panel = dense.select_candidates(rows, counts)
    assert dense.select_candidates(list(reversed(rows)), counts) == panel
    assert len(panel) == 8
    assert [q["key"][-1] for q in panel] == ["horizontal", "vertical"] * 4
    for q in panel:
        assert q["positive"] == sorted(q["positive"]) and set(q["positive"]) == {1, 2}
        assert set(q["foil"]) == {3, 4}
        assert len(q["other"]) == 4 and min(q["other"]) >= 5 and 15 not in q["other"]
    p = dense.panel_metrics(panel, lambda q, ids: np.zeros(len(ids)))
    assert p["macro"]["foil_auc"] == 0.5
    assert p["queries"][0]["top"][:2] == [1, 2]
    assert p["queries"][0]["ndcg@5"] == 1
    assert p["queries"][0]["scores"] and p["candidate_pairs"] == 64
    assert p["queries"][0]["scores"][0]["image_id"] == 1


def test_gallery_fingerprint_and_numeric_order(tmp_path):
    for i in [12, 1, 7]:
        (tmp_path / f"{i:06}.jpg").touch()
    p = {
        "gallery_ids": [1, 12],
        "validation_images": 2,
        "validation_id_sha256": dense.id_digest([1, 12]),
    }
    assert [x.stem for x in dense.gallery_paths(tmp_path, p)] == ["000001", "000012"]
    with pytest.raises(ValueError):
        dense.gallery_paths(tmp_path, {**p, "validation_id_sha256": "bad"})
    with pytest.raises(ValueError):
        dense.gallery_paths(tmp_path, {**p, "gallery_ids": [1, 18]})


def test_full_gallery_scores_keep_protocol_id_and_query_alignment(
    tmp_path, monkeypatch
):
    from cir import relation_external as ext

    paths = [tmp_path / f"{i:06}.jpg" for i in range(1, 6)]
    for p in paths:
        p.touch()
    protocol = {
        "gallery_ids": [1, 2, 3, 4, 5],
        "validation_images": 5,
        "validation_id_sha256": dense.id_digest(range(1, 6)),
        "queries": [query("car", "horizontal")],
    }
    protocol_path = tmp_path / "p.json"
    protocol_path.write_text(json.dumps(protocol))
    matrix_path = tmp_path / "scores.npz"
    monkeypatch.setattr(ext, "load_checkpoint", lambda *args: tmp_path)

    def fake_encoder(input_paths, captions, *args):
        assert input_paths == paths and captions == [
            dense.caption(protocol["queries"][0]["key"])
        ]
        return np.array([[-1.0, -0.5, -2.0, -1.5, -0.7]])

    monkeypatch.setattr(ext, "encode_siglip", fake_encoder)
    result = dense.evaluate_dense(
        protocol_path, tmp_path, tmp_path, "cpu", 2, matrix_path
    )
    assert result["macro"]["foil_auc"] == 1
    assert result["queries"][0]["top"][0] == 2
    with np.load(matrix_path) as f:
        assert f["image_ids"].tolist() == protocol["gallery_ids"]
        assert f["keys"].tolist() == [protocol["queries"][0]["key"]]
    with pytest.raises(FileExistsError):
        dense.evaluate_dense(protocol_path, tmp_path, tmp_path, "cpu", 2, matrix_path)


def test_candidate_cli_freeze_and_score_same_ids_for_sparse_subset(
    tmp_path, monkeypatch
):
    from cir import voc_transfer

    files = [tmp_path / f"{i:06d}.jpg" for i in range(1, 7)]
    for photo in files:
        photo.touch()
    monkeypatch.setattr(
        voc_transfer,
        "read_photo",
        lambda p: (None, [("cat", 0, 0), ("person", 0, 0), ("cat", 0, 0)]),
    )
    p = tmp_path / "protocol.json"
    p.write_text(
        json.dumps(
            {
                "gallery_ids": list(range(1, 7)),
                "validation_images": 6,
                "validation_id_sha256": dense.id_digest(range(1, 7)),
                "queries": [query("cat", "vertical")],
            }
        )
    )
    candidate_file = tmp_path / "candidates.json"
    dense.main(
        [
            "freeze",
            "--protocol",
            str(p),
            "--images",
            str(tmp_path),
            "--annotations",
            str(tmp_path),
            "--policy",
            str(p),
            "--output",
            str(candidate_file),
        ]
    )
    manifest = json.loads(candidate_file.read_text())
    assert manifest["candidate_pairs"] == 6
    q = manifest["queries"][0]
    assert q["other"] == [5, 6]
    matrix = tmp_path / "m.npz"
    np.savez(
        matrix,
        keys=np.array([q["key"]]),
        image_ids=np.arange(1, 7),
        scores=np.array([[3, 2, 1, 0, 1, 0]]),
    )
    out = tmp_path / "r.json"
    args = [
        "panel",
        "--candidates",
        str(candidate_file),
        "--matrix",
        str(matrix),
        "--output",
        str(out),
    ]
    dense.main(args)
    result = json.loads(out.read_text())
    assert result["macro"]["foil_auc"] == 1
    with pytest.raises(SystemExit):
        dense.main(args)


def test_matched_detector_matches_expected_label_order_and_scores(
    tmp_path, monkeypatch
):
    from cir.scene_index import SceneIndex

    candidate_rows = [{**query("cat", "vertical"), "other": [5]}]
    path = tmp_path / "index.npz"
    path.write_bytes(b"index")

    class MockIndex:
        image_ids = [
            "000005.jpg",
            "000004.jpg",
            "000003.jpg",
            "000002.jpg",
            "000001.jpg",
        ]

        def scores(self, query, method):
            return np.array([0, 0, 0, 2, 1]) if method == "bound" else np.zeros(5)

    monkeypatch.setattr(SceneIndex, "load", lambda p: MockIndex())
    result = dense.detector_panel(path, candidate_rows)
    assert result["bound"]["macro"]["foil_auc"] == 1
    assert result["independent"]["macro"]["foil_auc"] == 0.5
    assert result["bound"]["queries"][0]["top"][:2] == [2, 1]


def test_transport_rows_skip_undefined_auc_and_share_pixels(tmp_path, monkeypatch):
    from cir import relation_external as ext

    ids = list(range(1, 6))
    for i in ids:
        (tmp_path / f"{i:06d}.jpg").touch()
    p = {
        "gallery_ids": ids,
        "validation_images": 5,
        "validation_id_sha256": dense.id_digest(ids),
        "queries": [query("cat", "vertical")],
    }
    primary = tmp_path / "primary.json"
    primary.write_text(json.dumps(p))
    tr = tmp_path / "source.json"
    tr.write_text(
        json.dumps(
            {
                **p,
                "queries": [
                    p["queries"][0],
                    {**query("bus", "horizontal"), "foil": []},
                ],
            }
        )
    )
    calls = []

    def encode(paths, captions, *args):
        calls.append(len(captions))
        return np.array([[5.0, 3.0, 2.0, 1.0, 0.0] for _ in captions])

    monkeypatch.setattr(ext, "load_checkpoint", lambda *args: tmp_path)
    monkeypatch.setattr(ext, "encode_siglip", encode)
    transport_npz = tmp_path / "source.npz"
    transport_json = tmp_path / "source-scores.json"
    dense.evaluate_dense(
        primary,
        tmp_path,
        tmp_path,
        "cpu",
        1,
        tmp_path / "target.npz",
        transport=(tr, transport_npz, transport_json),
    )
    assert calls == [2]
    result = json.loads(transport_json.read_text())
    assert result["estimable_queries"] == 1 and result["queries"][1]["foil_auc"] is None
    assert result["macro"]["foil_auc"] == 1
    with np.load(transport_npz) as matrix:
        assert matrix["scores"].shape == (2, 5)


def test_matched_comparison_refuses_misaligned_candidate_lists():
    qs = [query("cat", "horizontal"), query("cat", "vertical")]
    qs = [{**q, "other": [5]} for q in qs]
    index = dense.panel_metrics(qs, lambda q, ids: -ids)
    other = dense.panel_metrics(qs, lambda q, ids: ids)
    out = dense.paired_panel_comparison(index, other)
    assert out["families"] == 1 and out["queries"] == 2
    assert out["auc_difference"] == 1 and out["two_sided_signflip"] == 1
    changed = dense.panel_metrics([{**q, "other": [6]} for q in qs], lambda q, ids: ids)
    with pytest.raises(ValueError, match="candidates"):
        dense.paired_panel_comparison(index, changed)


def test_vlm_scores_require_candidate_set_and_compare_all_rows(tmp_path):
    qs = [{**query("cat", "vertical"), "caption": "cat query", "other": [5]}]
    fp = tmp_path / "candidate.json"
    fp.write_text(json.dumps({"queries": qs}))
    mat = dense.panel_metrics(qs, lambda q, ids: -ids)
    det = tmp_path / "det.json"
    det.write_text(
        json.dumps(
            {"candidates_sha256": dense.file_hash(fp), "bound": mat, "independent": mat}
        )
    )
    enc = tmp_path / "enc.json"
    enc.write_text(json.dumps({**mat, "candidates_sha256": dense.file_hash(fp)}))
    j = tmp_path / "scores.jsonl"

    def write(ids):
        j.write_text(
            "".join(
                json.dumps(
                    {"caption": "cat query", "image": f"{i:06d}.jpg", "margin": i}
                )
                + "\n"
                for i in ids
            )
        )

    write(range(1, 6))
    rep = dense.combine_panel(fp, det, enc, j)
    assert rep["primary"]["auc_difference"] == 1
    assert rep["macro"]["qwen"]["ndcg@5"] < rep["macro"]["bound"]["ndcg@5"]
    write([1, 2, 3, 4, 5, 6])
    with pytest.raises(ValueError, match="candidate"):
        dense.combine_panel(fp, det, enc, j)
