import numpy as np
import pytest

from cir.scene_backoff import lex_scores, pair_report, gallery_report


def test_lexicographic_scores_respect_ties_and_geometry_priority():
    ranks = lex_scores([0, 0.1, 0, 0.1, 0], [100, -3, -4, -3, 100])
    assert ranks[1] == ranks[3] > ranks[0] == ranks[4] > ranks[2]
    for a, b in [([0], []), ([float("nan")], [2]), ([[1]], [[2]])]:
        with pytest.raises(ValueError):
            lex_scores(a, b)


def test_pair_report_cascades_only_on_ties_and_keeps_twin_groups():
    rows = [
        dict(
            pair_id=str(i),
            source_block=i // 2,
            twin_id=i // 2,
            family="between",
            detector_bound=a,
            detector_independent=b,
            siglip2=c,
        )
        for i, (a, b, c) in enumerate(
            [
                ([1, 0], [1, 1], [0.2, 0.8]),
                ([0, 0], [1, 1], [0.8, 0.2]),
                ([0, 1], [0, 1], [0.9, 0.2]),
                ([0, 0], [0, 0], [0.2, 0.2]),
            ]
        )
    ]
    s = pair_report(rows)
    v = s["methods"]["shared_then_dense"]
    assert (v["wins"], v["ties"], v["losses"], v["twins_both_correct"]) == (2, 1, 1, 1)
    assert v["secondary_pairs"] == 2
    assert s["shared_then_dense_minus_dense"]["difference"] == 0
    with pytest.raises(ValueError):
        pair_report([*rows, rows[0]])


def test_gallery_checks_caption_alignment_and_tie_credit(tmp_path):
    from cir.scene_eval import caption, id_digest
    from cir.scene_index import SceneIndex

    ds = [{"image_id": f"{i:06d}.jpg", "detections": []} for i in (1, 2, 3)]
    idx = SceneIndex.build(ds)
    q = ["cat", "dog", "cat", "horizontal"]
    protocol = {
        "validation_images": 3,
        "validation_id_sha256": id_digest([1, 2, 3]),
        "queries": [{"key": q, "positive": [1], "foil": [2]}],
    }
    mat = tmp_path / "m.npz"

    def write(text):
        np.savez(
            mat, image_ids=np.array([2, 1, 3]), captions=[text], scores=[[2, 2, 0]]
        )

    write(caption(q))
    r = gallery_report(idx, protocol, mat)
    assert r["macro"]["shared_then_dense"]["foil_auc"] == 0.5
    assert r["macro"]["shared_then_dense"]["ndcg@10"] == 1
    write("wrong")
    with pytest.raises(ValueError):
        gallery_report(idx, protocol, mat)


def test_cli_refuses_misaligned_or_reversed_reranker_pairs(tmp_path, monkeypatch):
    import json
    import sys
    from cir.scene_backoff import main

    src, aux, out = [
        tmp_path / n for n in ("geometry.jsonl", "reranker.jsonl", "result.json")
    ]
    rows = [
        dict(
            pair_id=str(i),
            twin_id="t",
            source_block=1,
            positive=f"image{i}a",
            negative=f"image{i}b",
            detector_bound=[0, 0],
            detector_independent=[0, 1],
            siglip2=[0, 1],
        )
        for i in range(2)
    ]

    def save(path, records):
        path.write_text("".join(json.dumps(r) + "\n" for r in records))

    save(src, rows)
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval", "pairs", "--rows", str(src), "--qwen", str(aux), "--output", str(out)],
    )
    save(aux, [])
    with pytest.raises(ValueError, match="pair IDs"):
        main()
    save(aux, [{**r, "positive": r["negative"]} for r in rows])
    with pytest.raises(ValueError, match="image IDs"):
        main()
    save(aux, [{**r, "qwen_margin": [2, 1]} for r in reversed(rows)])
    main()
    result = json.loads(out.read_text())
    assert result["methods"]["shared_then_dense"]["wins"] == 2
    assert set(result["inputs"]) == {src.name, aux.name}
    with pytest.raises(FileExistsError):
        main()


def test_predeclared_gallery_subset_and_undefined_queries(tmp_path):
    from cir.scene_eval import caption, id_digest
    from cir.scene_index import SceneIndex

    idx = SceneIndex.build([{"image_id": str(i), "detections": []} for i in (1, 2, 3)])
    q = ["cat", "dog", "cat", "horizontal"]
    absent = ["bird", "dog", "bird", "horizontal"]
    proto = {
        "gallery_ids": [1, 2],
        "validation_images": 2,
        "validation_id_sha256": id_digest([1, 2]),
        "queries": [
            {"key": q, "positive": [1], "foil": [2]},
            {"key": absent, "positive": [1], "foil": []},
        ],
    }
    m = tmp_path / "scores.npz"
    np.savez(
        m,
        image_ids=[1, 2],
        captions=[caption(q), caption(absent)],
        scores=[[1, 0], [1, 0]],
    )
    out = gallery_report(idx, proto, m)
    assert out["photos"] == 2 and len(out["queries"]) == 1
    assert out["auc_inestimable"] == [absent]
