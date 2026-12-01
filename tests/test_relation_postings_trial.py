import json

from cir.relation_index import RelationIndex
from cir.relation_postings_trial import main


def test_cli_compares_same_topk_and_reports_total_storage(tmp_path):
    idx = RelationIndex.build(
        [
            dict(
                image_id="a",
                detections=[
                    dict(label="cat", score=0.8, box=[0, 0, 0.4, 0.6]),
                    dict(label="dog", score=0.7, box=[0.6, 0.1, 0.9, 0.9]),
                ],
            )
        ]
    )
    source = tmp_path / "data.npz"
    idx.save(source)
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        json.dumps(dict(subject="cat", relation="left", object="dog")) + "\n"
    )
    output = tmp_path / "result.json"
    main(
        [
            "--index",
            str(source),
            "--queries",
            str(cases),
            "--output",
            str(output),
            "--repeats",
            "2",
        ]
    )
    result = json.loads(output.read_text())
    assert result["queries"] == 1
    assert result["methods"]["regions"]["category"]["rank_only_bytes"] > idx.nbytes(
        "regions"
    )
    assert result["methods"]["pairs"]["spatial"]["with_boxes_bytes"] > idx.nbytes(
        "pairs"
    )
