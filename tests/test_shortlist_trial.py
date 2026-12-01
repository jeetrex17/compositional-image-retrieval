import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from cir import shortlist_trial as trial
from cir.search import SearchIndex


def test_metrics_include_shortlist_misses_and_paired_gains():
    rows = [
        {"baseline_rank": 2, "reranked_rank": 1},
        {"baseline_rank": 1, "reranked_rank": 3},
        {"baseline_rank": 6, "reranked_rank": 1},
        {"baseline_rank": None, "reranked_rank": None},
    ]
    report = trial.metrics(rows, 2, 2000)
    assert report["recall@1"]["gained"] == 2
    assert report["recall@1"]["lost"] == 1
    assert report["recall@1"]["delta"] == 0.25
    assert report["recall@5"]["baseline"] == 0.5
    assert report["recall@10"]["reranked"] == 0.75
    assert report["recall@10"]["delta_ci95"] == [0.0, 0.0]


def test_cli_reranks_only_the_retrieved_images(tmp_path, monkeypatch):
    data = tmp_path / "coco"
    (data / "val2017").mkdir(parents=True)
    (data / "annotations").mkdir()
    images = [{"id": i, "file_name": f"{i}.jpg"} for i in range(1, 12)]
    captions = [
        {"image_id": im["id"], "caption": f"caption {im['id']}"} for im in images
    ]
    for image in images:
        Image.new("RGB", (2, 2), color=(image["id"] * 10,) * 3).save(
            data / "val2017" / image["file_name"]
        )
    (data / "annotations/captions_val2017.json").write_text(
        json.dumps({"images": images, "annotations": captions})
    )
    model = tmp_path / "model"
    reranker = tmp_path / "reranker"
    for path in (model, reranker):
        path.mkdir()
        (path / "config.json").write_text("{}")
    index = tmp_path / "index"
    SearchIndex.build(
        range(1, 12), [[1, i / 10] for i in range(1, 12)], model_id=str(model)
    ).save(index)
    monkeypatch.setattr(
        trial,
        "CLIPEncoder",
        lambda *args: SimpleNamespace(
            device="cpu", encode_texts=lambda texts: np.tile([1, 0], (len(texts), 1))
        ),
    )
    monkeypatch.setattr(
        trial,
        "BLIPReranker",
        lambda *args: SimpleNamespace(
            device="cpu",
            score_pairs=lambda imgs, texts: np.array(
                [im.getpixel((0, 0))[0] for im in imgs]
            ),
        ),
    )
    out = tmp_path / "trial"
    args = [
        "--data-dir",
        str(data),
        "--index-dir",
        str(index),
        "--model",
        str(model),
        "--reranker",
        str(reranker),
        "--queries",
        "11",
        "--output",
        str(out),
    ]
    trial.main(args)
    rows = [
        json.loads(line) for line in (out / "queries.jsonl").read_text().splitlines()
    ]
    assert len(rows) == len({r["image_id"] for r in rows}) == 11
    assert all(r["candidate_ids"] == list(range(1, 11)) for r in rows)
    assert all(r["reranked_ids"] == list(range(10, 0, -1)) for r in rows)
    assert next(r["reranked_rank"] for r in rows if r["image_id"] == 11) is None
    with pytest.raises(SystemExit):
        trial.main(args)
