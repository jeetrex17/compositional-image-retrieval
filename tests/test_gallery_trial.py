import csv
import json

import numpy as np
import pytest

from cir import gallery_trial
from cir.coco import Caption
from cir.search import SearchIndex


class ToyEncoder:
    def encode_texts(self, texts):
        return np.array([[0, 1] if text == "green" else [1, 0] for text in texts])


def test_extra_candidate_only_changes_the_two_red_queries():
    index = SearchIndex.build([10, 20, 30], [[0.99, 0.1], [1, 0], [0, 1]])
    captions = [
        Caption(10, "red"),
        Caption(20, "excluded"),
        Caption(30, "green"),
        Caption(10, "red again"),
    ]

    rows = gallery_trial.rank_queries(index, ToyEncoder(), captions, [10, 30], 2)

    assert [(r.caption_row, r.image_id, r.subset_rank, r.full_rank) for r in rows] == [
        (0, 10, 1, 2),
        (2, 30, 1, 1),
        (3, 10, 1, 2),
    ]
    report = gallery_trial.summarize(rows, seed=7, replicates=2000)
    assert report["recall@1"]["full"] == pytest.approx(1 / 3)
    assert report["recall@1"]["delta_full_minus_subset"] == pytest.approx(-2 / 3)
    assert report["recall@1"]["delta_ci95"] == [-1.0, 0.0]
    assert report["recall@5"]["delta_ci95"] == [0.0, 0.0]


def test_cli_writes_auditable_run_and_refuses_existing_output(tmp_path, monkeypatch):
    from PIL import Image

    data = tmp_path / "coco"
    (data / "val2017").mkdir(parents=True)
    (data / "annotations").mkdir()
    images = [{"id": i, "file_name": f"{i}.jpg"} for i in (10, 20, 30)]
    for record in images:
        Image.new("RGB", (2, 2)).save(data / "val2017" / record["file_name"])
    annotations = [
        {"image_id": i, "caption": "green" if i == 30 else "red"} for i in (10, 20, 30)
    ]
    (data / "annotations/captions_val2017.json").write_text(
        json.dumps({"images": images, "annotations": annotations})
    )
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"fixture")
    index_dir = tmp_path / "index"
    SearchIndex.build(
        [10, 20, 30], [[0.99, 0.1], [1, 0], [0, 1]], model_id=str(model)
    ).save(index_dir)
    monkeypatch.setattr(gallery_trial, "CLIPEncoder", lambda *args: ToyEncoder())
    output = tmp_path / "first run"
    arguments = [
        "--data-dir",
        str(data),
        "--index-dir",
        str(index_dir),
        "--model",
        str(model),
        "--output",
        str(output),
        "--subset-size",
        "2",
        "--seed",
        "42",
        "--bootstrap",
        "100",
    ]
    gallery_trial.main(arguments)
    report = json.loads((output / "summary.json").read_text())
    galleries = json.loads((output / "gallery_ids.json").read_text())
    assert galleries == {"full": [10, 20, 30], "subset": [10, 30]}
    assert report["queries"] == 2
    assert report["full_images"] == 3
    assert len(report["subset_ids_sha256"]) == 64
    with (output / "queries.csv").open() as source:
        assert [int(r["image_id"]) for r in csv.DictReader(source)] == [10, 30]
    with pytest.raises(SystemExit):
        gallery_trial.main(arguments)


def test_confidence_interval_keeps_many_captions_from_one_photo_together():
    rows = [gallery_trial.QueryRank(i, 10, 1, 2) for i in range(30)]
    rows.append(gallery_trial.QueryRank(30, 20, 1, 1))

    recall = gallery_trial.summarize(rows, seed=17, replicates=1000)["recall@1"]

    # Sampling the green photo twice yields a zero loss, despite its single caption.
    assert recall["delta_ci95"] == [-1.0, 0.0]
    assert recall["delta_full_minus_subset"] == pytest.approx(-30 / 31)
