import json

import numpy as np
import pytest
from PIL import Image

from cir import relation_siglip as study
from cir.relation_eval import Query


def test_dense_benchmark_preserves_frozen_ids_and_scores(tmp_path, monkeypatch):
    queries = (
        Query("cat", "left", "dog", (1,), (2,)),
        Query("cat", "right", "dog", (2,), (1,)),
    )
    monkeypatch.setattr(study, "judgments", lambda metadata: ((1, 2), queries))
    annotation = tmp_path / "ann.json"
    annotation.write_text("{}")
    images = tmp_path / "images"
    images.mkdir()
    for i in [1, 2]:
        Image.new("RGB", (2, 2)).save(images / f"{i:012d}.jpg")
    ref = tmp_path / "core.jsonl"
    ref.write_text(
        "".join(
            json.dumps(
                {
                    **q.__dict__,
                    "methods": {
                        "regions": {"ndcg@10": 0.5, "recall@10": 1, "reversal_auc": 0.5}
                    },
                }
            )
            + "\n"
            for q in queries
        )
    )
    called = []
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    monkeypatch.setattr(study, "load_checkpoint", lambda *a: weights)

    def scorer(paths, captions, checkpoint, device, batch_size):
        called.append(([p.name for p in paths], captions))
        return np.eye(2)

    monkeypatch.setattr(study, "encode_siglip", scorer)
    output = tmp_path / "run"
    args = [
        "--images",
        str(images),
        "--annotations",
        str(annotation),
        "--core-queries",
        str(ref),
        "--output",
        str(output),
    ]
    assert study.main(args) == 0
    assert called == [
        (["000000000001.jpg", "000000000002.jpg"], [q.prompt() for q in queries])
    ]
    report = json.loads((output / "summary.json").read_text())
    assert report["macro"]["ndcg@10"] == 1
    assert report["siglip_minus_regions"]["ndcg@10"]["delta"] == 0.5
    assert report["gallery_images"] == 2
    assert np.load(output / "scores.npz")["scores"].shape == (2, 2)
    with pytest.raises(SystemExit):
        study.main(args)
    ref.write_text(ref.read_text().replace("cat", "other"))
    with pytest.raises(ValueError, match="judgments"):
        study.main([*args, "--output", str(tmp_path / "bad")])


def test_rejects_nonpositive_batch_size(tmp_path):
    with pytest.raises(SystemExit):
        study.main(
            [
                "--batch-size",
                "0",
                "--core-queries",
                "missing",
                "--output",
                str(tmp_path / "out"),
            ]
        )
