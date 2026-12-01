import json

import numpy as np
import pytest

from cir import scene_composite_eval as trial


def item(i, label, pos, neg):
    return {"instance": i, "label": label, "positive_box": pos, "negative_box": neg}


def example():
    boxes = [
        item("a", "dog", [0.35, 0.5, 0.45, 0.6], [0.35, 0.5, 0.45, 0.6]),
        item("p", "person", [0.6, 0.15, 0.7, 0.25], [0.1, 0.15, 0.2, 0.25]),
        item("other", "person", [0.7, 0.7, 0.8, 0.8], [0.7, 0.7, 0.8, 0.8]),
        item("c", "cup", [0.1, 0.4, 0.2, 0.5], [0.1, 0.4, 0.2, 0.5]),
    ]
    return {
        "pair_id": "a",
        "split": "test",
        "source_block": "10",
        "family": "same_witness",
        "moved": "p",
        "caption": "a dog left of a person above a cup",
        "positive": "images/imgx.png",
        "negative": "images/imgy.png",
        "objects": boxes,
        "query": {
            "objects": {"d": "dog", "p": "person", "c": "cup"},
            "relations": [["d", "left", "p"], ["p", "above", "c"]],
        },
    }


def test_inference_with_same_witness_and_retained_misses(tmp_path):
    row = example()
    rows = trial.oracle_rows([row])
    assert set(rows) == {row["positive"], row["negative"]}
    predictions = dict(rows)
    predictions[row["negative"]] = []
    first = trial.score_pairs([row], rows, "oracle")[0]
    assert first["oracle_bound"][0] > first["oracle_bound"][1] == 0
    assert first["oracle_independent"][0] == first["oracle_independent"][1] > 0
    pred = trial.score_pairs([row], predictions, "detector")[0]
    assert pred["coverage"] == [True, False]
    assert set(pred["detector_witnesses"][0]) == {"d", "p", "c"}
    assert pred["detector_witnesses"][1] == {}
    outputs = [
        dict(pair_id="a", family="same_witness", source_block="10", **pred, **first)
    ]
    summary = trial.summarize(outputs, draws=10)
    assert "10 paired bootstrap draws" in summary["protocol"]
    assert summary["overall"]["scores"]["oracle_independent"]["ties"] == 1
    assert summary["overall"]["scores"]["oracle_bound"]["accuracy"] == 1
    assert summary["overall"]["both_images_have_all_query_classes"] == 0
    assert summary["overall"]["paired_bound_minus_independent"]["ci95"] is None


def test_detector_path_alignment_rejects_missing_and_duplicates(tmp_path):
    root = tmp_path / "r.jsonl"
    row = example()
    root.write_text(json.dumps({"image_id": "imgx.png", "detections": []}) + "\n")
    with pytest.raises(ValueError, match="issing"):
        trial.read_detections(root, [row])
    with root.open("a") as f:
        f.write(json.dumps({"image_id": "imgy.png", "detections": []}) + "\n")
    assert trial.read_detections(root, [row]) == {
        row["positive"]: [],
        row["negative"]: [],
    }
    with root.open("a") as f:
        f.write(json.dumps({"image_id": "imgx.png", "detections": []}) + "\n")
    with pytest.raises(ValueError, match="uplicate"):
        trial.read_detections(root, [row])


def test_block_resampling_keeps_all_trials_in_each_block():
    values = np.array([1.0, 1.0, -1.0, -1.0])
    ci = trial.block_interval(values, ["a", "a", "b", "b"], 2026, 200)
    assert ci == [-1.0, 1.0]


def test_siglip_archive_integrity_and_split_isolation(tmp_path):
    row = example()
    dev = {
        **row,
        "pair_id": "dev",
        "split": "dev",
        "source_block": "1",
        "positive": "images/d1.png",
        "negative": "images/d2.png",
    }
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(x) for x in [dev, row]) + "\n")
    selection = trial.read_test(manifest)
    assert selection == [row]
    archive = tmp_path / "dense.npz"
    np.savez(
        archive,
        pair_ids=["a"],
        scores=[[0.5, 0.75]],
        manifest_sha256=trial.sha(manifest),
        model="google/siglip2-base-patch16-224",
    )
    assert trial.read_dense(archive, selection, manifest) == [[0.5, 0.75]]
    np.savez(
        archive,
        pair_ids=["a"],
        scores=[[0.5, 0.75]],
        manifest_sha256=trial.sha(manifest),
        model="other",
    )
    with pytest.raises(ValueError, match="model"):
        trial.read_dense(archive, selection, manifest)
    np.savez(archive, pair_ids=["a"], scores=[[0.5, 0.75]], manifest_sha256="changed")
    with pytest.raises(ValueError, match="manifest"):
        trial.read_dense(archive, selection, manifest)
    manifest.write_text(
        "\n".join(json.dumps(x) for x in [dict(dev, source_block="10"), row])
    )
    with pytest.raises(ValueError, match="block"):
        trial.read_test(manifest)


def test_cli_score_and_global_baseline(tmp_path, monkeypatch):
    from cir import relation_external

    row = example()
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    model_calls = []
    monkeypatch.setattr(
        relation_external, "load_checkpoint", lambda name, path: tmp_path
    )

    def fake_global(paths, captions, model, device, batch_size):
        model_calls.append((paths, captions))
        return np.array([[0.8, 0.4]])

    monkeypatch.setattr(relation_external, "encode_siglip", fake_global)
    archive = tmp_path / "dense.npz"
    assert (
        trial.main(["siglip", "--manifest", str(manifest), "--output", str(archive)])
        == 0
    )
    assert model_calls == [
        ([tmp_path / row["positive"], tmp_path / row["negative"]], [row["caption"]])
    ]
    preds = tmp_path / "d.jsonl"
    preds.write_text(
        "".join(
            json.dumps({"image_id": k, "detections": v}) + "\n"
            for k, v in trial.oracle_rows([row]).items()
        )
    )
    output = tmp_path / "report"
    args = [
        "score",
        "--manifest",
        str(manifest),
        "--output",
        str(output),
        "--dense",
        str(archive),
        "--detections",
        str(preds),
    ]
    assert trial.main(args) == 0
    saved = json.loads((output / "summary.json").read_text())
    assert saved["overall"]["scores"]["siglip2"]["wins"] == 1
    assert json.loads((output / "pairs.jsonl").read_text())["pair_id"] == "a"
    with pytest.raises(SystemExit):
        trial.main(args)


@pytest.mark.parametrize(
    "patch,error",
    [
        ({"positive": "../outside.png"}, "path"),
        ({"split": "dev"}, "No held-out"),
        ({"positive": "images/imgy.png"}, "unique"),
    ],
)
def test_invalid_manifests(tmp_path, patch, error):
    file = tmp_path / "m"
    file.write_text(json.dumps({**example(), **patch}))
    with pytest.raises(ValueError, match=error):
        trial.read_test(file)


def test_owl_nonmax_keeps_distinct_same_class_and_converts_padding():
    # Positions in square padded input; actual photo is 200 wide, 100 tall.
    labels = ["cat", "cup"]
    boxes = np.array(
        [
            [0.25, 0.2, 0.2, 0.2],
            [0.25, 0.21, 0.21, 0.2],
            [0.7, 0.2, 0.2, 0.2],
            [0.25, 0.2, 0.2, 0.2],
            [0.2, 0.8, 0.1, 0.1],
        ]
    )
    score = np.array([[0.8, 0.1], [0.7, 0.2], [0.6, 0.01], [0.01, 0.85], [0.9, 0.02]])
    dets = trial.owl_detections(boxes, score, labels, (200, 100))
    assert [d["label"] for d in dets] == ["cup", "cat", "cat"]
    np.testing.assert_allclose(dets[0]["box"], [0.15, 0.2, 0.35, 0.6])
    np.testing.assert_allclose(dets[2]["box"], [0.6, 0.2, 0.8, 0.6])


def test_owl_writes_all_held_out_photos_atomically(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import torch
    from PIL import Image
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    from cir import relation_eval, relation_external

    row = example()
    manuscript = tmp_path / "manifest.jsonl"
    manuscript.write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(
        relation_eval,
        "load_instances",
        lambda _: {"categories": [{"name": f"obj{i:02}"} for i in range(80)]},
    )
    monkeypatch.setattr(
        relation_external, "load_checkpoint", lambda name, path: tmp_path
    )
    monkeypatch.setattr(
        relation_external,
        "read_rgb",
        lambda paths: [Image.new("RGB", (200, 100)) for p in paths],
    )

    class Model:
        def eval(self):
            return self

        def to(self, device):
            return self

        def __call__(self, **kwargs):
            return SimpleNamespace(
                pred_boxes=torch.tensor([[[0.5, 0.25, 0.4, 0.4]]] * 2),
                logits=torch.tensor([[[1.0] + [-9.0] * 79]] * 2),
            )

    class Batch(dict):
        def to(self, **kwargs):
            return self

    def processor(*, text, images, return_tensors):
        assert set(text[0]) == {f"a photo of a obj{i:02}" for i in range(80)}
        assert len(images) == len(text) == 2
        return Batch()

    monkeypatch.setattr(
        Owlv2ForObjectDetection, "from_pretrained", lambda *a, **k: Model()
    )
    monkeypatch.setattr(Owlv2Processor, "from_pretrained", lambda *a, **k: processor)
    dest = tmp_path / "dets.jsonl"
    assert (
        trial.main(
            [
                "owl",
                "--manifest",
                str(manuscript),
                "--batch-size",
                "2",
                "--output",
                str(dest),
            ]
        )
        == 0
    )
    results = [json.loads(line) for line in dest.read_text().splitlines()]
    assert [r["image_id"] for r in results] == sorted(
        [row["positive"], row["negative"]]
    )
    assert all(r["detections"][0]["label"] == "obj00" for r in results)


def test_iou_coverage_requires_distinct_boxes_for_each_pasted_instance():
    refs = [
        {"label": "cat", "box": [0, 0, 0.5, 0.5]},
        {"label": "cat", "box": [0.02, 0.02, 0.52, 0.52]},
    ]
    assert not trial.objects_localized(refs, refs[:1])
    assert trial.objects_localized(refs, refs)
    assert not trial.objects_localized(
        refs, [{"label": "cat", "box": [0.8, 0.8, 0.9, 0.9]}, refs[0]]
    )


def test_twin_agreement_requires_both_queries_correct_in_their_source_block():
    base = {
        "oracle_bound": [1, 0],
        "oracle_independent": [1, 0],
        "detector_bound": [1, 0],
        "detector_independent": [1, 0],
        "coverage": [True, True],
        "all_pasted_objects_localized": [True, True],
    }
    rows = [
        dict(base, source_block="b", family="same_witness", pair_id="0", twin_id="one"),
        dict(
            base,
            source_block="b",
            family="same_witness",
            pair_id="1",
            twin_id="one",
            detector_independent=[0, 1],
        ),
    ]
    s = trial.summarize(rows)["overall"]["twins"]
    assert s["count"] == 1
    assert s["both_correct"]["detector_bound"]["wins"] == 1
    assert s["both_correct"]["detector_independent"]["wins"] == 0
    with pytest.raises(ValueError, match="twins"):
        trial.summarize(rows[:1])


def test_coverage_strata_include_empty_predictions_and_distinct_instance_diagnostics():
    a = {
        "source_block": 0,
        "family": "between",
        "oracle_bound": [1, 0],
        "oracle_independent": [1, 0],
        "detector_bound": [1, 0],
        "detector_independent": [1, 0],
        "coverage": [True, True],
        "all_pasted_objects_localized": [True, False],
    }
    b = {**a, "source_block": 1, "detector_bound": [0, 0], "coverage": [False, False]}
    result = trial.summarize([a, b])["overall"]["by_detector_coverage"]
    assert result["all_query_classes_in_both"]["covered"] == {
        "pairs": 1,
        "detector_bound_wins": 1,
        "detector_independent_wins": 1,
    }
    assert result["all_query_classes_in_both"]["uncovered"]["detector_bound_wins"] == 0
    assert result["all_pasted_instances_localized_in_both"]["covered"]["pairs"] == 0
    assert result["all_pasted_instances_localized_in_both"]["uncovered"]["pairs"] == 2
