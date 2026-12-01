import numpy as np
import pytest

from cir import relation_external as study


def record(group, side):
    return dict(
        group=group,
        image_id=group + side,
        path="images/" + group + side + ".jpg",
        subset="A",
        subject=group,
        object="chair",
        relation=side,
    )


def test_protocol_freezes_both_directions_and_inventory():
    rows = [
        record("cup", "right"),
        record("bottle", "left"),
        record("cup", "left"),
        record("bottle", "right"),
        record("cup", "on"),
    ]
    pairs, vocabulary = study.design(rows)
    assert [(a["image_id"], b["image_id"]) for a, b in pairs] == [
        ("bottleleft", "bottleright"),
        ("cupleft", "cupright"),
    ]
    assert vocabulary == ["bottle", "chair", "cup"]
    with pytest.raises(ValueError):
        study.design(rows[:-2])
    with pytest.raises(ValueError):
        study.design(rows + [record("cup", "left")])
    with pytest.raises(ValueError):
        study.design([dict(rows[0], path="../leak.jpg"), rows[2]])


def test_geometry_negative_direction_and_missing_evidence():
    boxes = np.array(
        [[[0.2, 0.9], [0.8, 0.4]], [[0.85, 0.9], [0.1, 0.9]], [[0.8, 0.01], [0.1, 0.9]]]
    )
    scores, valid = study.geometry(boxes, 0, 1)
    assert scores[0, 0] > 0 and scores[0, 1] == 0
    assert scores[1, 1] > 0 and scores[1, 0] == 0
    assert not valid[2] and list(scores[2]) == [0, 0]


def test_strict_outcomes_and_gallery(tmp_path):
    rows = [record("cup", "left"), record("cup", "right")]
    pairs, nouns = study.design(rows)
    query_by_image = np.array([[0.9, 0.1], [0.2, 0.8]])
    clip = study.evaluate(pairs, query_by_image, np.ones((2, 2), bool))
    assert clip["strict_correct"] == 1 and clip["gallery_recall_at_1"] == 1
    missing = study.evaluate(pairs, query_by_image, np.array([[1, 0], [1, 1]], bool))
    assert missing["strict_correct"] == 0 and missing["complete_pairs"] == 0
    tied = study.evaluate(pairs, np.zeros((2, 2)), np.ones((2, 2), bool))
    assert tied["strict_correct"] == 0
    assert study.paired_interval([0] * 8, [1] * 8) == pytest.approx([1, 1])
    coords = np.array([[[0.75, 0.9], [0.2, 0.8]], [[0.25, 0.7], [0.8, 0.8]]])
    np.savez(
        tmp_path / "vision.npz",
        image_ids=np.array([r["image_id"] for r in rows]),
        vocabulary=nouns,
        boxes=coords,
    )
    np.savez(
        tmp_path / "global.npz",
        image_ids=np.array([r["image_id"] for r in rows]),
        scores=query_by_image,
    )
    report = study.report(
        pairs, nouns, tmp_path / "vision.npz", tmp_path / "global.npz", tmp_path / "out"
    )
    assert (
        report["owlv2"]["strict_correct"] == 1
        and report["siglip2"]["strict_correct"] == 1
    )
    assert report["by_subset"]["A"]["groups"] == 1
    assert report["by_subset"]["A"]["strict_correct"]["owlv2"] == 1
    assert report["owlv2_vs_siglip2"]["both_correct"] == 1
    with np.load(tmp_path / "out" / "grounded-scores.npz") as audit:
        assert (
            list(audit["query_ids"])
            == list(audit["image_ids"])
            == [row["image_id"] for row in rows]
        )
        assert audit["owlv2"].shape == (2, 2)
    assert len((tmp_path / "out" / "pairs.jsonl").read_text().splitlines()) == 1
    with pytest.raises(FileExistsError):
        study.report(
            pairs,
            nouns,
            tmp_path / "vision.npz",
            tmp_path / "global.npz",
            tmp_path / "out",
        )


def test_local_pair_baselines(tmp_path):
    from PIL import Image

    rows = [record("cup", "left"), record("cup", "right")]
    for row in rows:
        row["caption"] = row["relation"]
        path = tmp_path / row["path"]
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (2, 2), (0 if row["relation"] == "left" else 255, 0, 0)).save(
            path
        )
    pairs, _ = study.design(rows)

    class Clip:
        def encode_images(self, images):
            return np.array(
                [[1, 0] if im.getpixel((0, 0))[0] < 100 else [0, 1] for im in images]
            )

        def encode_texts(self, texts):
            return np.array([[1, 0] if t == "left" else [0, 1] for t in texts])

    class Blip:
        def score_pairs(self, images, texts):
            return np.array(
                [
                    float((im.getpixel((0, 0))[0] < 100) == (t == "left"))
                    for im, t in zip(images, texts, strict=True)
                ]
            )

    result = study.local_pair_baselines(
        pairs, tmp_path, Clip(), Blip(), tmp_path / "local", 2
    )
    assert result["tinyclip"]["strict_correct"] == result["blip"]["strict_correct"] == 1
    assert "gallery_recall_at_1" not in result["blip"]
    with pytest.raises(FileExistsError):
        study.local_pair_baselines(
            pairs, tmp_path, Clip(), Blip(), tmp_path / "local", 2
        )


def test_encode_and_cli_with_small_tensors(tmp_path, monkeypatch, capsys):
    import json
    from types import SimpleNamespace
    import torch
    from PIL import Image
    from transformers.feature_extraction_utils import BatchFeature
    import transformers

    class Processor:
        def __call__(self, *, images=None, text=None, **options):
            if images is None:
                assert (
                    options["padding"] == "max_length" and options["max_length"] == 64
                )
                return BatchFeature(
                    {"input_ids": torch.tensor([0 if "left" in t else 1 for t in text])}
                )
            values = torch.tensor(
                [0 if im.getpixel((0, 0))[0] < 100 else 1 for im in images]
            )
            return BatchFeature({"pixel_values": values})

    class FakeModel(torch.nn.Module):
        config = SimpleNamespace(
            text_config=SimpleNamespace(max_position_embeddings=64)
        )

        def forward(self, pixel_values):
            # Batch x two anchor boxes x two dictionary labels.
            return SimpleNamespace(
                logits=torch.tensor([[[2.0, 0.0], [0.0, 2.0]]] * len(pixel_values)),
                pred_boxes=torch.tensor(
                    [
                        [
                            [0.8 if x == 0 else 0.2, 0.5, 0.1, 0.1],
                            [0.2 if x == 0 else 0.8, 0.5, 0.1, 0.1],
                        ]
                        for x in pixel_values
                    ]
                ),
            )

        def get_image_features(self, pixel_values):
            return torch.nn.functional.one_hot(pixel_values, 2).float()

        def get_text_features(self, input_ids):
            return torch.nn.functional.one_hot(input_ids, 2).float()

    for cls, inst in [
        (transformers.Owlv2Processor, Processor()),
        (transformers.Owlv2ForObjectDetection, FakeModel()),
        (transformers.AutoProcessor, Processor()),
        (transformers.AutoModel, FakeModel()),
    ]:
        monkeypatch.setattr(
            cls, "from_pretrained", lambda *args, _inst=inst, **kwargs: _inst
        )
    monkeypatch.setattr(study, "load_checkpoint", lambda *args: tmp_path)
    rows = [record("cup", "left"), record("cup", "right")]
    for r in rows:
        r["caption"] = r["relation"]
        p = tmp_path / r["path"]
        p.parent.mkdir(exist_ok=True)
        Image.new("RGB", (5, 5), "black" if r["relation"] == "left" else "white").save(
            p
        )
    unequal = study.encode_siglip(
        [tmp_path / rows[0]["path"]], ["left", "right", "left"], tmp_path, "cpu", 1
    )
    assert unequal.shape == (3, 1)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    args = [
        "--manifest",
        str(manifest),
        "--work",
        str(tmp_path / "trial"),
        "--batch-size",
        "2",
    ]
    for action in ("owlv2", "siglip2", "evaluate"):
        study.main([action] + args)
    assert (
        json.loads((tmp_path / "trial/results/summary.json").read_text())["owlv2"][
            "strict_accuracy"
        ]
        == 1
    )
    with pytest.raises(SystemExit):
        study.main(["owlv2"] + args)
    with pytest.raises(SystemExit):
        study.main(["siglip2"] + args + ["--batch-size", "0"])
    with pytest.raises(ValueError):
        study.load_paths([dict(rows[0], path="missing.jpg")], tmp_path)


def test_checkpoint_hash_and_invalid_external_arrays(tmp_path, monkeypatch):
    import hashlib

    blob = b"test checkpoint"
    (tmp_path / "model.safetensors").write_bytes(blob)
    monkeypatch.setitem(
        study.CHECKPOINTS, "unit", ("unit", "rev", hashlib.sha256(blob).hexdigest())
    )
    monkeypatch.setitem(
        study.PROCESSOR_DIGESTS, "unit", study.processor_digest(tmp_path)
    )
    assert study.load_checkpoint("unit", tmp_path) == tmp_path
    (tmp_path / "model.safetensors").write_bytes(b"mismatch")
    with pytest.raises(ValueError):
        study.load_checkpoint("unit", tmp_path)
    pairs, nouns = study.design([record("cup", "left"), record("cup", "right")])
    with pytest.raises(ValueError):
        study.evaluate(pairs, np.ones((1, 1)), np.ones((1, 1)))
    ids = [row["image_id"] for row in pairs[0]]
    for names, boxes in [
        (list(reversed(nouns)), np.ones((2, 2, 2))),
        (nouns, np.ones((1, 2, 2))),
    ]:
        np.savez(tmp_path / "v.npz", image_ids=ids, vocabulary=names, boxes=boxes)
        np.savez(tmp_path / "g.npz", image_ids=ids, scores=np.ones((2, 2)))
        with pytest.raises(ValueError):
            study.report(
                pairs, nouns, tmp_path / "v.npz", tmp_path / "g.npz", tmp_path / "out"
            )


def test_packed_methods_use_closed_dictionary_and_matched_payload():
    pairs, nouns = study.design([record("cup", "left"), record("cup", "right")])
    # columns chair, cup, rows cup left then right
    corners = np.array(
        [
            [[0.7, 0.1, 0.9, 0.8], [0.1, 0.1, 0.3, 0.8]],
            [[0.1, 0.1, 0.3, 0.8], [0.7, 0.1, 0.9, 0.8]],
        ]
    )
    confidence = np.full((2, 2), 0.9)
    methods, matrices = study.packed_evaluation(pairs, nouns, corners, confidence)
    assert set(methods) == set(matrices)
    assert (
        methods["owlv2_pairs_96B"]["strict_correct"]
        == methods["owlv2_regions_96B"]["strict_correct"]
        == 1
    )
    assert methods["owlv2_bag_96B"]["strict_correct"] == 0
    assert methods["owlv2_pairs_96B"]["packed_payload_bytes"] == 192


def test_grounded_gallery_needs_positive_directional_evidence():
    pairs, _ = study.design([record("cup", "left"), record("cup", "right")])
    scored = study.evaluate(
        pairs, np.zeros((2, 2)), np.ones((2, 2), bool), positive_gallery_scores=True
    )
    assert scored["gallery_recall_at_1"] == scored["gallery_recall_at_10"] == 0


def test_modified_processor_is_rejected(tmp_path, monkeypatch):
    import hashlib

    blob = b"checkpoint"
    (tmp_path / "model.safetensors").write_bytes(blob)
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setitem(
        study.CHECKPOINTS,
        "private-test",
        ("repo", "rev", hashlib.sha256(blob).hexdigest()),
    )
    monkeypatch.setitem(
        study.PROCESSOR_DIGESTS, "private-test", study.processor_digest(tmp_path)
    )
    (tmp_path / "config.json").write_text('{"image_size":224}')
    with pytest.raises(ValueError, match="processor"):
        study.load_checkpoint("private-test", tmp_path)
