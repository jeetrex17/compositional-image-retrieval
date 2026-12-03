import numpy as np

from cir.ref_swap import assess, choose, crop_coords, overlap, summarize


def record(image, sentence, box, ref=None, text=None, cat="chair"):
    return {
        "image_id": image,
        "sent_id": sentence,
        "ref_id": ref or sentence,
        "category": cat,
        "target_box": box,
        "text": text or f"chair {sentence}",
    }


def test_choose_balanced_disjoint_deterministic():
    a, b = [0, 0, 0.3, 0.4], [0.5, 0.5, 1, 1]
    rows = [
        record(i, 2 * i + k, box) for i in (1, 2, 3) for k, box in enumerate((a, b))
    ]
    rows += [
        record(4, 9, a),
        record(4, 10, a),
        record(5, 11, a),
        record(5, 12, b, cat="cup"),
        record(6, 13, a, text="Blue  Chair"),
        record(6, 14, b, text="blue chair"),
        record(7, 15, a, ref=88),
        record(7, 16, b, ref=88),
    ]
    panel = choose(rows, {1}, 2)
    assert [p[0]["image_id"] for p in panel] == [2, 3]
    assert choose(list(reversed(rows)), {1}, 1) == choose(rows, {1}, 1)


def test_joint_requires_two_grounded_choices_and_counts_ties():
    a, b = [0, 0, 0.4, 0.4], [0.6, 0.6, 1, 1]
    sample = assess([a, b], [a, b], [[1, 0], [0, 1]], [[1, 0], [0, 1]])
    assert sample["both_grounded"] and sample["available"]
    assert sample["gold_assignment"] == 1 and sample["gold_both"]
    tied = assess([a, b], [a], [[0], [0]], [[1, 1], [1, 1]])
    assert not tied["available"] and not tied["both_grounded"]
    assert tied["gold_assignment"] == 0 and tied["gold_preference"] == [0, 0]
    empty = assess([a, b], [], np.empty((2, 0)), [[0, 1], [1, 0]])
    assert empty["winning_slots"] == [-1, -1] and empty["gold_assignment"] == -1
    assert summarize([sample, tied])["both_grounded"]["rate"] == 0.5


def test_coords_and_overlap():
    assert crop_coords([0.1, 0.2, 0.81, 0.73], (10, 10)) == (1, 2, 9, 8)
    assert overlap([0, 0, 0, 0], [0, 0, 0, 0]) == 0


def test_end_to_end_frozen_pairs_on_generated_pixels(tmp_path, monkeypatch):
    import json
    from PIL import Image
    import cir.ref_swap as swap

    root = tmp_path / "data"
    root.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    imgs = root / "images"
    imgs.mkdir()
    a, b = [0, 0, 0.4, 0.4], [0.6, 0.6, 1, 1]
    pair = [record(1, 10, a), record(1, 20, b)]
    (root / "panel.json").write_text("[]")
    (root / "eligible.json").write_text(json.dumps(pair))
    for n in ("swap-protocol.json", "swap-context-policy.json"):
        (out / n).write_text("{}")
    images = ["train2017/000000000001.jpg"]
    slots = np.zeros((1, 16, 6), np.uint8)
    slots[0, :2, :2] = 1
    slots[0, :2, 2:] = np.array([a, b]) * 255
    index = tmp_path / "data/local/whole-scenes"
    index.mkdir(parents=True)
    np.savez(index / "expanded.npz", image_ids=images, regions=slots)
    Image.new("RGB", (50, 50), "blue").save(imgs / "000000000001.jpg")
    from zipfile import ZipFile

    with ZipFile(tmp_path / "photos.zip", "w") as z:
        z.write(imgs / "000000000001.jpg", "train2017/000000000001.jpg")
    monkeypatch.chdir(tmp_path)
    scores = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], float)
    monkeypatch.setattr(swap, "score", lambda *a: scores)
    for action, extra in (
        ("select", ["--image-zip", str(tmp_path / "photos.zip")]),
        ("tinyclip", []),
        ("siglip2", []),
        ("compare", []),
        ("siglip2", ["--context"]),
    ):
        monkeypatch.setattr(
            "sys.argv",
            ["program", action, "--root", str(root), "--out", str(out), *extra],
        )
        swap.main()
    report = json.loads((out / "swap-siglip2-context.json").read_text())
    assert report["summary"]["both_grounded"]["rate"] == 1
    assert report["context_minus_crop"]["both_grounded"]["rate"] == 0
    with Image.open(root / "swap-context/000000000001-00.png") as im:
        assert im.size == (50, 50) and np.any(
            np.all(np.asarray(im) == (255, 0, 0), axis=2)
        )


def test_faulty_scores_do_not_silently_change_panel():
    import pytest
    from cir.ref_swap import evaluate_scores

    with pytest.raises(ValueError, match="Unexpected score"):
        evaluate_scores([], np.empty((0, 2)))
    with pytest.raises(ValueError, match="Missing"):
        evaluate_scores([{"paths": [1, 2]}], np.array([[0, 0], [1, np.nan]]))


def test_pair_decoders_compete_over_same_eligible_boxes():
    from cir.ref_swap_decoder import decode, method_outcome

    common = [0.00, 0.00, 0.30, 0.30]
    other = [0.42, 0.50, 0.59, 0.70]
    last = [0.72, 0.76, 0.97, 0.98]
    # Both independent preferences choose common. Distinct favors absolute B score
    # on other; contrastive excludes common (it suits both) and prefers B on last.
    boxes = [common, other, last]
    scores = np.array([[0.90, 0.85, 0.10], [0.89, 0.84, 0.50]])
    out = decode(scores, boxes)
    assert out["independent"] == (0, 0)
    assert out["distinct"] in ((0, 1), (1, 0))
    assert out["contrastive"] == (0, 2) or out["contrastive"] == (1, 2)
    assert method_outcome((0, 2), boxes, [common, last])["both"]
    assert method_outcome((2, 0), boxes, [common, last])["crossed"]
    assert decode(np.zeros((2, 2)), [common, common])["distinct"] == (-1, -1)
    assert decode(np.empty((2, 0)), [])["independent"] == (-1, -1)


def test_decoder_cli_and_pair_alignment(tmp_path, monkeypatch):
    from cir import ref_swap_decoder as dec
    import json
    import pytest

    a, b = [0, 0, 0.4, 0.4], [0.6, 0.6, 1, 1]
    pair = [record(1, 10, a), record(1, 20, b)]
    (tmp_path / "panel.json").write_text(json.dumps([pair]))
    slots = np.zeros((1, 16, 6), np.uint8)
    slots[0, :2, :2] = 1
    slots[0, :2, 2:] = np.array([a, b]) * 255
    np.savez(
        tmp_path / "ind.npz", image_ids=["train2017/000000000001.jpg"], regions=slots
    )
    rows = [
        {
            "image_id": 1,
            "sent_ids": [10, 20],
            "both_grounded": True,
            "box_scores": [[1, 0], [0, 1]],
        }
    ]
    for name in ("tinyclip", "siglip2", "tinyclip-context", "siglip2-context"):
        (tmp_path / f"swap-{name}.json").write_text(json.dumps({"rows": rows}))
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "--panel",
            str(tmp_path / "panel.json"),
            "--index",
            str(tmp_path / "ind.npz"),
            "--out",
            str(tmp_path),
        ],
    )
    dec.main()
    report = json.loads((tmp_path / "swap-decoders.json").read_text())["siglip2"]
    assert report["summary"]["contrastive"]["both"]["rate"] == 1
    assert report["contrasts"]["distinct_minus_independent"]["corrected"] == 0
    with pytest.raises(ValueError, match="Mismatched"):
        dec.report(rows, [[pair[1], pair[0]]], {1: [a, b]})
    with pytest.raises(ValueError, match="Pair counts"):
        dec.report(rows, [], {})
    with pytest.raises(ValueError, match="finite"):
        dec.decode([[1], [np.nan]], [a])
