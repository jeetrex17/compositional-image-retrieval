import pytest
from PIL import Image
from cir.frontier_qwen_twins import prepare, preferences, assemble


def test_reject_different_crop_pixels(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "swap-crops").mkdir()
    im = Image.new("RGB", (6, 4), "red")
    im.save(tmp_path / "images/1.png")
    pair = [
        dict(
            image_id=1,
            sent_id=i + 1,
            text=f"query {i}",
            image="images/1.png",
            target_box=box,
        )
        for i, box in enumerate([[0, 0, 0.5, 1], [0.5, 0, 1, 1]])
    ]
    for i in range(2):
        im.crop((0, 0, 3, 4)).save(tmp_path / f"swap-crops/{1:012d}-{i:02d}.png")
    items, digest = prepare([pair], tmp_path)
    assert len(items) == 4 and len(digest) == 64
    assert len({x["item_id"] for x in items}) == 4
    Image.new("RGB", (3, 4), "blue").save(tmp_path / f"swap-crops/{1:012d}-01.png")
    with pytest.raises(ValueError, match="pixel"):
        prepare([pair], tmp_path)


def test_strict_vs_assignment():
    assert preferences([[3, 2], [5, 5]]) == ([1, 0], 1)
    assert preferences([[3, 2], [5, 4]]) == ([1, -1], 0)


def test_assemble_agrees_with_paired_deltas():
    pairs = [[dict(image_id=6, sent_id=s) for s in [1, 2]]]
    found = {
        f"6/{s}/{i}": dict(margin=v, official_probability=v)
        for s, vs in [(1, [1, 0]), (2, [0, 1])]
        for i, v in enumerate(vs)
    }
    sig = [dict(image_id=6, sent_ids=[1, 2], gold_scores=[[0, 1], [1, 0]])]
    r = assemble(pairs, found, sig)
    assert r["methods"]["margin"]["joint"]["wins"] == 1
    assert r["vs_siglip2"]["both_independent"]["rate"] == 1
    assert r["native_vs_siglip2"]["assignment"]["rate"] == 1


def test_cli_redacts_text_from_generated_report(tmp_path, monkeypatch):
    import sys
    import json
    import cir.frontier_qwen_twins as twins

    root = tmp_path
    (root / "images").mkdir()
    (root / "swap-crops").mkdir()
    im = Image.new("RGB", (4, 4), "blue")
    im.save(root / "images" / "source.png")
    pair = [
        dict(
            image_id=5,
            sent_id=i,
            text=f"private phrase {i}",
            target_box=[i / 2, 0, (i + 1) / 2, 1],
            image="images/source.png",
        )
        for i in range(2)
    ]
    for i, row in enumerate(pair):
        im.crop((i * 2, 0, i * 2 + 2, 4)).save(
            root / f"swap-crops/000000000005-{i:02d}.png"
        )
    (root / "swap-panel.json").write_text(json.dumps([pair]))
    (root / "swap-siglip2.json").write_text(
        json.dumps(
            dict(rows=[dict(image_id=5, sent_ids=[0, 1], gold_scores=[[1, 0], [0, 1]])])
        )
    )
    monkeypatch.setattr(
        twins, "QwenReranker", lambda *args: lambda text, image: (1.0, 0.5)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["test", "--root", str(root), "--out", str(root), "--device", "cpu"],
    )
    twins.main()
    public = (root / "qwen-twins.json").read_text()
    monkeypatch.setattr(
        twins, "QwenReranker", lambda *args: pytest.fail("inference on replay")
    )
    monkeypatch.setattr(sys, "argv", sys.argv + ["--replay"])
    twins.main()
    assert (root / "qwen-twins.json").read_text() == public
    assert (
        "private phrase" not in public
        and json.loads(public)["methods"]["margin"]["joint"]["ties"] == 1
    )
