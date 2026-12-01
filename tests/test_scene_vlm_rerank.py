import pytest
from cir.scene_vlm_rerank import (
    composite_items,
    input_prompt,
    score_all,
    summarize_pairs,
)


def fixtures():
    rows = []
    for i in range(4):
        rows.append(
            dict(
                pair_id=f"p{i}",
                source_block=i // 2,
                family="between",
                twin_id=f"t{i // 2}",
                caption="a cup between two bottles",
                positive=f"images/{i:024x}.png",
                negative=f"images/{i + 4:024x}.png",
            )
        )
    return rows


def test_blind_documents_sort_and_resume(tmp_path):
    rows = fixtures()
    items = composite_items(rows)
    assert len(items) == 8
    transcript = str(input_prompt(items[0]["caption"]))
    assert "positive" not in transcript and items[0]["image"] not in transcript
    calls = []

    def consume(caption, path):
        calls.append(path.name)
        return 1.0, 0.75

    a = score_all(items, tmp_path, tmp_path / "run.jsonl", "k", consume)
    b = score_all(items, tmp_path, tmp_path / "run.jsonl", "k", consume)
    assert a == b and len(calls) == 8
    with pytest.raises(ValueError):
        score_all(items, tmp_path, tmp_path / "run.jsonl", "wrong", consume)
    rows[0]["negative"] = "images/negative.png"
    with pytest.raises(ValueError):
        composite_items(rows)


def test_strict_ties_and_twin_intervals():
    rows = [
        dict(r, qwen_margin=s)
        for r, s in zip(fixtures(), [[1, 0], [1, 0], [0, 0], [0, 1]])
    ]
    result = summarize_pairs(rows, "qwen_margin")
    assert (result["wins"], result["ties"], result["losses"]) == (2, 1, 1)
    assert result["twins"]["both_correct"]["qwen_margin"]["wins"] == 1


def test_voc_documents_hide_candidate_labels_and_pair_report_matches(tmp_path):
    from cir.scene_vlm_rerank import candidate_items, pair_report, compare

    panel = {
        "queries": [
            {"caption": "left of cow", "positive": [9], "foil": [6], "other": [2]}
        ]
    }
    items = candidate_items(panel)
    assert [x["image"] for x in items] == ["000002.jpg", "000006.jpg", "000009.jpg"]
    assert all(set(x) == {"caption", "image", "item_id"} for x in items)
    panel["queries"][0]["foil"] = [2]
    with pytest.raises(ValueError, match="overlap"):
        candidate_items(panel)
    rows = fixtures()
    tasks = composite_items(rows)
    scores = score_all(
        tasks, tmp_path, tmp_path / "run", "key", lambda c, p: (1.0, 0.8)
    )
    pairs = pair_report(rows, scores)
    assert pairs[0]["qwen_margin"] == [1.0, 1.0]
    baseline = [dict(r, siglip2=[0.0, 1.0]) for r in rows]
    assert compare(pairs, baseline, "siglip2")["difference"] == 0
    baseline[0]["caption"] = "other caption"
    with pytest.raises(ValueError, match="identities"):
        compare(pairs, baseline, "siglip2")


def test_renderer_pinned_head_with_synthetic_hidden_states(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import torch
    import transformers
    from PIL import Image
    from cir import scene_vlm_rerank as module
    from transformers import BatchFeature

    template_dir = tmp_path / "additional_chat_templates"
    template_dir.mkdir()
    (template_dir / "reranker.jinja").write_text("official")
    monkeypatch.setattr(
        module,
        "sha",
        lambda p: (
            module.WEIGHT_SHA if p.suffix == ".safetensors" else module.TEMPLATE_SHA
        ),
    )

    class Tokenizer:
        def get_vocab(self):
            return {"yes": 9693, "no": 2152}

        def apply_chat_template(self, prompt, **kwargs):
            assert prompt[1]["content"][0]["text"] == "a cup"
            assert kwargs["chat_template"] == "official"
            return "image prompt"

    class Processor:
        tokenizer = Tokenizer()

        def __call__(self, **kw):
            assert kw["images"][0].size == (64, 64)
            assert kw["text"] == ["image prompt"]
            return BatchFeature(data={"input_ids": torch.ones(1, 3, dtype=torch.int64)})

    class Backbone(torch.nn.Module):
        def forward(self, **kwargs):
            return SimpleNamespace(
                last_hidden_state=torch.tensor(
                    [[[0.0, 0.0], [0.0, 0.0], [1.0, 2.0]]], dtype=torch.bfloat16
                )
            )

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()
            self.lm_head = torch.nn.Linear(2, 9700, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                self.lm_head.weight[9693] = torch.tensor([3.0, 1.0])
                self.lm_head.weight[2152] = torch.tensor([1.0, 2.0])

    monkeypatch.setattr(
        transformers.AutoProcessor, "from_pretrained", lambda *a, **k: Processor()
    )
    monkeypatch.setattr(
        transformers.Qwen3VLForConditionalGeneration,
        "from_pretrained",
        lambda *a, **k: Model(),
    )
    reranker = module.QwenReranker(tmp_path, "cpu")
    photo = tmp_path / "im.png"
    Image.new("RGB", (61, 62)).save(photo)
    margin, prob = reranker("a cup", photo)
    assert margin == 0.0 and prob == 0.5
    monkeypatch.setattr(module, "sha", lambda p: "other")
    with pytest.raises(ValueError, match="pinned"):
        module.QwenReranker(tmp_path, "cpu")


def test_cli_models_and_independent_candidates(tmp_path, monkeypatch):
    import sys
    import json
    from cir import scene_vlm_rerank as module

    class Model:
        def __init__(self, *_):
            pass

        def __call__(self, caption, image):
            return 1.0, 0.6

    monkeypatch.setattr(module, "QwenReranker", Model)
    common = [
        "prog",
        "--model",
        str(tmp_path),
        "--device",
        "cpu",
        "--images",
        str(tmp_path),
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "".join(json.dumps(dict(r, split="test")) + "\n" for r in fixtures())
    )
    prefix = tmp_path / "reports" / "reranker"
    monkeypatch.setattr(
        sys,
        "argv",
        common
        + [
            "--manifest",
            str(manifest),
            "--journal",
            str(tmp_path / "j"),
            "--output-prefix",
            str(prefix),
        ],
    )
    module.main()
    assert (
        json.loads(prefix.with_suffix(".json").read_text())["all"]["qwen_margin"][
            "ties"
        ]
        == 4
    )
    voc = tmp_path / "voc.json"
    voc.write_text(
        json.dumps(
            {
                "queries": [
                    {"caption": "cup", "positive": [1], "foil": [2], "other": [3]}
                ]
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        common + ["--voc-candidates", str(voc), "--journal", str(tmp_path / "j2")],
    )
    module.main()
    assert len((tmp_path / "j2").read_text().splitlines()) == 3


def test_noun_control_drops_direction_preserves_object_count_and_ids():
    from cir.scene_vlm_rerank import candidate_items

    p = {
        "queries": [
            dict(
                key=["person", "cow", "person", "horizontal"],
                caption="a person to the left of a cow and another person to the right",
                positive=[1],
                foil=[2],
                other=[],
            )
        ]
    }
    full = candidate_items(p)
    bag = candidate_items(p, noun_only=True)
    assert [r["item_id"] for r in full] == [r["item_id"] for r in bag]
    assert all(
        r["caption"] == "a photo containing a cow, a person, and another person."
        for r in bag
    )


def test_voc_result_report_uses_exact_candidate_set(tmp_path):
    from cir.scene_vlm_rerank import candidate_items, score_all, voc_report

    panel = {
        "queries": [
            dict(
                key=["person", "cow", "person", "horizontal"],
                caption="spatial question",
                positive=[1],
                foil=[2],
                other=[3],
            )
        ]
    }
    found = score_all(
        candidate_items(panel, True),
        tmp_path,
        tmp_path / "voc-controls",
        "n",
        lambda c, p: (-float(p.stem), 0.5),
    )
    result = voc_report(panel, found, True)
    assert result["margin"]["macro"]["foil_auc"] == 1.0
    assert result["official_probability"]["macro"]["foil_auc"] == 0.5
    assert result["candidate_pairs"] == 3


def test_cli_reproduces_paired_noun_diagnostic(tmp_path, monkeypatch):
    import json
    import sys
    from cir import scene_vlm_rerank as module

    panel = tmp_path / "panel.json"
    panel.write_text(
        json.dumps(
            {
                "queries": [
                    dict(
                        key=["person", "cow", "person", "horizontal"],
                        caption="relation",
                        positive=[1],
                        foil=[2],
                        other=[],
                    )
                ]
            }
        )
    )
    monkeypatch.setattr(
        module,
        "QwenReranker",
        lambda *_: (
            lambda caption, path: (
                (1 if caption == "relation" else -1) * float(path.stem),
                0.5,
            )
        ),
    )
    common = [
        "rerank",
        "--model",
        str(tmp_path),
        "--images",
        str(tmp_path),
        "--voc-candidates",
        str(panel),
    ]
    out = tmp_path / "output"
    for name in ("full", "noun"):
        argv = common + [
            "--journal",
            str(tmp_path / f"{name}.jsonl"),
            "--output-prefix",
            str(out / name),
        ]
        if name == "noun":
            argv.extend(["--noun-only", "--full-voc-report", str(out / "full.json")])
        monkeypatch.setattr(sys, "argv", argv)
        module.main()
    result = json.loads((out / "noun.json").read_text())
    assert result["candidate_sha256"] == module.sha(panel)
    assert result["full_minus_noun_only"]["auc_difference"] == -1.0
    assert result["full_minus_noun_only"]["ndcg_at_5_difference"] < 0
