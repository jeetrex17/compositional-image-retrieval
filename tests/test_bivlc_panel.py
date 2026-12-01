from types import SimpleNamespace

import numpy as np
import pytest

from cir import bivlc_panel as panel


def test_sample_is_stratified_without_replacement_and_deterministic():
    labels = ["b"] * 40 + ["a"] * 3
    selected = panel.select_indices(labels, 5, 2026)
    assert len(selected) == len(set(selected)) == 8
    assert set(range(40, 43)).issubset(selected)
    assert selected == sorted(selected) == panel.select_indices(labels, 5, 2026)
    with pytest.raises(ValueError):
        panel.select_indices(labels, 0, 2026)


def test_pair_matrix_and_ties(monkeypatch):
    monkeypatch.setattr("cir.bivlc_analysis.rgb_image", lambda cell: cell["path"])
    scan = SimpleNamespace(
        encode_images=lambda _: np.eye(2), encode_texts=lambda _: np.eye(2)
    )

    def joint(images, text):
        assert images == ["one", "one", "two", "two"]
        assert text == ["one", "two", "one", "two"]
        return np.ones(4)

    r = dict(
        image={"path": "one"},
        negative_image={"path": "two"},
        caption="one",
        negative_caption="two",
        type="swap",
        subtype="obj",
    )
    out = panel.score_row(9, r, scan, SimpleNamespace(score_pairs=joint))
    assert out["row_index"] == 9 and out["source_image"] == "one"
    assert out["tinyclip"]["correct"]["group"] and not out["blip"]["correct"]["group"]
    assert out["tinyclip"]["scores"] == [[1, 0], [0, 1]]


def test_paired_intervals_use_equal_stratum_weights():
    def record(g, source, a, b):
        return dict(
            stratum=g,
            source_image=source,
            tinyclip={"correct": dict.fromkeys(panel.METRICS, a)},
            blip={"correct": dict.fromkeys(panel.METRICS, b)},
        )

    rows = [record("a", "i", False, True)] + [
        record("b", f"j{j}", True, False) for j in range(3)
    ]
    result = panel.summarize(rows, 2026, 100)
    m = result["metrics"]["text_to_image"]
    assert m["tinyclip"] == m["blip"] == 0.5
    assert m["difference"] == 0 and m["difference_ci95"] == [0, 0]
    assert m["blip_wins"] == 1 and m["tinyclip_wins"] == 3
    assert result["unique_source_images"] == 4
    assert result["by_stratum"]["b"]["samples"] == 3
    assert result == panel.summarize(rows, 2026, 100)


def test_run_writes_selected_rows_and_refuses_overwrite(tmp_path, monkeypatch):
    import json
    from cir import bivlc_analysis

    meta = dict(type="replace", subtype="obj")
    rows = [
        dict(
            meta,
            image={"path": str(i)},
            negative_image={"path": str(i + 1)},
            caption="x",
            negative_caption="y",
        )
        for i in range(3)
    ]
    monkeypatch.setattr(
        bivlc_analysis, "parquet_rows", lambda path, columns=None: iter(rows)
    )
    monkeypatch.setattr(bivlc_analysis, "rgb_image", lambda cell: cell["path"])
    scan = SimpleNamespace(
        encode_images=lambda _: np.eye(2), encode_texts=lambda _: np.eye(2)
    )
    joint = SimpleNamespace(score_pairs=lambda *args: np.array([1, 0, 0, 1]))
    dest = tmp_path / "trial"
    panel.run(
        [tmp_path / "part"], scan, joint, dest, per_stratum=2, seed=2026, model_info={}
    )
    selected = json.loads((dest / "selection.json").read_text())
    scored = [
        json.loads(line)
        for line in (dest / "predictions.jsonl").read_text().splitlines()
    ]
    assert selected["row_indices"] == [s["row_index"] for s in scored]
    assert (
        json.loads((dest / "summary.json").read_text())["metrics"]["group"]["blip"] == 1
    )
    with pytest.raises(FileExistsError):
        panel.run([], scan, joint, dest, per_stratum=2, seed=2026, model_info={})


def test_command_validates_both_checkpoints_and_reports_metrics(
    tmp_path, monkeypatch, capsys
):
    import hashlib
    from cir import bivlc_analysis

    tiny = tmp_path / "tiny"
    blip = tmp_path / "blip"
    for directory, filename in [
        (tiny, "model.safetensors"),
        (blip, "pytorch_model.bin"),
    ]:
        directory.mkdir()
        (directory / filename).write_bytes(b"fixture")

    expected = hashlib.sha256(b"fixture").hexdigest()
    monkeypatch.setattr(bivlc_analysis, "tinyclip_path", lambda folder: folder)
    monkeypatch.setattr(panel, "BLIP_FILES", {"pytorch_model.bin": expected})
    monkeypatch.setattr(bivlc_analysis, "pinned_shards", lambda _: ("a", "b"))
    monkeypatch.setattr(
        panel, "CLIPEncoder", lambda *args: SimpleNamespace(device="cpu")
    )
    monkeypatch.setattr(
        panel, "BLIPReranker", lambda *args: SimpleNamespace(device="cpu")
    )

    def run(paths, encoder, reranker, output, *, per_stratum, seed, model_info):
        assert paths == ("a", "b") and per_stratum == 20 and seed == 2026
        assert model_info["blip"]["files_sha256"]["pytorch_model.bin"] == expected
        return {"metrics": {"text_to_image": {"tinyclip": 0.3}}}

    monkeypatch.setattr(panel, "run", run)
    args = [
        "--tinyclip",
        str(tiny),
        "--blip",
        str(blip),
        "--output",
        str(tmp_path / "run"),
    ]
    panel.main(args)
    assert "0.3" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        panel.main(args + ["--per-stratum", "0"])
    (blip / "pytorch_model.bin").write_bytes(b"different")
    with pytest.raises(ValueError, match="SHA-256"):
        panel.main(args)


def test_pinned_blip_rejects_changed_preprocessing(tmp_path, monkeypatch):
    import hashlib

    for name in ("pytorch_model.bin", "preprocessor_config.json"):
        (tmp_path / name).write_bytes(b"fixture")
    digest = hashlib.sha256(b"fixture").hexdigest()
    monkeypatch.setattr(
        panel,
        "BLIP_FILES",
        dict.fromkeys(("pytorch_model.bin", "preprocessor_config.json"), digest),
    )
    assert panel.blip_path(tmp_path) == tmp_path
    (tmp_path / "preprocessor_config.json").write_text("{}")
    with pytest.raises(ValueError, match="preprocessor_config"):
        panel.blip_path(tmp_path)
