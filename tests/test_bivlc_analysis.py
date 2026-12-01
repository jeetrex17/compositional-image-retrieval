import hashlib
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cir import bivlc_analysis as analysis


def trial(i, source, category, scores):
    return dict(row_index=i, image=source, category=category, cosine=scores)


def test_bootstrap_resamples_source_images_and_recomputes_hits(tmp_path, capsys):
    # Two perfect trials share one photo; the other photo fails both directions.
    rows = [
        trial(0, "a.jpg", "add/obj", [[1, 0], [0, 1]]),
        trial(1, "a.jpg", "add/obj", [[1, 0], [0, 1]]),
        trial(2, "b.jpg", "swap/obj", [[1, 1], [1, 1]]),
    ]
    path = tmp_path / "predictions.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert analysis.main(["summarize", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["overall"]["unique_source_images"] == 2
    assert result["overall"]["metrics"]["group"] == dict(
        correct=2, accuracy=2 / 3, ci95=[0, 1]
    )
    assert result["by_category"]["add/obj"]["metrics"]["group"]["ci95"] == [1, 1]
    assert result["bootstrap"]["replicates"] == 2000


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [trial(2, "a.jpg", "edit", [[1, 0], [0, 1]])],
        [trial(0, "", "edit", [[1, 0], [0, 1]])],
        [trial(0, "a.jpg", "edit", [[1, 0], [0, float("nan")]])],
        [dict(trial(0, "a", "c", [[1, 0], [0, 1]]), correct={})],
    ],
)
def test_rejects_invalid_rows(rows):
    with pytest.raises(ValueError):
        analysis.analyze(rows)


def test_pinned_shards_verifies_order_and_hash(tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ["first", "second"]]
    for path in paths:
        path.write_bytes(path.name.encode())
    monkeypatch.setattr(
        analysis,
        "SHARD_HASHES",
        tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths),
    )
    assert analysis.pinned_shards(paths) == tuple(paths)
    with pytest.raises(ValueError, match="SHA-256"):
        analysis.pinned_shards(paths[::-1])
    with pytest.raises(ValueError):
        analysis.pinned_shards(paths[:1])


class Encoder:
    device = "cpu"

    def __init__(self, *_):
        pass

    def encode_images(self, images):
        return np.array([im.getpixel((0, 0))[:2] for im in images])

    def encode_texts(self, texts):
        return np.array([[int(t == "red"), int(t == "green")] for t in texts])


def picture(name, color):
    buffer = BytesIO()
    Image.new("RGB", (1, 1), color).save(buffer, format="PNG")
    return dict(path=name, bytes=buffer.getvalue())


def test_score_command_writes_auditable_predictions_and_preserves_prior_output(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "test.parquet"
    row = dict(
        image=picture("source.png", "red"),
        negative_image=picture("edit.png", "green"),
        caption="red",
        negative_caption="green",
        type="swap",
        subtype="att",
    )
    pq.write_table(pa.Table.from_pylist([row, row]), path)
    assert (
        list(analysis.parquet_rows(path, columns=["caption"], batch_size=1))
        == [{"caption": "red"}] * 2
    )
    monkeypatch.setattr(analysis, "pinned_shards", lambda *_: (path,))
    monkeypatch.setattr(analysis, "tinyclip_path", lambda *_: tmp_path)
    monkeypatch.setattr(analysis, "CLIPEncoder", Encoder)
    output = tmp_path / "scores.jsonl"
    assert analysis.main(["score", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [r["row_index"] for r in rows] == [0, 1]
    assert rows[0]["correct"]["group"] and rows[1]["cosine"] == [[1, 0], [0, 1]]
    assert report["overall"]["metrics"]["group"]["correct"] == 2
    assert report["revision"] == analysis.BIVLC_REVISION
    original = output.read_bytes()
    assert analysis.main(["score", str(output)]) == 1
    assert output.read_bytes() == original


def test_default_downloads_use_pinned_revisions(tmp_path, monkeypatch):
    paths = [tmp_path / "0", tmp_path / "1"]
    for path in paths:
        path.write_bytes(path.name.encode())
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    monkeypatch.setattr(analysis, "SHARD_HASHES", hashes)

    def fetch(repo_id, filename, repo_type, revision):
        assert (repo_id, repo_type, revision) == (
            analysis.BIVLC_DATASET,
            "dataset",
            analysis.BIVLC_REVISION,
        )
        return paths[int(filename.split("-")[1])]

    monkeypatch.setattr(analysis, "hf_hub_download", fetch)
    assert analysis.pinned_shards() == tuple(paths)
    monkeypatch.setattr(
        analysis, "MODEL_FILES", dict(zip(("0", "1"), hashes, strict=True))
    )

    def snapshot(repo_id, revision, allow_patterns):
        assert (repo_id, revision) == (analysis.TINYCLIP, analysis.MODEL_REVISION)
        assert allow_patterns == ["0", "1"]
        return tmp_path

    monkeypatch.setattr(analysis, "snapshot_download", snapshot)
    assert analysis.tinyclip_path() == tmp_path
    with pytest.raises(ValueError, match="replicates"):
        analysis.analyze([], replicates=0)


def test_failed_scoring_cleans_partial_artifact(tmp_path, monkeypatch):
    def fail(*_):
        yield trial(0, "source", "edit", [[1, 0], [0, 1]])
        raise RuntimeError("interrupted")

    path = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(analysis, "predictions", fail)
    monkeypatch.setattr(analysis, "pinned_shards", lambda *_: ())
    monkeypatch.setattr(analysis, "tinyclip_path", lambda *_: tmp_path)
    monkeypatch.setattr(analysis, "CLIPEncoder", Encoder)
    assert analysis.main(["score", str(path)]) == 1
    assert list(tmp_path.iterdir()) == []
