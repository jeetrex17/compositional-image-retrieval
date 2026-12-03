from io import BytesIO
import pytest
from PIL import Image
from cir.refadv import select, normalized_box, pixel_key


def pic(color):
    buf = BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, "PNG")
    return buf.getvalue()


def record(i, name, color, source="openimages"):
    return dict(
        row_idx=i,
        file_name=name + ".jpg",
        image_source=source,
        image={"bytes": pic(color)},
        normal_caption="the chair",
        human_authored=False,
        width=8,
        height=8,
        solution=[0, 0, 8, 8],
    )


def test_selection_deduplicates_and_respects_authored_box():
    rows = [
        record(2, "b", "blue"),
        record(1, "a", "red"),
        record(3, "c", "blue"),
        record(4, "a", "red"),
        record(5, "d", "green", "coco"),
    ]
    blocked = {pixel_key(Image.open(BytesIO(pic("red"))))}
    picked, stats = select(rows, blocked, 3)
    assert len(picked) == 1 and picked[0]["file_name"] in {"b.jpg", "c.jpg"}
    assert select(rows[::-1], blocked, 3)[0] == picked
    assert stats["excluded_by_prior_rgb"] == stats["duplicate_rgb"] == 1
    assert normalized_box(picked[0]) == [0, 0, 1, 1]


def test_invalid_dimensions_fail():
    with pytest.raises(ValueError):
        normalized_box(dict(width=8, height=8, solution=[-1, 0, 8, 8]))


def test_build_on_published_schema(tmp_path, monkeypatch):
    import hashlib
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    import cir.refadv as refadv

    prior = tmp_path / "prior"
    prior.mkdir()
    for i in range(256):
        Image.new("RGB", (2, 2), (i, i, i)).save(prior / f"{i}.jpg", format="PNG")
    row = record(7, "0000000000000007", "red")
    source = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist([row]), source)
    monkeypatch.setattr(
        refadv, "SOURCE", hashlib.sha256(source.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(refadv, "urlopen", lambda *a, **kw: BytesIO(pic("red")))
    (tmp_path / "refadv-policy.json").write_text("{}")
    report = tmp_path / "report.json"
    out = tmp_path / "out"
    refadv.build(source, out, prior, report)
    panel = json.loads((out / "panel.json").read_text())
    assert panel[0]["text"] == "the chair" and panel[0]["target_box"] == [0, 0, 1, 1]
    public = json.loads(report.read_text())
    assert (
        "text" not in public["photos"][0]
        and public["photos"][0]["released_rgb_mae"] == 0
    )
    assert public["prior_unique_rgb"] == 256 and public["gallery"] == 1
