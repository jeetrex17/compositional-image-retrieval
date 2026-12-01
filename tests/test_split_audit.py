import hashlib
import json

import pytest

from cir import split_audit as audit


def fixture_files(folder):
    train = folder / "train.json"
    train.write_text(
        json.dumps(
            [{"image": "val2014/COCO_val2014_000000000001.jpg", "image_id": "coco_1"}]
            * 2
        )
    )
    annot = folder / "annotations.json"
    annot.write_text(
        json.dumps(
            {"images": [{"id": i, "file_name": f"{i:012d}.jpg"} for i in (1, 2)]}
        )
    )
    full = folder / "full.jsonl"
    full.write_text(
        "".join(
            json.dumps({"row_index": j, "image": f"{i:012d}.jpg"}) + "\n"
            for j, i in enumerate([1, 1, 2, 3])
        )
    )
    return train, annot, full


def test_audit_counts_trials_sources_and_raw_paired_transitions(tmp_path, capsys):
    train, annot, full = fixture_files(tmp_path)
    panel = tmp_path / "panel.jsonl"

    def model_record(hit):
        return {"scores": [[1, 0], [0, 1 if hit else 0]]}

    panel.write_text(
        "".join(
            json.dumps(
                dict(
                    row_index=j,
                    source_image=f"{i:012d}.jpg",
                    tinyclip=model_record(tiny),
                    blip=model_record(blip),
                )
            )
            + "\n"
            for j, i, tiny, blip in [(0, 1, True, False), (2, 2, False, True)]
        )
    )
    shortlist = tmp_path / "queries.jsonl"
    shortlist.write_text(
        "".join(
            json.dumps(dict(image_id=i, baseline_rank=b, reranked_rank=r)) + "\n"
            for i, b, r in [(1, 1, 2), (2, None, None)]
        )
    )
    base = [
        "--train-manifest",
        str(train),
        "--gallery",
        str(annot),
        "--bivlc",
        str(full),
    ]
    assert (
        audit.main(base + ["--panel", str(panel), "--shortlist", str(shortlist)]) == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["manifest"]["unique_images"] == 1
    assert report["manifest"]["md5"] == hashlib.md5(train.read_bytes()).hexdigest()
    assert report["gallery"]["in_manifest"] == {"rows": 1, "source_images": 1}
    assert report["bivlc"]["in_manifest"] == {"rows": 2, "source_images": 1}
    assert report["bivlc_gallery_overlap"] == {"source_images": 3, "in_gallery": 2}
    assert report["panel"]["in_manifest"]["tinyclip_only"] == 1
    assert report["panel"]["absent_from_manifest"]["blip_only"] == 1
    assert report["shortlist"]["in_manifest"]["tinyclip_hits"] == 1
    assert report["shortlist"]["absent_from_manifest"]["neither"] == 1
    assert audit.main(base) == 0
    assert "shortlist" not in json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(
    "bad", ["15_000000384350_1.jpg", "prefix.jpg", None, "a/1337.pdf"]
)
def test_reject_edited_or_invalid_source_filename(bad):
    with pytest.raises(ValueError):
        audit.image_id(bad)


def test_panel_must_match_full_bivlc_source_and_index(tmp_path, capsys):
    train, annot, full = fixture_files(tmp_path)
    panel = tmp_path / "panel.jsonl"
    panel.write_text(
        json.dumps({"row_index": 0, "source_image": "000000000002.jpg"}) + "\n"
    )
    assert (
        audit.main(
            [
                "--train-manifest",
                str(train),
                "--gallery",
                str(annot),
                "--bivlc",
                str(full),
                "--panel",
                str(panel),
            ]
        )
        == 1
    )
    assert "source" in capsys.readouterr().err


def test_rejects_empty_or_inconsistent_shortlist():
    with pytest.raises(ValueError, match="empty"):
        audit.paired_counts([], {1})


@pytest.mark.parametrize(
    "rows",
    [
        [{"image_id": 2, "baseline_rank": None, "reranked_rank": 1}],
        [{"image_id": 2, "baseline_rank": 11, "reranked_rank": 10}],
        [{"image_id": 9, "baseline_rank": None, "reranked_rank": None}],
        [{"image_id": 2, "baseline_rank": 2, "reranked_rank": 1}] * 2,
    ],
)
def test_rejects_inconsistent_shortlist_ranks(tmp_path, rows):
    path = tmp_path / "queries.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        list(audit.shortlist_trials(path, {1, 2}))
