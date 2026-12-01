import json
from zipfile import ZipFile
import pytest
from cir.scene_language_audit import annotate_sentence, source_geometry, evaluate, main


def e(n, words):
    return f"[/EN#{n}/people {words}]"


def test_free_text_and_role_extraction_are_separate():
    marked = f"{e(1, 'A man')} is standing between {e(2, 'two women')} ."
    text, roles = annotate_sentence(marked)
    assert text == "A man is standing between two women ."
    assert roles == ("1", "2", "2")
    separate = f"Today {e(4, 'the bicycle')} between {e(2, 'a dog')} and {e(3, 'a car')} waits."
    assert annotate_sentence(separate)[1] == ("4", "2", "3")
    for sentence in (
        f"{e(1, 'A player')} caught {e(2, 'a ball')} passing between {e(3, 'two men')}.",
        f"{e(0, 'A man')} sits between {e(1, 'two women')}.",
        f"{e(1, 'A man')} lies between {e(1, 'two men')}.",
        f"{e(1, 'A man')} sits between {e(2, 'one woman')} and {e(2, 'her')}.",
        marked + " and " + marked.replace("#1/", "#5/"),
    ):
        assert annotate_sentence(sentence)[1] is None


def test_grounding_rejects_missing_and_duplicate_boxes():
    boxes = {"1": [(5, 0, 7, 2)], "2": [(0, 0, 2, 2), (10, 4, 12, 6)]}
    r = source_geometry(("1", "2", "2"), 100, boxes)
    assert r["horizontal"] and r["horizontal_5pct"]
    assert r["x_centers"] == [6, 1, 11]
    assert source_geometry(("1", "2", "2"), 101, boxes)["horizontal_5pct"] is False
    assert source_geometry(("1", "2", "3"), 100, boxes) is None
    assert source_geometry(("1", "2", "2"), 100, {**boxes, "2": boxes["1"] * 2}) is None


def test_dataset_artifact_counts_splits_and_never_releases_raw_text(tmp_path):
    for split, image in (("train", "1"), ("val", "2"), ("test", "3")):
        (tmp_path / f"{split}.txt").write_text(image + "\n")
    (tmp_path / "UNRELATED_CAPTIONS").write_text("# format\n3 2\n")
    with ZipFile(tmp_path / "annotations.zip", "w") as z:
        for i in range(1, 4):
            z.writestr(
                f"Sentences/{i}.txt",
                f"{e(1, 'A person')} between {e(2, 'two people')} .\nSomeone above a box and below the same box.",
            )
            objects = "".join(
                f"<object><name>{c}</name><bndbox><xmin>{x}</xmin><ymin>1</ymin><xmax>{x + 2}</xmax><ymax>7</ymax></bndbox></object>"
                for c, x in [(1, 5), (2, 0), (2, 10)]
            )
            z.writestr(
                f"Annotations/{i}.xml",
                f"<annotation><size><width>100</width></size>{objects}</annotation>",
            )
    summary, rows = evaluate(tmp_path, {"person"})
    assert summary["by_split"]["test"]["counts"]["captions"] == 2
    assert summary["by_split"]["test"]["counts"]["known_unrelated"] == 1
    assert summary["all"]["counts"]["verbatim_grammar"] == 3
    assert summary["all"]["counts"]["two_directions_and_same"] == 3
    assert summary["all"]["images"]["between"] == 3
    assert len(rows) == 3 and "Someone" not in json.dumps([summary, rows])
    import numpy as np

    protocol = tmp_path / "protocol.json"
    protocol.write_text(
        json.dumps(
            {
                "unchanged_sources": ["annotations.zip"],
                "source_commit": "fixture",
                "source_repository": "fixture",
            }
        )
    )
    index = tmp_path / "labels.npz"
    np.savez(index, labels=["person", *[f"c{i}" for i in range(79)]])
    main(
        [
            "--source",
            str(tmp_path),
            "--index",
            str(index),
            "--protocol",
            str(protocol),
            "--output-dir",
            str(tmp_path / "results"),
        ]
    )
    written = json.loads((tmp_path / "results/language-summary.json").read_text())
    assert written["all"] == summary["all"]
    assert len(written["input_sha256"]["annotations.zip"]) == 64
    (tmp_path / "val.txt").write_text("1\n")
    with pytest.raises(ValueError):
        evaluate(tmp_path, {"person"})
