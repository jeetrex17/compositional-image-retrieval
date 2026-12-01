import json
from zipfile import ZipFile

import numpy as np
from PIL import Image

from cir.scene_composites import build, layout, partition_sources, take_cutout


def test_layout_only_moves_one_instance_and_changes_bound_answer():
    for family in ("same_witness", "between"):
        for seed in range(65):
            spec = layout(family, seed, np.random.default_rng(seed))
            pos, neg = spec["positive"], spec["negative"]
            assert [k for k in pos if pos[k] != neg[k]] == [spec["moved"]]
            axis = spec["axis"]
            for centers, expected in ((pos, True), (neg, False)):
                if family == "same_witness":
                    a, b = centers["a"][axis], centers["b"][axis]
                    people = [centers[p][axis] for p in ("p1", "p2")]
                    sign = 1 if spec["ascending"] else -1
                    assert all(
                        (
                            any(sign * (p - a) > 0 for p in people),
                            any(sign * (b - p) > 0 for p in people),
                        )
                    )
                    truth = any(min(a, b) < p < max(a, b) for p in people)
                else:
                    a, b = centers["anchor1"][0], centers["anchor2"][0]
                    truth = min(a, b) < centers["target"][0] < max(a, b)
                assert truth == expected


def test_partition_is_disjoint_and_deterministic():
    values = list(range(100))
    first = partition_sources(values, 7, 5)
    assert first == partition_sources(values[::-1], 7, 5)
    assert len(set().union(*first)) == sum(map(len, first)) == 100


def test_polygon_cutout_keeps_mask_not_rectangle(tmp_path):
    f = tmp_path / "asset.jpg"
    Image.new("RGB", (100, 100), "brown").save(f)
    a = {"segmentation": [[10, 10, 90, 10, 10, 90]], "bbox": [10, 10, 80, 80]}
    out = take_cutout(f, a)
    assert out.mode == "RGBA"
    assert out.getpixel((out.width - 1, out.height - 1))[3] == 0


def make_source(path):
    from PIL import ImageDraw

    path.mkdir()
    records, annotations = [], []
    for i in range(1, 121):
        im = Image.new("RGB", (240, 180), (30 + i, 50, 70))
        draw = ImageDraw.Draw(im)
        if i % 3:
            cat = i % 5 + 1
            draw.rectangle([55, 32, 140, 148], fill="orange")
            annotations.append(
                dict(
                    id=i,
                    image_id=i,
                    category_id=cat,
                    bbox=[55, 32, 85, 116],
                    area=9860,
                    iscrowd=0,
                    segmentation=[[55, 32, 140, 32, 140, 148, 55, 148]],
                )
            )
        name = f"{i:012}.jpg"
        im.save(path / name)
        records.append(
            dict(
                id=i,
                license=4,
                file_name=name,
                height=180,
                width=240,
                flickr_url=f"https://example.org/{i}.jpg",
                coco_url="https://example.org",
            )
        )
    data = dict(
        images=records,
        annotations=annotations,
        categories=[
            dict(id=i + 1, name=n)
            for i, n in enumerate(("person", "dog", "car", "cup", "chair"))
        ],
        licenses=[
            dict(
                id=4,
                name="Attribution",
                url="https://creativecommons.org/licenses/by/2.0/",
            )
        ],
    )
    arc = path.parent / "input.zip"
    with ZipFile(arc, "w") as z:
        z.writestr("annotations/instances_val2017.json", json.dumps(data))
    return arc


def test_end_to_end_preserves_provenance_and_exact_edits(tmp_path):
    image_dir = tmp_path / "photos"
    arc = make_source(image_dir)
    out = tmp_path / "run"
    summary = build(arc, image_dir, out, seed=101, blocks=2, pairs_per_block=8)
    assert summary["pairs"] == 16 and summary["images"] == 32
    pairs = [
        json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()
    ]
    assert {r["moved"] for r in pairs if r["family"] == "between"} == {
        "target",
        "anchor2",
    }
    assert {
        r["query"]["relations"][0][1] for r in pairs if r["family"] == "same_witness"
    } == {"left", "right", "above", "below"}
    assert {p["split"] for p in pairs} == {"dev", "test"}
    used = {s: set() for s in ("dev", "test")}
    for p in pairs:
        used[p["split"]].update(
            [p["background_id"]] + [o["source_image_id"] for o in p["objects"]]
        )
        assert p["caption"] and p["query"]["relations"] and p["changed_pixels"] > 0
        x = np.array(Image.open(out / p["positive"]))
        y = np.array(Image.open(out / p["negative"]))
        assert (x != y).any(axis=2).sum() == p["changed_pixels"]
    assert used["dev"].isdisjoint(used["test"])


def test_audit_independently_detects_pixel_change_outside_asset(tmp_path):
    import pytest
    from cir.scene_composites import audit

    image_dir = tmp_path / "photos"
    archive = make_source(image_dir)
    out = tmp_path / "run"
    build(archive, image_dir, out, seed=101, blocks=2, pairs_per_block=2)
    result = audit(archive, image_dir, out)
    assert result["pairs_with_correct_labels_and_single_mask_edit"] == 4
    p = json.loads((out / "manifest.jsonl").read_text().splitlines()[0])
    path = out / p["positive"]
    with Image.open(path) as im:
        modified = im.copy()
    modified.putpixel((0, 0), (255, 0, 123))
    modified.save(path)
    with pytest.raises(ValueError, match="mask"):
        audit(archive, image_dir, out)


def test_counterbalanced_twin_truth_pixels_and_center_bias(tmp_path):
    from cir.scene_balanced_composites import balanced_audit, build_balanced
    from cir.scene_composites import _judgment

    image_dir = tmp_path / "photos"
    archive = make_source(image_dir)
    out = tmp_path / "balanced"
    build_balanced(archive, image_dir, out, seed=101, blocks=2, twins_per_block=2)
    result = balanced_audit(archive, image_dir, out)
    assert result["verified_twins"] == 4 and result["verified_pairs"] == 8
    assert result["centroid_accuracy_ties_half"] == 0.5
    assert result["area_weighted_centroid_accuracy_ties_half"] == 0.5
    rows = [
        json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()
    ]
    for i in range(0, len(rows), 2):
        a, b = rows[i : i + 2]
        assert a["twin_id"] == b["twin_id"]
        assert a["caption"] != b["caption"]
        assert a["background_id"] != b["background_id"]
        assert _judgment(a, "positive") and not _judgment(a, "negative")
        assert _judgment(b, "positive") and not _judgment(b, "negative")
        for x, y in zip(a["objects"], b["objects"], strict=True):
            assert (
                x["positive_box"] == y["negative_box"]
                and y["positive_box"] == x["negative_box"]
            )
            assert x["annotation_id"] == y["annotation_id"]
        if a["family"] == "same_witness":
            for item in a, b:
                for clause in item["query"]["relations"]:
                    q = dict(item["query"], relations=[clause])
                    assert _judgment(dict(item, query=q), "negative")
