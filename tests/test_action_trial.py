from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from cir import action_trial as action


def labeled(name, flags, object_ids):
    return {
        "action_name": name,
        "role_name": ["agent", "obj"],
        "label": flags,
        "image_id": [10, 20, 30],
        "ann_id": [11, 21, 31],
        "role_object_id": [11, 21, 31] + object_ids,
    }


def test_truth_uses_role_major_official_format_and_excludes_cooccurrence():
    rows = [
        labeled("hold", [1, 0, 1], [12, 0, 32]),
        labeled("catch", [0, 1, 1], [0, 22, 32]),
    ]
    instances = {
        "categories": [{"id": 1, "name": "person"}, {"id": 7, "name": "ball"}],
        "annotations": [
            {"id": n, "image_id": img, "category_id": cat}
            for img in [10, 20, 30]
            for n, cat in [(img + 1, 1), (img + 2, 7)]
        ],
    }
    labels, active = action.ground_truth(rows, instances, {10, 20, 30})
    pairs = action.match_pairs(labels, active)
    assert len(pairs) == 1
    assert pairs[0]["images"] == [20, 10]
    assert pairs[0]["verbs"] == ["catch", "hold"]
    assert pairs[0]["object"] == "ball"
    with pytest.raises(ValueError):
        action.ground_truth([dict(rows[0], role_object_id=[0, 0, 0])], instances, {10})


def test_predicted_union_crop_and_rank_ties():
    rows = [
        {"label": "person", "score": 0.8, "box": [0.1, 0.1, 0.3, 0.4]},
        {"label": "cup", "score": 0.9, "box": [0.3, 0.2, 0.5, 0.5]},
        {"label": "person", "score": 0.2, "box": [0.7, 0.7, 0.8, 0.8]},
    ]
    assert action.crop_box(rows, "cup", (100, 100)) == (6, 6, 54, 54)
    assert action.crop_box(rows, "horse", (100, 100)) is None
    assert action.strict_hits([[1, 0], [0, 1]]) == [True, True, True]
    assert action.strict_hits([[1, 1], [0, 1]]) == [False, False, False]


def test_end_to_end_scoring_uses_full_fallback_and_keeps_misses(tmp_path):
    pics = tmp_path / "images"
    pics.mkdir()
    for i in [1, 2]:
        Image.new("RGB", (100, 100), ("red" if i == 1 else "blue")).save(
            pics / f"{i:012d}.jpg"
        )
    pair = {
        "images": [1, 2],
        "object": "cup",
        "verbs": ["catch", "hold"],
        "prompts": ["a person catching the cup", "a person holding the cup"],
    }
    plan = {"pairs": [pair]}
    pred = {
        "000000000001.jpg": [
            {"label": "cup", "box": [0.2, 0.2, 0.5, 0.5], "score": 0.8},
            {"label": "person", "box": [0.5, 0.5, 0.8, 0.8], "score": 0.9},
        ],
        "000000000002.jpg": [],
    }
    clip = SimpleNamespace(
        encode_images=lambda imgs: np.eye(2), encode_texts=lambda txts: np.eye(2)
    )
    blip = SimpleNamespace(
        score_pairs=lambda ims, txts: np.array(
            [0.8, 0.2, 0.1, 0.9] if len(ims) == 4 else [0.6, 0.4]
        )
    )
    outcomes = action.evaluate(plan, pred, pics, clip, blip)
    assert outcomes[0]["crop_available"] == [True, False]
    assert np.allclose(outcomes[0]["fused"][0], [0.7, 0.3]) and outcomes[0]["fused"][
        1
    ] == [0.1, 0.9]
    result = action.summarize(outcomes)
    assert result["trials"] == 1 and result["fused"]["strict_text_to_image"] == 1
    assert result["primary"]["wins"] == 0 and result["primary"]["losses"] == 0


def test_prepare_and_score_cli_freezes_evidence(tmp_path, monkeypatch):
    import json
    from zipfile import ZipFile
    from cir import bivlc_panel, bivlc_analysis, models

    photos = tmp_path / "photos"
    photos.mkdir()
    keys = [10, 20]
    for i in keys:
        Image.new("RGB", (12, 10)).save(photos / f"{i:012d}.jpg")
    archive = tmp_path / "instances.zip"
    with ZipFile(archive, "w") as f:
        f.writestr(
            "annotations/instances_val2017.json",
            json.dumps(
                {
                    "categories": [{"id": 2, "name": "cup"}],
                    "annotations": [
                        {"id": i + 2, "image_id": i, "category_id": 2} for i in keys
                    ],
                }
            ),
        )
    actions = tmp_path / "actions.json"
    actions.write_text(
        json.dumps(
            [
                labeled("hold", [1, 0, 0], [12, 0, 0]),
                labeled("catch", [0, 1, 0], [0, 22, 0]),
            ]
        )
    )
    split = tmp_path / "split"
    split.write_text("10\n20\n")
    plan = tmp_path / "plan.json"
    cmd = [
        "prepare",
        "--vcoco",
        str(actions),
        "--split",
        str(split),
        "--coco-zip",
        str(archive),
        "--images",
        str(photos),
        "--output",
        str(plan),
    ]
    with pytest.raises(ValueError, match="pinned"):
        action.main(cmd)
    monkeypatch.setattr(action, "VCOCO_SHA", action.digest(actions))
    monkeypatch.setattr(action, "SPLIT_SHA", action.digest(split))
    action.main(cmd)
    with pytest.raises(SystemExit):
        action.main(cmd)
    assert json.loads(plan.read_text())["overlap"] == 2
    monkeypatch.setattr(bivlc_analysis, "tinyclip_path", lambda x: x)
    monkeypatch.setattr(bivlc_panel, "blip_path", lambda x: x)
    monkeypatch.setattr(
        models,
        "CLIPEncoder",
        lambda *a: SimpleNamespace(
            encode_images=lambda arr: np.eye(2), encode_texts=lambda arr: np.eye(2)
        ),
    )
    monkeypatch.setattr(
        models,
        "BLIPReranker",
        lambda *a: SimpleNamespace(score_pairs=lambda im, tx: np.eye(2).ravel()),
    )
    det = tmp_path / "predicted.jsonl"
    det.write_text(
        "".join(
            json.dumps({"image_id": f"{i:012d}.jpg", "detections": []}) + "\n"
            for i in keys
        )
    )
    out = tmp_path / "scores.json"
    cmd = [
        "score",
        "--plan",
        str(plan),
        "--images",
        str(photos),
        "--detections",
        str(det),
        "--tinyclip",
        "unused",
        "--blip",
        "unused",
        "--output",
        str(out),
    ]
    action.main(cmd)
    result = json.loads(out.read_bytes())
    assert result["summary"]["crop_available_photos"] == 0
    assert result["summary"]["fused"]["strict_text_to_image"] == 1
    assert result["plan_sha256"] == action.digest(plan)


def test_match_never_reuses_photos_and_honors_cap():
    roles = {
        ("ball", "catch"): set(range(10)),
        ("ball", "hold"): set(range(10, 20)),
        ("bottle", "catch"): set(range(20, 30)),
        ("bottle", "hold"): set(range(30, 40)),
    }
    active = {i: {v} for (n, v), ids in roles.items() for i in ids}
    pairs = action.match_pairs(roles, active)
    assert len(pairs) == 6
    assert len({i for p in pairs for i in p["images"]}) == 12
    assert pairs == action.match_pairs(roles, active)
    with pytest.raises(ValueError):
        action.summarize([])
