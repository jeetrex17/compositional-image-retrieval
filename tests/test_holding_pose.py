import numpy as np
import pytest

from cir.holding_pose import pose_people


def test_keeps_instance_specific_reliable_wrists_in_original_image_coordinates():
    points = np.zeros((2, 17, 3))
    points[0, 9, :2] = [140, 120]
    points[0, 10, :2] = [66, 99]
    points[1, 10, :2] = [350, 180]
    scores = np.zeros((2, 17))
    scores[0, 9], scores[1, 10] = 6, 7
    people = pose_people(
        [[40, 0, 200, 160], [180, 40, 390, 200]],
        [0.9, 0.85],
        points,
        scores,
        (400, 200),
    )
    assert people[0]["box"] == pytest.approx([0.1, 0, 0.5, 0.8])
    assert [(w["side"], w["point"]) for w in people[0]["wrists"]] == [
        ("left", [0.35, 0.6])
    ]
    assert [(w["side"], w["point"]) for w in people[1]["wrists"]] == [
        ("right", [0.875, 0.9])
    ]
    assert all(0 < p["wrists"][0]["score"] <= 1 for p in people)


def test_preserves_detected_people_with_no_reliable_wrists_for_ambiguity():
    points = np.zeros((1, 17, 3))
    points[0, 9, :2] = [-50, 10]
    scores = np.zeros((1, 17))
    scores[0, 9] = 10
    assert (
        pose_people([[0, 0, 90, 100]], [0.95], points, scores, (100, 100))[0]["wrists"]
        == []
    )


def test_untrusted_pose_weights_are_rejected_before_loading(tmp_path):
    from cir.holding_pose import WristPose

    checkpoint = tmp_path / "weights.pth"
    checkpoint.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="SHA-256"):
        WristPose(checkpoint)
