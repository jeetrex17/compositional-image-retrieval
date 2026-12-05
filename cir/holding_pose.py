"""Person boxes and associated wrists from a local torchvision pose checkpoint."""

import math
from pathlib import Path

import numpy as np

from .relation_detect import digest

POSE_FILENAME = "keypointrcnn_resnet50_fpn_coco-fc266e95.pth"
DEFAULT_POSE_PATH = Path("data/local/relations/models") / POSE_FILENAME
POSE_SHA256 = "fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926"
# Keypoint R-CNN returns the unnormalized peak of each joint heatmap.
MIN_WRIST_HEATMAP_SCORE = 3.0
MIN_PERSON_SCORE = 0.65


def pose_people(boxes, scores, keypoints, heatmaps, size):
    """Retain reliable wrists with the specific person instance that predicted them."""
    width, height = size
    scale = np.array([width, height] * 2)
    people = []
    for box, score, points, peaks in zip(
        boxes, scores, keypoints, heatmaps, strict=True
    ):
        if not MIN_PERSON_SCORE <= score <= 1 or not np.isfinite(box).all():
            continue
        box = np.clip(np.array(box) / scale, 0, 1)
        if (box[:2] >= box[2:]).any():
            continue
        wrists = []
        for idx, side in ((9, "left"), (10, "right")):
            x = float(points[idx][0]) / width
            y = float(points[idx][1]) / height
            peak = float(peaks[idx])
            if (
                math.isfinite(peak)
                and peak >= MIN_WRIST_HEATMAP_SCORE
                and 0 <= x <= 1
                and 0 <= y <= 1
            ):
                wrists.append(
                    {"side": side, "point": [x, y], "score": 1 / (1 + math.exp(-peak))}
                )
        people.append(
            {
                "label": "person",
                "score": float(score),
                "box": box.tolist(),
                "wrists": wrists,
            }
        )
    return people


class WristPose:
    """Run Keypoint R-CNN COCO_V1 in evaluation mode; load only a verified local file."""

    def __init__(self, path, device="cpu"):
        if digest(path) != POSE_SHA256:
            raise ValueError("Pose checkpoint SHA-256 mismatch")
        import torch
        from torchvision.models.detection import keypointrcnn_resnet50_fpn

        self.device = device
        model = keypointrcnn_resnet50_fpn(
            weights=None,
            weights_backbone=None,
            min_size=640,
            max_size=1024,
            box_score_thresh=MIN_PERSON_SCORE,
            box_detections_per_img=16,
        )
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        # Match the COCO_V1 pretrained batch-normalization epsilon at evaluation.
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.eps = 0.0
        self.model = model.eval().to(device)

    def detect(self, image):
        import torch
        from torchvision.transforms.functional import to_tensor

        with torch.inference_mode():
            output = self.model([to_tensor(image).to(self.device)])[0]
        return pose_people(
            *(
                output[name].detach().cpu().numpy()
                for name in ("boxes", "scores", "keypoints", "keypoints_scores")
            ),
            image.size,
        )
