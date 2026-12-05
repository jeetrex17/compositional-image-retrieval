"""Detect named objects with OWLv2 and localize wrists for holding queries."""

from pathlib import Path
from threading import Lock

import numpy as np

from .frontier_owl import forward, load_owl, normalized_boxes
from .holding_pose import (
    DEFAULT_POSE_PATH as DEFAULT_POSE_PATH,
    POSE_FILENAME,
    WristPose,
)
from .models import _inference_device
from .witness_audit import iou


DEFAULT_MODEL_DIR = Path("data/local/relations/models/owlv2")
_ROLES = ("hand", "object")
_MIN_SCORE = (0.10, 0.15)
_MAX_PER_ROLE = 16


def decode_detections(logits, proposals, size, roles=_ROLES, thresholds=_MIN_SCORE):
    """Return distinct visible boxes independently for each text prompt."""
    if logits.shape != (len(proposals), len(roles)) or not (
        np.isfinite(logits).all() and np.isfinite(proposals).all()
    ):
        raise ValueError("Invalid open-vocabulary detector output")
    boxes = normalized_boxes(proposals, size)
    visible = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    scores = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
    detections = []
    for col, (role, threshold) in enumerate(zip(roles, thresholds, strict=True)):
        candidates = np.flatnonzero(visible & (scores[:, col] >= threshold))
        ordered = candidates[np.argsort(-scores[candidates, col], kind="stable")]
        kept = []
        for idx in ordered:
            box = boxes[idx].tolist()
            if any(iou(box, other) >= 0.5 for other in kept):
                continue
            kept.append(box)
            detections.append(
                {"box": box, "label": role, "score": float(scores[idx, col])}
            )
            if len(kept) == _MAX_PER_ROLE:
                break
    return detections


class HoldingDetector:
    """Load the pinned checkpoint on first use and serialize inference on one device."""

    def __init__(self, model_dir=DEFAULT_MODEL_DIR, device="auto", pose_path=None):
        self.model_dir = Path(model_dir)
        self.device = device
        self.pose_path = (
            Path(pose_path) if pose_path else self.model_dir.parent / POSE_FILENAME
        )
        self._pose = None
        self._lock = Lock()
        self._components = None

    @staticmethod
    def _prompt(term):
        if not isinstance(term, str) or not 1 <= len(term.strip()) <= 120:
            raise ValueError("Enter a nonempty object name of at most 120 characters.")
        term = term.strip()
        article = "an" if term[:1].lower() in "aeiou" else "a"
        return f"{article} {term}"

    def detect(self, images, object_term):
        prompts = ("a human hand", self._prompt(object_term))
        return self._predict(images, prompts, _ROLES, _MIN_SCORE, include_pose=True)

    def detect_objects(self, images, terms):
        """Detect each requested text independently and return its boxes on each image."""
        if not isinstance(terms, (tuple, list)) or not terms:
            raise ValueError("Supply the object names for this layout.")
        prompts = [self._prompt(term) for term in terms]
        labels_to_prompts = dict(
            zip((term.strip() for term in terms), prompts, strict=True)
        )
        labels = tuple(labels_to_prompts)
        return self._predict(
            images,
            tuple(labels_to_prompts.values()),
            labels,
            (0.15,) * len(labels),
            include_pose=False,
        )

    def _predict(self, images, prompts, labels, thresholds, *, include_pose):
        import torch

        with self._lock, torch.inference_mode():
            if self._components is None:
                self.device = _inference_device(self.device)
                self._components = load_owl(self.model_dir, self.device)
            model, processor, dtype = self._components
            results = []
            for image in images:
                with image.convert("RGB") as rgb:
                    logits, proposals = forward(
                        model, processor, dtype, self.device, rgb, prompts
                    )
                    regions = decode_detections(
                        logits, proposals, rgb.size, labels, thresholds
                    )
                    if include_pose and {region["label"] for region in regions} == set(
                        _ROLES
                    ):
                        if self._pose is None:
                            # TorchVision detection operators run on CPU on all supported hosts.
                            device = "cuda" if self.device.startswith("cuda") else "cpu"
                            self._pose = WristPose(self.pose_path, device)
                        regions = [*self._pose.detect(rgb), *regions]
                    results.append(regions)
            return results
