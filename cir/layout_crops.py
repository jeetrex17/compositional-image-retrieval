"""Cross-check detector boxes with an independent SigLIP2 crop/text scorer."""

from functools import lru_cache
from math import ceil, floor, log

import numpy as np

from .open_layout import _valid
from .scene_vocabulary import option_labels


def _context_boxes(rows, indexed):
    """Find proposals that may be fragments of a larger indexed object."""
    contexts = []
    for i, row in enumerate(rows):
        a = row["box"]
        area = (a[2] - a[0]) * (a[3] - a[1])
        alternatives = []
        for other in indexed:
            if not _valid(other) or other["score"] < 0.85:
                continue
            label = other["label"]
            if (
                label == row["label"]
                or row["label"].endswith(" " + label)
                or label in option_labels(row["label"], (label,))
            ):
                continue
            b = other["box"]
            other_area = (b[2] - b[0]) * (b[3] - b[1])
            overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
                0, min(a[3], b[3]) - max(a[1], b[1])
            )
            if area <= other_area <= 3 * area and overlap >= area / 2:
                union = (
                    min(a[0], b[0]),
                    min(a[1], b[1]),
                    max(a[2], b[2]),
                    max(a[3], b[3]),
                )
                overlap_score = other["score"] * overlap / (area + other_area - overlap)
                alternatives.append((overlap_score, label, union))
        if alternatives:
            _, label, union = max(alternatives)
            contexts.append((i, label, union))
    return contexts


def _crop(image, box):
    x, y, right, bottom = box
    w, h = image.size
    return image.crop((floor(x * w), floor(y * h), ceil(right * w), ceil(bottom * h)))


class CropVerifier:
    def __init__(self, logits):
        self.logits = logits

    def verify(self, image, detections, terms, indexed=()):
        """Retain supported regions and downweight proposals with weak crop evidence."""
        rows = [r for r in detections if r.get("label") in terms and _valid(r)]
        if not rows or {r["label"] for r in rows} != set(terms):
            return []
        # The detector bounds the number of proposals per term before this step.
        contexts = _context_boxes(rows, indexed)
        crops = [_crop(image, r["box"]) for r in rows] + [
            _crop(image, box) for _, _, box in contexts
        ]
        labels = tuple(
            dict.fromkeys((*terms, "object", *(label for _, label, _ in contexts)))
        )
        try:
            scores = np.asarray(self.logits([*crops, image], labels))
        finally:
            for crop in crops:
                crop.close()
        if (
            scores.shape != (len(crops) + 1, len(labels))
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Invalid crop/text score matrix")
        ids = np.array([terms.index(r["label"]) for r in rows])
        own = scores[np.arange(len(rows)), ids]
        disputed = set()
        for j, (i, other, _) in enumerate(contexts, start=len(rows)):
            # Require strong contrary evidence both around the region and in the frame.
            gap = scores[[j, -1], labels.index(other)] - scores[[j, -1], ids[i]]
            if np.min(gap) > log(100):
                disputed.add(i)
        retained = []
        for i, r in enumerate(rows):
            if i in disputed:
                continue
            col = ids[i]
            margin = own[i] - scores[i, labels.index("object")]
            if r["label"] != "object" and margin < log(2):
                continue
            # A weaker instance can still qualify when its crop increases support
            # for the phrase relative to the full frame. All terms use the same odds.
            weaker_than_peer = max(own[ids == col]) - own[i] > log(4)
            localized_gain = own[i] - scores[-1, col]
            if weaker_than_peer and localized_gain < log(2):
                continue
            weight = 1 / (1 + np.exp(-np.clip(margin, -80, 80)))
            retained.append({**r, "score": float(r["score"] * weight)})
        return retained


def load_crop_verifier(checkpoint, device):
    """Open a local SigLIP checkpoint, caching text features and batching crop inference."""
    import torch
    from torch.nn.functional import normalize
    from transformers import AutoModel, AutoProcessor

    dtype = torch.float32 if device == "cpu" else torch.float16
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = (
        AutoModel.from_pretrained(checkpoint, local_files_only=True, dtype=dtype)
        .to(device)
        .eval()
    )

    @lru_cache(maxsize=64)
    def text_features(terms):
        batch = processor(
            text=[f"a photo of a {term}." for term in terms],
            padding="max_length",
            truncation=True,
            max_length=model.config.text_config.max_position_embeddings,
            return_tensors="pt",
        ).to(device)
        return normalize(model.get_text_features(**batch).float())

    @torch.inference_mode()
    def logits(images, terms):
        text = text_features(terms)
        scores = []
        for start in range(0, len(images), 4):
            batch = processor(images=images[start : start + 4], return_tensors="pt").to(
                device=device, dtype=dtype
            )
            vectors = normalize(model.get_image_features(**batch).float())
            scores.append(
                ((vectors @ text.T) * model.logit_scale.exp() + model.logit_bias)
                .cpu()
                .numpy()
            )
        return np.concatenate(scores)

    return CropVerifier(logits)
