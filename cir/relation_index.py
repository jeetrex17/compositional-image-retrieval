"""Fixed-storage search for directed spatial relationships in detected object boxes.

The compact representations share image IDs and a label vocabulary. Each region
takes six bytes (category, confidence, normalized xyxy). A pair stores two
regions and can answer queries in either orientation. All-zero records are padding.
"""

from dataclasses import dataclass
from itertools import combinations
from numbers import Real
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


DIRECTIONS = ("left", "right", "above", "below")
METHODS = ("pairs", "regions", "bag")


@dataclass(frozen=True)
class RelationHit:
    image_id: str
    score: float
    subject_box: tuple[float, ...] | None
    object_box: tuple[float, ...] | None


def _hit(image_id, score, boxes):
    return RelationHit(
        image_id,
        float(score),
        tuple((boxes[0] / 255).tolist()) if score > 0 else None,
        tuple((boxes[1] / 255).tolist()) if score > 0 else None,
    )


def _label(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A category must be a nonempty string.")
    return value.strip().lower()


def _pack(detection, labels):
    label = labels[_label(detection["label"])]
    score = detection["score"]
    if isinstance(score, bool) or not isinstance(score, Real) or not 0 <= score <= 1:
        raise ValueError("Detector confidence must be in [0, 1].")
    box = np.asarray(detection["box"], dtype=float)
    if (
        box.shape != (4,)
        or not np.all((box >= 0) & (box <= 1))
        or np.any(box[:2] >= box[2:])
    ):
        raise ValueError("Expected normalized xyxy coordinates with positive extents.")
    # Preserve tiny, nonempty boxes that would round to identical endpoints.
    q = np.rint(255 * box).astype(int)
    lo = np.minimum(q[:2], 254)
    hi = np.maximum(q[2:], lo + 1)
    return (label, round(255 * score), *lo.tolist(), *hi.tolist())


def _choose_pairs(boxes, count):
    def confidence(pair):
        a, b = pair
        return -(a[1] * b[1]), a, b

    candidates = sorted(combinations(boxes, 2), key=confidence)
    seen, diverse, remaining = set(), [], []
    for first, second in candidates:
        key = tuple(sorted((first[0], second[0])))
        if key in seen:
            remaining.append((first, second))
        else:
            diverse.append((first, second))
            seen.add(key)
        if len(diverse) == count:
            break
    return (diverse + remaining)[:count]


def _candidates(regions, pairs, subject, obj, method):
    """Yield vectorized subject and object records indexed by source image."""
    if method == "pairs":
        for a, b in ((0, 1), (1, 0)):
            images, slots = np.nonzero(
                (pairs[:, :, a, 0] == subject) & (pairs[:, :, b, 0] == obj)
            )
            yield images, pairs[images, slots, a], pairs[images, slots, b]
        return

    labels = regions[:, :, 0]
    subjects, objects = labels == subject, labels == obj
    matching = np.flatnonzero(subjects.any(axis=1) & objects.any(axis=1))
    # Only form joins for photos containing both categories. Bound peak memory
    # independently of gallery size even for very frequent categories.
    for start in range(0, len(matching), 256):
        subset = matching[start : start + 256]
        image, a, b = np.nonzero(subjects[subset, :, None] & objects[subset, None, :])
        distinct = a != b
        selected = subset[image[distinct]]
        yield selected, regions[selected, a[distinct]], regions[selected, b[distinct]]


def _score(first, second, relation, method):
    a = first.astype(np.float32)
    b = second.astype(np.float32)
    confidence = np.sqrt(a[:, 1] * b[:, 1]) / 255
    if method == "bag":
        return confidence
    axis = 2 if relation in ("left", "right") else 3
    displacement = (b[:, axis] + b[:, axis + 2]) - (a[:, axis] + a[:, axis + 2])
    if relation in ("right", "below"):
        displacement = -displacement
    extents = (b[:, axis + 2] - b[:, axis]) + (a[:, axis + 2] - a[:, axis])
    return confidence * np.clip(displacement / extents, 0, 1)


@dataclass(frozen=True)
class RelationIndex:
    image_ids: tuple[str, ...]
    labels: tuple[str, ...]
    _regions: np.ndarray
    _pairs: np.ndarray

    @classmethod
    def build(cls, rows, bytes_per_image=96):
        if (
            type(bytes_per_image) is not int
            or bytes_per_image < 12
            or bytes_per_image % 12
        ):
            raise ValueError("bytes_per_image must be a positive multiple of 12.")
        try:
            rows = sorted(rows, key=lambda row: row["image_id"])
            ids = tuple(row["image_id"] for row in rows)
            if (
                not ids
                or any(not isinstance(i, str) or not i.strip() for i in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError(
                    "Image IDs must be unique nonempty strings in a nonempty gallery."
                )
            labels = tuple(
                sorted({_label(d["label"]) for r in rows for d in r["detections"]})
            )
            if len(labels) > 255:
                raise ValueError("The packed format supports at most 255 categories.")
            codes = {name: i + 1 for i, name in enumerate(labels)}
            k = bytes_per_image // 12
            regions = np.zeros((len(rows), k * 2, 6), dtype=np.uint8)
            pairs = np.zeros((len(rows), k, 2, 6), dtype=np.uint8)
            for i, row in enumerate(rows):
                records = [_pack(d, codes) for d in row["detections"]]
                ordered = sorted(records, key=lambda b: (-b[1], b))
                kept = ordered[: 2 * k]
                if kept:
                    regions[i, : len(kept)] = kept
                selected = _choose_pairs(ordered, k)
                if selected:
                    pairs[i, : len(selected)] = selected
        except (TypeError, KeyError) as exc:
            raise ValueError(
                "Expected an image ID and a list of labeled detections."
            ) from exc
        regions.flags.writeable = pairs.flags.writeable = False
        return cls(ids, labels, regions, pairs)

    def nbytes(self, method="pairs"):
        """Bytes used by the selected representation, excluding shared identifiers."""
        if method not in METHODS:
            raise ValueError(f"Choose a method from {METHODS}.")
        return (self._pairs if method == "pairs" else self._regions).nbytes

    def _match(self, subject, relation, obj, method, evidence, rows=slice(None)):
        subject, obj = _label(subject), _label(obj)
        if method not in METHODS or relation not in DIRECTIONS:
            raise ValueError(
                f"Choose a method in {METHODS} and a relation in {DIRECTIONS}."
            )
        pairs = self._pairs[rows] if method == "pairs" else None
        regions = self._regions[rows] if method != "pairs" else None
        best = np.zeros(len(pairs if method == "pairs" else regions), dtype=np.float32)
        boxes = np.zeros((len(best), 2, 4), dtype=np.uint8) if evidence else None
        if subject not in self.labels or obj not in self.labels:
            return best, boxes
        candidates = _candidates(
            regions,
            pairs,
            self.labels.index(subject) + 1,
            self.labels.index(obj) + 1,
            method,
        )
        for images, first, second in candidates:
            scores = _score(first, second, relation, method)
            if boxes is not None and scores.size:
                # Stable score order chooses a deterministic witness for each image.
                ordered = np.argsort(-scores, kind="stable")
                unique, first_hit = np.unique(images[ordered], return_index=True)
                winners = ordered[first_hit]
                improves = scores[winners] > best[unique]
                dest, src = unique[improves], winners[improves]
                boxes[dest, 0] = first[src, 2:]
                boxes[dest, 1] = second[src, 2:]
            np.maximum.at(best, images, scores)
        return best, boxes

    def scores(self, subject, relation, obj, method="pairs"):
        """Return one score for every image in image_ids order. Zero means no match."""
        return self._match(subject, relation, obj, method, False)[0]

    def search(self, subject, relation, obj, method="pairs", limit=None):
        """Rank the full gallery; ties resolve by image ID, including zero-score images."""
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("limit must be a nonnegative integer.")
        values, boxes = self._match(subject, relation, obj, method, True)
        ranked = np.argsort(-values, kind="stable")[:limit]
        return [_hit(self.image_ids[i], values[i], boxes[i]) for i in ranked]

    def evidence_for(self, indices, subject, relation, obj, method="regions"):
        """Recover exact matching boxes only for selected gallery rows in the given order."""
        rows = np.asarray(indices)
        if rows.ndim != 1 or (
            len(rows)
            and (
                rows.dtype.kind not in "iu"
                or rows.min() < 0
                or rows.max() >= len(self.image_ids)
            )
        ):
            raise ValueError(
                "Expected a sequence of in-range integer gallery positions."
            )
        rows = rows.astype(np.intp, copy=False)
        values, boxes = self._match(subject, relation, obj, method, True, rows)
        return [
            _hit(self.image_ids[i], value, witness)
            for i, value, witness in zip(rows, values, boxes, strict=True)
        ]

    def save(self, path):
        """Persist both competing payloads in one archive without replacing another run."""
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent) as tmp:
            np.savez(
                tmp,
                version=1,
                image_ids=np.asarray(self.image_ids, dtype=str),
                labels=np.asarray(self.labels, dtype=str),
                regions=self._regions,
                pairs=self._pairs,
            )
            tmp.flush()
            os.link(tmp.name, path)

    @classmethod
    def load(cls, path):
        try:
            with np.load(path, allow_pickle=False) as data:
                if data["version"].item() != 1:
                    raise ValueError("Unknown relation index version.")
                ids, labels = (
                    tuple(data["image_ids"].tolist()),
                    tuple(data["labels"].tolist()),
                )
                regions, pairs = data["regions"], data["pairs"]
                if (
                    not ids
                    or any(not isinstance(i, str) or not i.strip() for i in ids)
                    or ids != tuple(sorted(set(ids)))
                    or len(labels) > 255
                    or labels != tuple(sorted(set(_label(x) for x in labels)))
                ):
                    raise ValueError("Invalid image IDs or vocabulary.")
                if (
                    regions.ndim != 3
                    or regions.shape[0] != len(ids)
                    or regions.shape[2] != 6
                    or regions.shape[1] < 2
                    or regions.shape[1] % 2
                    or pairs.shape != (len(ids), regions.shape[1] // 2, 2, 6)
                ):
                    raise ValueError("Inconsistent region or pair payload dimensions.")
                for records in (regions, pairs):
                    if records.dtype != np.uint8 or np.max(records[..., 0]) > len(
                        labels
                    ):
                        raise ValueError("Invalid packed category or dtype.")
                    populated = records[records[..., 0] != 0]
                    if np.any(populated[:, 2:4] >= populated[:, 4:6]):
                        raise ValueError("Invalid packed box extent.")
                    records.flags.writeable = False
                return cls(ids, labels, regions, pairs)
        except (BadZipFile, KeyError, OSError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid relationship index at {path}: {exc}") from exc
