"""Compare two exact retrieval strategies for the same frozen spatial scoring rule."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .relation_index import DIRECTIONS, _candidates, _label, _score


def _terms(labels, subject, relation, obj, limit):
    if relation not in DIRECTIONS or type(limit) is not int or limit < 1:
        raise ValueError(
            "Choose a supported spatial relation and a positive integer limit."
        )
    return (
        labels.get(_label(subject), 0),
        DIRECTIONS.index(relation),
        labels.get(_label(obj), 0),
    )


def _codes(index):
    return {label: i + 1 for i, label in enumerate(index.labels)}


def _key(a, b, direction, width):
    return (a * width + b) * 4 + direction


def _doc_type(index):
    return np.uint16 if len(index.image_ids) <= 65536 else np.uint32


def _direct_offsets(keys, size):
    offsets = np.r_[0, np.cumsum(np.bincount(keys.astype(int), minlength=size))]
    if offsets[-1] > np.iinfo(np.uint32).max:
        raise ValueError("Posting offset exceeds the uint32 format.")
    return offsets.astype(np.uint32)


def _record_pairs(index, method):
    if method == "pairs":
        for slot in range(index._pairs.shape[1]):
            yield index._pairs[:, slot, 0], index._pairs[:, slot, 1]
    elif method == "regions":
        for i, j in combinations(range(index._regions.shape[1]), 2):
            yield index._regions[:, i], index._regions[:, j]
    else:
        raise ValueError("Use the regions or pairs representation.")


@dataclass(frozen=True)
class SpatialPostings:
    """Materialize every positive directed relation, ordered by score then gallery ID."""

    labels: dict
    offsets: np.ndarray
    documents: np.ndarray
    scores: np.ndarray

    @classmethod
    def build(cls, index, method):
        labels = _codes(index)
        width = len(labels) + 1
        keys, docs, values = [], [], []
        for first, second in _record_pairs(index, method):
            present = np.flatnonzero((first[:, 0] != 0) & (second[:, 0] != 0))
            a, b = first[present], second[present]
            for direction, name in enumerate(DIRECTIONS):
                score = _score(a, b, name, method)
                keep = score > 0
                ac = a[keep, 0].astype(np.int32)
                bc = b[keep, 0].astype(np.int32)
                # A left of B and B right of A are the same evidence.
                flip = ac > bc
                key = _key(
                    np.minimum(ac, bc),
                    np.maximum(ac, bc),
                    np.where(flip, direction ^ 1, direction),
                    width,
                )
                docs.append(present[keep])
                keys.append(key)
                values.append(score[keep])
                # Two instances with the same name can fill either subject role.
                same = ac == bc
                docs.append(present[keep][same])
                keys.append(key[same] ^ 1)
                values.append(score[keep][same])
        keys, docs, values = map(np.concatenate, (keys, docs, values))
        if len(keys):
            order = np.lexsort((-values, docs, keys))
            keys, docs, values = keys[order], docs[order], values[order]
            first = np.r_[True, (np.diff(keys) != 0) | (np.diff(docs) != 0)]
            keys, docs, values = keys[first], docs[first], values[first]
            order = np.lexsort((docs, -values, keys))
            keys, docs, values = keys[order], docs[order], values[order]
        return cls(
            labels,
            _direct_offsets(keys, width * width * 4),
            docs.astype(_doc_type(index)),
            values.astype(np.float32),
        )

    @property
    def nbytes(self):
        return self.offsets.nbytes + self.documents.nbytes + self.scores.nbytes

    def top(self, subject, relation, obj, limit=10):
        a, d, b = _terms(self.labels, subject, relation, obj, limit)
        key = _key(min(a, b), max(a, b), d ^ int(a > b), len(self.labels) + 1)
        start, stop = map(int, self.offsets[key : key + 2])
        end = min(stop, start + limit)
        return self.documents[start:end], self.scores[start:end]


@dataclass(frozen=True)
class CategoryPostings:
    """Look up both nouns first, then evaluate the packed geometry in candidate images."""

    index: object
    method: str
    labels: dict
    offsets: np.ndarray
    documents: np.ndarray

    @classmethod
    def build(cls, index, method):
        if method not in ("pairs", "regions"):
            raise ValueError("Use the regions or pairs representation.")
        records = (
            index._regions
            if method == "regions"
            else index._pairs.reshape(len(index.image_ids), -1, 6)
        )
        cats = records[..., 0]
        groups = [
            np.flatnonzero((cats == i).any(axis=1))
            for i in range(1, len(index.labels) + 1)
        ]
        offsets = np.cumsum([0, 0] + [len(group) for group in groups], dtype=np.uint32)
        docs = np.concatenate(groups) if groups else np.empty(0, dtype=int)
        return cls(index, method, _codes(index), offsets, docs.astype(_doc_type(index)))

    @property
    def nbytes(self):
        return self.documents.nbytes + self.offsets.nbytes

    def top(self, subject, relation, obj, limit=10):
        a, _, b = _terms(self.labels, subject, relation, obj, limit)
        left = self.documents[self.offsets[a] : self.offsets[a + 1]]
        right = self.documents[self.offsets[b] : self.offsets[b + 1]]
        ids = np.intersect1d(left, right, assume_unique=True)
        values = np.zeros(len(ids), dtype=np.float32)
        regions = self.index._regions[ids] if self.method == "regions" else None
        pairs = self.index._pairs[ids] if self.method == "pairs" else None
        for docs, first, second in _candidates(regions, pairs, a, b, self.method):
            np.maximum.at(values, docs, _score(first, second, relation, self.method))
        positive = np.flatnonzero(values > 0)
        best = positive[np.argsort(-values[positive], kind="stable")[:limit]]
        return ids[best], values[best]
