"""Ground a small scene graph in one consistent, injective assignment of detector boxes."""

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from .relation_index import DIRECTIONS, _candidates, _label, _pack, _score


@dataclass(frozen=True)
class SceneQuery:
    objects: tuple
    relations: tuple

    @classmethod
    def from_dict(cls, specification):
        if not isinstance(specification, dict):
            raise ValueError("Expected a scene with objects and relations.")
        objects = specification.get("objects")
        clauses = specification.get("relations")
        if not isinstance(objects, dict) or not 2 <= len(objects) <= 4:
            raise ValueError("Provide two to four named scene objects.")
        if any(not isinstance(k, str) or not k.strip() for k in objects):
            raise ValueError("Every object needs a nonempty variable name.")
        if not isinstance(clauses, (list, tuple)) or not 1 <= len(clauses) <= 3:
            raise ValueError("Provide one to three spatial relations.")
        resolved = []
        used = set()
        for clause in clauses:
            if not isinstance(clause, (list, tuple)) or len(clause) not in (3, 4):
                raise ValueError(
                    "Expected [subject, direction, object] or [middle, between, a, b]."
                )
            if any(not isinstance(value, str) for value in clause):
                raise ValueError("Relation entries must be strings.")
            subject, name, *targets = clause
            if not (
                (name == "between" and len(targets) == 2)
                or (name in DIRECTIONS and len(targets) == 1)
            ):
                raise ValueError(
                    "Unsupported direction or incorrect number of arguments."
                )
            refs = [subject, *targets]
            if len(set(refs)) != len(refs) or any(k not in objects for k in refs):
                raise ValueError(
                    "Each relation must reference distinct declared variables."
                )
            used.update(refs)
            resolved.append(tuple(clause))
        if used != set(objects):
            raise ValueError("Every declared variable must occur in a relation.")
        return cls(tuple((k, _label(v)) for k, v in objects.items()), tuple(resolved))

    def compiled(self):
        """Each clause is a disjunction of edge conjunctions; between has two orders."""
        positions = {var: i for i, (var, _) in enumerate(self.objects)}

        def edge(a, d, b):
            return positions[a], d, positions[b]

        result = []
        for a, d, b, *rest in self.relations:
            if d == "between":
                c = rest[0]
                result.append(
                    (
                        (edge(b, "left", a), edge(a, "left", c)),
                        (edge(c, "left", a), edge(a, "left", b)),
                    )
                )
            else:
                result.append(((edge(a, d, b),),))
        return tuple(result)


@dataclass(frozen=True)
class SceneHit:
    image_id: str
    score: float
    boxes: dict


def _evaluate(clauses, score_edge):
    values = {
        edge: score_edge(*edge)
        for edge in dict.fromkeys(
            edge for alternatives in clauses for group in alternatives for edge in group
        )
    }
    return np.minimum.reduce(
        [
            np.maximum.reduce(
                [
                    np.minimum.reduce([values[e] for e in group])
                    for group in alternatives
                ]
            )
            for alternatives in clauses
        ]
    )


@lru_cache(maxsize=128)
def _class_lookup(codes):
    table = np.zeros(256, dtype=bool)
    table[list(codes)] = True
    table.flags.writeable = False
    return table


def _class_matches(labels, code):
    if isinstance(code, tuple):
        return _class_lookup(code)[labels]
    return labels == code


def _matching_assignments(regions, codes, clauses):
    """Bind variables in order, dropping an assignment as soon as a clause fails."""
    docs = np.arange(len(regions))
    assignments = np.empty((len(docs), 0), dtype=np.uint8)
    scores = np.ones(len(docs), dtype=np.float32)
    # A clause is ready once all the variables referenced by its alternatives are bound.
    ready_at = [
        max(max(a, b) for alternative in clause for a, _, b in alternative)
        for clause in clauses
    ]
    for i, code in enumerate(codes):
        parent, slot = np.nonzero(_class_matches(regions[docs, :, 0], code))
        options = assignments[parent]
        valid = ~(options == slot[:, None]).any(axis=1)
        docs = docs[parent[valid]]
        scores = scores[parent[valid]]
        assignments = np.column_stack((options[valid], slot[valid].astype(np.uint8)))
        ready = [
            clause
            for clause, stage in zip(clauses, ready_at, strict=True)
            if stage == i
        ]
        if ready:

            def score_edge(a, direction, b):
                return _score(
                    regions[docs, assignments[:, a]],
                    regions[docs, assignments[:, b]],
                    direction,
                    "regions",
                )

            scores = np.minimum(scores, _evaluate(ready, score_edge))
            keep = scores > 0
            docs, assignments, scores = docs[keep], assignments[keep], scores[keep]
    return docs, assignments, scores


def _chunks(regions, candidates, codes):
    # Count typed Cartesian combinations before expanding them. Heavily cluttered
    # images get their own batch, avoiding a gallery-sized allocation of assignments.
    for start in range(0, len(candidates), 512):
        rows = candidates[start : start + 512]
        labels = regions[rows, :, 0]
        counts = np.stack([_class_matches(labels, c).sum(axis=1) for c in codes])
        work = np.cumsum(np.prod(counts, axis=0, dtype=np.int64))
        lower = 0
        while lower < len(rows):
            budget = (work[lower - 1] if lower else 0) + 65536
            upper = max(lower + 1, int(np.searchsorted(work, budget, side="right")))
            yield rows[lower:upper]
            lower = upper


def _bound(regions, docs, codes, clauses, scores, witnesses):
    for rows in _chunks(regions, docs, codes):
        batch = regions[rows]
        images, slots, joint = _matching_assignments(batch, codes, clauses)
        if not len(images):
            continue

        best = np.zeros(len(rows), dtype=np.float32)
        np.maximum.at(best, images, joint)
        scores[rows] = best
        if witnesses is not None:
            winners = np.flatnonzero((joint > 0) & (joint == best[images]))
            unique, first = np.unique(images[winners], return_index=True)
            witnesses[rows[unique]] = slots[winners[first]]


def _ranked_bound(regions, candidates, codes, clauses, scores, witnesses, limit):
    """Stop an exact top-k search once no remaining confidence bound can enter the result."""
    labels = regions[candidates, :, 0]
    conf = regions[candidates, :, 1]
    maxima = {
        code: np.where(_class_matches(labels, code), conf, 0)
        .max(axis=1)
        .astype(np.float32)
        for code in set(codes)
    }

    def upper_edge(a, direction, b):
        # The geometric factor is always at most one, even if this pair cannot
        # realize its two maxima at once. Match the scorer's float32 arithmetic.
        return np.sqrt(maxima[codes[a]] * maxima[codes[b]]) / 255

    upper = _evaluate(clauses, upper_edge)
    order = np.lexsort((candidates, -upper))
    top = np.empty(0, dtype=candidates.dtype)
    for start in range(0, len(order), 96):
        first = order[start]
        if len(top) == limit:
            cutoff = scores[top[-1]]
            if upper[first] < cutoff or (
                upper[first] == cutoff and candidates[first] >= top[-1]
            ):
                break
        docs = candidates[order[start : start + 96]]
        _bound(regions, docs, codes, clauses, scores, witnesses)
        possible = np.concatenate((top, docs[scores[docs] > 0]))
        top = possible[np.lexsort((possible, -scores[possible]))[:limit]]


def _independent(regions, codes, clauses):
    def score_edge(a, d, b):
        best = np.zeros(len(regions), dtype=np.float32)
        for docs, x, y in _candidates(regions, None, codes[a], codes[b], "regions"):
            np.maximum.at(best, docs, _score(x, y, d, "regions"))
        return best

    return _evaluate(clauses, score_edge)


def _pack_image(row, codes, slots):
    detections = row["detections"]
    if not isinstance(detections, (list, tuple)):
        raise ValueError("Expected a list of detections.")
    records = []
    for detection in detections:
        name = _label(detection["label"])
        code = codes.setdefault(name, len(codes) + 1)
        if code > 255:
            raise ValueError("At most 255 object classes fit in the compact index.")
        record = _pack(detection, codes)
        records.append(((-record[1], name, record[2:]), record))
    out = np.zeros((slots, 6), dtype=np.uint8)
    ordered = [rec for _, rec in sorted(records)[:slots]]
    if ordered:
        out[: len(ordered)] = ordered
    return out


@dataclass(frozen=True)
class SceneIndex:
    image_ids: tuple
    labels: tuple
    _regions: np.ndarray
    _postings: tuple

    @classmethod
    def _from_regions(cls, ids, labels, regions):
        if (
            not ids
            or any(not isinstance(i, str) or not i.strip() for i in ids)
            or ids != tuple(sorted(set(ids)))
        ):
            raise ValueError("Expected unique sorted nonempty image IDs.")
        if len(labels) > 255 or labels != tuple(
            sorted(set(_label(label) for label in labels))
        ):
            raise ValueError("Invalid scene index vocabulary.")
        if (
            regions.ndim != 3
            or regions.shape[0] != len(ids)
            or regions.shape[2] != 6
            or not 1 <= regions.shape[1] <= 32
            or regions.dtype != np.uint8
        ):
            raise ValueError("Invalid packed region shape or dtype.")
        categories = regions[:, :, 0]
        if categories.max() > len(labels):
            raise ValueError("Unknown packed category.")
        used = regions[categories > 0]
        if np.any(used[:, 2:4] >= used[:, 4:6]):
            raise ValueError("Invalid region extent.")
        regions.flags.writeable = False
        postings = tuple(
            np.flatnonzero((categories == i).any(axis=1)).astype(np.uint32)
            for i in range(1, len(labels) + 1)
        )
        return cls(ids, labels, regions, postings)

    @classmethod
    def from_relation_index(cls, index):
        return cls._from_regions(index.image_ids, index.labels, index._regions)

    @classmethod
    def build(cls, rows, slots=16):
        if type(slots) is not int or not 1 <= slots <= 32:
            raise ValueError("Use 1 to 32 region slots per photo.")
        codes = {}
        packed = {}
        try:
            for row in rows:
                name = row["image_id"]
                if not isinstance(name, str) or not name.strip() or name in packed:
                    raise ValueError("Expected unique nonempty image IDs.")
                packed[name] = _pack_image(row, codes, slots)
        except (KeyError, TypeError) as error:
            raise ValueError(
                "Expected rows with image_id and labeled detections."
            ) from error
        if not packed:
            raise ValueError("Cannot build an empty scene gallery.")
        ids = tuple(sorted(packed))
        labels = tuple(sorted(codes))
        regions = np.stack([packed[i] for i in ids])
        recode = np.zeros(len(codes) + 1, dtype=np.uint8)
        for code, label in enumerate(labels, 1):
            recode[codes[label]] = code
        regions[:, :, 0] = recode[regions[:, :, 0]]
        return cls._from_regions(ids, labels, regions)

    def detections_for_row(self, row):
        """Read concrete labels, confidences and normalized boxes for one indexed photo."""
        return [
            {
                "label": self.labels[int(record[0]) - 1],
                "score": float(record[1]) / 255,
                "box": (record[2:] / 255).tolist(),
            }
            for record in self._regions[row]
            if record[0]
        ]

    @property
    def region_nbytes(self):
        return self._regions.nbytes

    @property
    def posting_nbytes(self):
        return sum(p.nbytes for p in self._postings)

    def _group_posting(self, code):
        if isinstance(code, tuple):
            return np.unique(np.concatenate([self._postings[c - 1] for c in code]))
        return self._postings[code - 1]

    def _match(self, query, method, evidence, limit=None, options=None, candidate_rows=None):
        if not isinstance(query, SceneQuery) or method not in ("bound", "independent"):
            raise ValueError(
                "Use a validated SceneQuery and method 'bound' or 'independent'."
            )
        scores = np.zeros(len(self.image_ids), dtype=np.float32)
        witnesses = (
            np.zeros((len(scores), len(query.objects)), dtype=np.uint8)
            if evidence
            else None
        )
        codes = []
        label_codes = {label: i for i, label in enumerate(self.labels, 1)}
        for role, label in query.objects:
            names = options[role] if options is not None else (label,)
            group = tuple(
                sorted({label_codes[name] for name in names if name in label_codes})
            )
            if not group:
                return scores, witnesses
            codes.append(group[0] if len(group) == 1 else group)
        posting_lists = sorted((self._group_posting(c) for c in set(codes)), key=len)
        candidates = posting_lists[0]
        for group in posting_lists[1:]:
            candidates = np.intersect1d(candidates, group, assume_unique=True)
        if candidate_rows is not None:
            candidates = np.intersect1d(candidates, candidate_rows)
        clauses = query.compiled()
        if (
            method == "bound"
            and limit is not None
            and 0 < limit < len(candidates) / 2
            and len(candidates) > 96
        ):
            _ranked_bound(
                self._regions, candidates, codes, clauses, scores, witnesses, limit
            )
        elif method == "bound":
            _bound(self._regions, candidates, codes, clauses, scores, witnesses)
        elif len(candidates):
            scores[candidates] = _independent(self._regions[candidates], codes, clauses)
        return scores, witnesses

    def scores(self, query, method="bound"):
        return self._match(query, method, False)[0]

    def search_objects(self, labels, limit=10, *, preferred_rows=None):
        """Return one best detection per photo across the supplied object classes."""
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("Use a nonnegative result limit.")
        requested = {labels} if isinstance(labels, str) else set(labels)
        codes = [i for i, label in enumerate(self.labels, 1) if label in requested]
        if not codes or limit == 0:
            return []
        postings = [self._postings[code - 1] for code in codes]
        rows = postings[0] if len(codes) == 1 else np.unique(np.concatenate(postings))
        regions = self._regions[rows]
        accepted = np.zeros(len(self.labels) + 1, dtype=bool)
        accepted[codes] = True
        confidence = np.where(accepted[regions[:, :, 0]], regions[:, :, 1], 0)
        slots = confidence.argmax(axis=1)
        best = confidence[np.arange(len(rows)), slots]
        valid = np.flatnonzero(best > 0)
        descending_confidence = -best[valid].astype(np.int16)
        if preferred_rows is None:
            ranked = np.argsort(descending_confidence, kind="stable")
        else:
            preferred = np.asarray(preferred_rows)
            if preferred.ndim != 1 or (
                preferred.size
                and (
                    preferred.dtype.kind not in "iu"
                    or preferred.min() < 0
                    or preferred.max() >= len(self.image_ids)
                    or len(np.unique(preferred)) != len(preferred)
                )
            ):
                raise ValueError("Expected distinct valid scene row indices.")
            # Unranked rows share the last rank, so confidence orders those matches.
            rank = np.full(len(self.image_ids), preferred.size, dtype=np.intp)
            rank[preferred.astype(np.intp, copy=False)] = np.arange(preferred.size)
            ranked = np.lexsort((descending_confidence, rank[rows[valid]]))
        order = valid[ranked[:limit]]
        matches = []
        for i in order:
            region = regions[i, slots[i]]
            box = tuple((region[2:] / 255).tolist())
            hit = SceneHit(
                self.image_ids[rows[i]], float(best[i]) / 255, {"subject": box}
            )
            matches.append((hit, self.labels[int(region[0]) - 1]))
        return matches

    def search(self, query, limit=10, method="bound", *, exhaustive=False):
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("Use a nonnegative result limit.")
        scores, slots = self._match(
            query, method, method == "bound", limit=None if exhaustive else limit
        )
        return [hit for _, hit in self._rank_hits(query, scores, slots, limit)]

    def _rank_hits(self, query, scores, slots, limit):
        valid = np.flatnonzero(scores > 0)
        order = valid[np.argsort(-scores[valid], kind="stable")[:limit]]
        for row in order:
            boxes = (
                {}
                if slots is None
                else {
                    name: tuple((self._regions[row, slot, 2:] / 255).tolist())
                    for (name, _), slot in zip(query.objects, slots[row], strict=True)
                }
            )
            yield row, SceneHit(self.image_ids[row], float(scores[row]), boxes)

    def search_groups(self, query, options, limit=10, *, candidate_rows=None):
        """Bind each role to one box from its allowed classes; retain the winning labels."""
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("Use a nonnegative result limit.")
        if (
            not isinstance(query, SceneQuery)
            or set(options) != dict(query.objects).keys()
        ):
            raise ValueError("Supply object classes for every role in the scene query.")
        if limit == 0:
            return []
        scores, slots = self._match(query, "bound", True, limit, options, candidate_rows)
        hits = []
        for row, hit in self._rank_hits(query, scores, slots, limit):
            labels = {
                name: self.labels[int(self._regions[row, slot, 0]) - 1]
                for (name, _), slot in zip(query.objects, slots[row], strict=True)
            }
            hits.append((hit, labels))
        return hits

    def save(self, path):
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent) as tmp:
            np.savez(
                tmp,
                version=1,
                image_ids=np.asarray(self.image_ids, dtype=str),
                labels=np.asarray(self.labels, dtype=str),
                regions=self._regions,
            )
            tmp.flush()
            os.link(tmp.name, path)

    @classmethod
    def load(cls, path):
        try:
            with np.load(path, allow_pickle=False) as data:
                if data["version"].item() != 1:
                    raise ValueError("Unknown scene index version.")
                return cls._from_regions(
                    tuple(data["image_ids"].tolist()),
                    tuple(data["labels"].tolist()),
                    data["regions"],
                )
        except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
            raise ValueError(f"Invalid scene index at {path}: {exc}") from exc


def main(argv=None):
    """Build a region-only scene index from one or more detector JSONL archives."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--detections", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--slots", default=16, type=int)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a fresh output path.")

    def records():
        for path in args.detections:
            with path.open(encoding="utf-8") as file:
                for lineno, line in enumerate(file, 1):
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Invalid JSON in {path} on line {lineno}"
                        ) from exc

    try:
        idx = SceneIndex.build(records(), slots=args.slots)
        idx.save(args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Scene index failed: {exc}\n")
    print(
        json.dumps(
            {
                "photos": len(idx.image_ids),
                "categories": len(idx.labels),
                "region_bytes": idx.region_nbytes,
                "postings_bytes": idx.posting_nbytes,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
