"""Bind a counted group of detected objects to one visible support."""

import re

from .open_layout import _distinct, _valid
from .scene_vocabulary import canonical_noun
from .scene_web import _spatial_text

_COUNTS = {"two": 2, "three": 3, "four": 4, "2": 2, "3": 3, "4": 4}
_PATTERN = re.compile(
    r"(two|three|four|[234]) (.+?)(?: (?:sitting|seated|resting))? "
    r"on (?:top of )?(?:a |an |the )?(.+)"
)


def parse_counted_support(query, labels):
    if not isinstance(query, str) or len(query) > 300:
        return None
    match = _PATTERN.fullmatch(_spatial_text(query))
    if match is None:
        return None
    count, subject, support = match.groups()
    subject = canonical_noun("person" if subject == "persons" else subject, labels)
    support = canonical_noun(support, labels)
    if subject in labels and support in labels and subject != support:
        return _COUNTS[count], subject, support
    return None


def _support_score(subject, support):
    x, y, right, bottom = subject
    left, top, end, base = support
    overlap = max(0, min(right, end) - max(x, left)) / (right - x)
    height = bottom - y
    depth = base - top
    # A backrest can hide the hips and legs. The subject must extend above the
    # support with its lower portion reaching the support's vertical extent.
    if overlap < 0.68 or y > top + 0.12 * depth:
        return 0.0
    if bottom < top - 0.10 * height or bottom > base + 0.28 * height:
        return 0.0
    if y + 0.3 * height > top + 0.42 * depth:
        return 0.0
    return overlap


def _separate_instances(a, b):
    # A detector can report both a full person and a box for their upper body.
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    smaller = min((r[2] - r[0]) * (r[3] - r[1]) for r in (a, b))
    return intersection < 0.9 * smaller and _distinct(a, b)


def match_counted_support(spec, detections):
    count, subject, support = spec
    subjects = []
    valid = sorted(
        (r for r in detections if _valid(r) and r["score"] >= 0.5),
        key=lambda r: -r["score"],
    )
    for row in valid:
        if row["label"] == subject and all(
            _separate_instances(row["box"], other["box"]) for other in subjects
        ):
            subjects.append(row)
    best = None
    for anchor in (r for r in valid if r["label"] == support):
        attached = [
            (row, score)
            for row in subjects
            if (score := _support_score(row["box"], anchor["box"])) > 0
        ]
        if len(attached) != count:
            continue
        score = min(anchor["score"], *(row["score"] * fit for row, fit in attached))
        if best is None or score > best["score"]:
            evidence = {
                f"subject_{i}": row for i, (row, _) in enumerate(attached, start=1)
            }
            best = {"score": score, "evidence": {**evidence, "support": anchor}}
    return best
