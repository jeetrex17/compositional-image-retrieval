"""Natural-language layouts and image-plane checks over open-vocabulary detections."""

from itertools import combinations, product
from math import hypot, isfinite, sqrt
import re

from .scene_web import _DIRECTION, _direction, _spatial_text


_NEIGHBOR = r"(?:next to|beside|alongside|adjacent to|close to|near)"
_RELATION = rf"(?:{_DIRECTION}|{_NEIGHBOR})"
_NOUN = r"(?:an? |the )?([a-z][a-z -]*?)"
_VERB = r"(?:is |are )?"
_PAIR = re.compile(rf"{_NOUN} {_VERB}({_RELATION}) {_NOUN}")
_CHAIN = re.compile(
    rf"{_NOUN} {_VERB}({_RELATION}) {_NOUN},? (?:with|and) {_NOUN} "
    rf"{_VERB}({_RELATION}|on the other side of) (?:that same|the same|that) (.+)"
)
_BETWEEN = re.compile(rf"{_NOUN} {_VERB}(?:horizontally )?between (.+)")
_OPPOSITE = re.compile(
    rf"{_NOUN} and {_NOUN} {_VERB}on opposite sides of (?:the same )?{_NOUN}"
)
_TWO = re.compile(r"(?:two|2) ([a-z][a-z -]*?)")
_ANCHORS = re.compile(rf"{_NOUN} and {_NOUN}")
_CONSTRAINT_WORDS = frozenset(
    """
    a an the no not nor never neither none zero without except free only both all
    one two three four five six seven eight nine ten several some many any each
    is are was were and or but with while whose who which that has have does
    wearing carrying holding carries holds wears sitting standing riding looking
    under underneath below above left right between beside next near behind in
    front inside outside on top of from at by touching overlapping alongside adjacent close to
""".split()
)


def _object_phrase(phrase):
    words = re.split("[ -]", phrase)
    return (
        len(phrase) <= 120
        and 1 <= len(words) <= 6
        and all(
            word.isascii() and word.isalpha() and word not in _CONSTRAINT_WORDS
            for word in words
        )
    )


def _relation(text):
    if text in {"close to", "near"}:
        return "near"
    if re.fullmatch(_NEIGHBOR, text):
        return "next_to"
    return _direction(text)


def parse_layout(query):
    """Return a complete two- or three-role layout, retaining each requested noun."""
    if not isinstance(query, str) or not 0 < len(query) <= 300:
        return None
    text = _spatial_text(query)
    if match := _CHAIN.fullmatch(text):
        first, d1, anchor, last, d2, repeat = match.groups()
        if repeat != anchor:
            return None
        direction = _relation(d1)
        if d2 == "on the other side of":
            other = {
                "above": "below",
                "below": "above",
                "left": "right",
                "right": "left",
            }.get(direction)
            if other is None:
                return None
        else:
            other = _relation(d2)
        objects = {"first": first, "anchor": anchor, "last": last}
        relations = [["first", direction, "anchor"], ["last", other, "anchor"]]
    elif match := _BETWEEN.fullmatch(text):
        mid, rest = match.groups()
        if two := _TWO.fullmatch(rest):
            a = b = two[1]
        elif pair := _ANCHORS.fullmatch(rest):
            a, b = pair.groups()
        else:
            return None
        objects = {"first": mid, "anchor": a, "last": b}
        relations = [["first", "between", "anchor", "last"]]
    elif match := _OPPOSITE.fullmatch(text):
        a, b, mid = match.groups()
        objects = {"first": mid, "anchor": a, "last": b}
        relations = [["first", "between", "anchor", "last"]]
    elif match := _PAIR.fullmatch(text):
        a, rel, b = match.groups()
        objects = {"subject": a, "object": b}
        relations = [["subject", _relation(rel), "object"]]
    else:
        return None
    if not all(map(_object_phrase, objects.values())):
        return None
    return {"objects": objects, "relations": relations}


def _size(box):
    return box[2] - box[0], box[3] - box[1]


def _overlap(a, b):
    return min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])


def _distinct(a, b):
    x, y = _overlap(a, b)
    inter = max(0, x) * max(0, y)
    aw, ah = _size(a)
    bw, bh = _size(b)
    return inter < 0.65 * (aw * ah + bw * bh - inter)


def _proximity(a, b, size, adjacent):
    aw, ah = _size(a)
    bw, bh = _size(b)
    ox, oy = _overlap(a, b)
    smaller_area = min(aw * ah, bw * bh)
    if max(0, ox) * max(0, oy) > 0.65 * smaller_area:
        return 0.0
    if adjacent:
        # Facing edges have an appreciable shared projection on one axis and
        # little penetration on the other. This excludes objects behind a person.
        projections = (ox / min(aw, bw), oy / min(ah, bh))
        if max(projections) < 0.25 or min(projections) > 0.20:
            return 0.0
    # Measure each gap along its own frame axis and in units of object size.
    reach = 0.6 * sqrt(smaller_area)
    dx = max(0, -ox) / min(0.12 * size[0], reach)
    dy = max(0, -oy) / min(0.12 * size[1], reach)
    return max(0.0, 1 - hypot(dx, dy) / (1.0 if adjacent else 1.5))


def _directional(a, b, name):
    axis = int(name in {"above", "below"})
    delta = b[axis] + b[axis + 2] - a[axis] - a[axis + 2]
    if name in {"right", "below"}:
        delta = -delta
    extents = a[axis + 2] - a[axis] + b[axis + 2] - b[axis]
    return max(0.0, min(1.0, delta / extents))


def _satisfies(clause, boxes, size):
    first, name, second, *rest = clause
    a, b = boxes[first], boxes[second]
    if name == "between":
        c = boxes[rest[0]]
        return max(
            min(_directional(b, a, "left"), _directional(a, c, "left")),
            min(_directional(c, a, "left"), _directional(a, b, "left")),
        )
    if name in {"near", "next_to"}:
        return _proximity(a, b, size, name == "next_to")
    if name in {"left", "right", "above", "below"}:
        return _directional(a, b, name)
    raise ValueError(f"Unsupported layout relation: {name}")


def _valid(row):
    try:
        x, y, r, b = row["box"]
        return 0 < row["score"] <= 1 and 0 <= x < r <= 1 and 0 <= y < b <= 1
    except (KeyError, TypeError, ValueError):
        return False


def match_layout(spec, detections, image_size):
    """Return the strongest assignment satisfying every clause using distinct boxes."""
    width, height = image_size
    if not all(isfinite(x) and x > 0 for x in image_size):
        raise ValueError("Expected positive finite image dimensions")
    names = spec["objects"]
    candidates = [
        [r for r in detections if r.get("label") == term and _valid(r)]
        for term in names.values()
    ]
    best = None
    for rows in product(*candidates):
        pixels = {
            role: tuple(
                v * scale
                for v, scale in zip(r["box"], (width, height) * 2, strict=True)
            )
            for role, r in zip(names, rows, strict=True)
        }
        if any(not _distinct(a, b) for a, b in combinations(pixels.values(), 2)):
            continue
        geometry = min(
            _satisfies(clause, pixels, image_size) for clause in spec["relations"]
        )
        score = geometry * min(r["score"] for r in rows)
        if score > 0 and (best is None or score > best["score"]):
            evidence = {
                role: {
                    "label": r.get("display_label", r["label"]),
                    "score": float(r["score"]),
                    "box": list(r["box"]),
                }
                for role, r in zip(names, rows, strict=True)
            }
            best = {"score": float(score), "evidence": evidence}
    if best is not None and len(spec["relations"]) == 1:
        a, relation, b, *_ = spec["relations"][0]
        if relation in {"next_to", "near"}:
            boxes = best["evidence"]
            ox, oy = _overlap(boxes[a]["box"], boxes[b]["box"])
            best["box_gap_px"] = hypot(min(0, ox) * width, min(0, oy) * height)
    return best
