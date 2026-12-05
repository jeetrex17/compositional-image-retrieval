"""Look for visible evidence linking a person's hand to a named object."""

from math import hypot, isfinite, prod
import re

from .scene_web import _spatial_text


_PERSON = r"(?:someone|somebody|(?:a |the )?(?:person|human|individual))"
_OBJECT = r"(?:(?:a|an|the) )?([a-z]+(?:[ -][a-z]+){0,5})"
_ACTIVE = re.compile(rf"{_PERSON} (?:(?:is )?holding|holds) {_OBJECT}")
_PASSIVE = re.compile(rf"{_OBJECT} (?:is )?held by {_PERSON}")
_CONSTRAINTS = frozenset(
    """a an the and or but of with without except on in at under above below near
    beside behind between inside outside left right from to next by wearing using
    while who whose which that is are not no none nothing zero one two three four
    five six seven eight nine ten many several multiple both each every all any
    her his their my your its other another only more than as then""".split()
)


def parse_holding(query):
    """Consume a full positive holding request and keep the object's wording."""
    if not isinstance(query, str) or len(query) > 300:
        return None
    text = _spatial_text(query)
    match = _ACTIVE.fullmatch(text) or _PASSIVE.fullmatch(text)
    if match is None:
        return None
    term = match[1]
    if len(term) > 120 or _CONSTRAINTS.intersection(re.split("[ -]", term)):
        return None
    return term


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )


def _box_gap(a, b):
    return hypot(max(0, a[0] - b[2], b[0] - a[2]), max(0, a[1] - b[3], b[1] - a[3]))


def _valid_detection(row):
    try:
        box = tuple(map(float, row["box"]))
        score = float(row["score"])
        label = row["label"]
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if (
        label not in ("person", "hand", "object")
        or len(box) != 4
        or not (0 < score <= 1 and isfinite(score))
        or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)
    ):
        return None
    detection = {"label": label, "score": score, "box": list(box)}
    if label == "person":
        wrists = row.get("wrists")
        detection["wrists"] = (
            [value for wrist in wrists if (value := _valid_wrist(wrist))]
            if isinstance(wrists, (list, tuple))
            else []
        )
    return detection


def _valid_wrist(wrist):
    try:
        x, y = map(float, wrist["point"])
        score = float(wrist["score"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < score <= 1):
        return None
    point = {"point": [x, y], "score": score}
    if wrist.get("side") in ("left", "right"):
        point["side"] = wrist["side"]
    return point


def _owner(hand, people):
    # The wrist may sit just beyond the hand box, at the end of the forearm.
    # Ownership comes from the pose instance even when its person box cuts
    # off the hand or a bystander's person box covers it.
    area = _area(hand)
    radius = min(0.05, 0.55 * hypot(hand[2] - hand[0], hand[3] - hand[1]))
    candidates = []
    for person in people:
        if area > 0.20 * _area(person["box"]) or not person["wrists"]:
            continue

        def gap(wrist):
            x, y = wrist["point"]
            return _box_gap(hand, (x, y, x, y))

        wrist = min(person["wrists"], key=lambda w: (gap(w), -w["score"]))
        distance = gap(wrist) / radius
        if distance < 1:
            candidates.append((distance, person, wrist))
    candidates.sort(key=lambda item: item[0])
    if not candidates:
        return None
    distance, person, wrist = candidates[0]
    # Detector confidence alone cannot identify an owner when two skeletons
    # place a wrist at essentially the same hand.
    if len(candidates) > 1 and candidates[1][0] - distance < 0.35:
        return None
    return (1 - distance) * wrist["score"], person, wrist


def _contact(hand, obj, person):
    hand_area, object_area = _area(hand), _area(obj)
    overlap = _intersection(hand, obj)
    if object_area > min(0.55, 1.5 * _area(person)):
        return None
    if overlap / (hand_area + object_area - overlap) > 0.85:
        # Near-identical proposals can be one region with two text labels.
        return None
    hand_width, hand_height = hand[2] - hand[0], hand[3] - hand[1]
    tolerance = min(0.02, 0.2 * min(hand_width, hand_height))
    gap = _box_gap(hand, obj)
    if gap >= tolerance:
        return None
    # Rule out corner-only box intersections. The hand's middle must be near
    # the object on an axis-scaled ellipse, including for a long, thin pen.
    mid_x, mid_y = (hand[0] + hand[2]) / 2, (hand[1] + hand[3]) / 2
    dx = max(0, obj[0] - mid_x, mid_x - obj[2]) / hand_width
    dy = max(0, obj[1] - mid_y, mid_y - obj[3]) / hand_height
    if hypot(dx, dy) > 0.65:
        return None
    return gap, 1 - gap / tolerance


def bind_holding(detections):
    """Return the strongest hand-contact hypothesis with a unique plausible owner.

    The geometric thresholds are heuristics in normalized image coordinates.
    The score ranks hypotheses and has no probability calibration.
    """
    groups = {"person": [], "hand": [], "object": []}
    for row in detections:
        det = _valid_detection(row)
        if det is not None:
            groups[det["label"]].append(det)
    owned_hands = [
        (hand, ownership)
        for hand in groups["hand"]
        if (ownership := _owner(hand["box"], groups["person"])) is not None
    ]
    best = None
    for obj in groups["object"]:
        candidate = None
        for hand, (ownership_score, person, wrist) in owned_hands:
            contact = _contact(hand["box"], obj["box"], person["box"])
            if contact is None:
                continue
            if candidate and candidate["evidence"]["person"] is not person:
                # Two different people's hands touch this object (e.g. a handoff).
                candidate = None
                break
            gap, proximity = contact
            evidence = {"person": person, "hand": hand, "object": obj}
            strength = prod(item["score"] for item in evidence.values()) ** (1 / 3)
            score = strength * ownership_score * proximity
            if candidate is None or score > candidate["score"]:
                candidate = {
                    "score": score,
                    "evidence": evidence,
                    "hand_object_gap": gap,
                    "wrist": wrist["point"],
                    "wrist_score": wrist["score"],
                }
                if "side" in wrist:
                    candidate["wrist_side"] = wrist["side"]
        if candidate and (best is None or candidate["score"] > best["score"]):
            best = candidate
    return best
