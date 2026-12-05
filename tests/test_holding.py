import pytest

from cir.holding import bind_holding, parse_holding


@pytest.mark.parametrize(
    ("query", "term"),
    [
        ("A person holding a pen", "pen"),
        ("Someone is holding an ink pen.", "ink pen"),
        ("Show me pictures of a human holding a red fountain pen!", "red fountain pen"),
        ("a person holds the soldering iron", "soldering iron"),
        ("Find an image of someone holding a felt-tip marker", "felt-tip marker"),
        ("person holding pen", "pen"),
        ("a pen held by a person", "pen"),
    ],
)
def test_holding_parses_complete_positive_query(query, term):
    assert parse_holding(query) == term


@pytest.mark.parametrize(
    "query",
    [
        "a person not holding a pen",
        "a woman holding a pen",
        "a pen lying near a person",
        "a person holding a pen and a ruler",
        "a person holding two pens",
        "a person holding a pen left of a cup",
        "a person holding a pen without a cap",
        "person holding her pen",
        "a person holding nothing",
        "a person holding a pen in their left hand",
        "a person holding a pen who is wearing a jacket",
        "a bear holding a pen",
        "people holding pens",
        "a person holding a pen, writing",
        "a person holding",
        "a person holding 3 pens",
        "a person holding " + "a" * 121,
    ],
)
def test_other_or_additional_conditions_remain_for_full_text_search(query):
    assert parse_holding(query) is None


def det(label, box, score=0.7):
    return {"label": label, "score": score, "box": box}


def person(box, wrist, score=0.7):
    return {
        **det("person", box, score),
        "wrists": [{"point": wrist, "score": 0.8, "side": "right"}],
    }


PERSON = person([0.12, 0.1, 0.60, 0.98], [0.38, 0.54])
HAND = det("hand", [0.35, 0.46, 0.42, 0.54], 0.6)
OBJECT = det("object", [0.389, 0.419, 0.405, 0.50], 0.42)


def test_binds_specific_hand_owner_in_multi_person_image_and_preserves_evidence():
    bystander = det("person", [0.61, 0.07, 0.99, 0.99], 0.99)
    far_object = det("object", [0.8, 0.7, 0.84, 0.80], 0.99)
    answer = bind_holding([bystander, PERSON, HAND, far_object, OBJECT])
    assert answer["evidence"] == {"person": PERSON, "hand": HAND, "object": OBJECT}
    assert 0 < answer["score"] <= 1 and answer["hand_object_gap"] == 0
    assert answer == bind_holding([OBJECT, far_object, HAND, PERSON, bystander])


@pytest.mark.parametrize(
    "rows",
    [
        [PERSON, OBJECT],
        [HAND, OBJECT],
        [PERSON, HAND],
        [PERSON, HAND, det("object", [0.65, 0.3, 0.7, 0.35])],
        [PERSON, det("hand", [0.7, 0.4, 0.8, 0.5]), OBJECT],
        [PERSON, HAND, OBJECT, person([0.34, 0.1, 0.85, 0.98], [0.39, 0.53], 0.98)],
        [PERSON, HAND, det("object", [0.01, 0.01, 0.99, 0.99])],
        [PERSON, det("hand", [0.13, 0.2, 0.59, 0.9]), OBJECT],
        [PERSON, HAND, det("object", [0.40, 0.50, 0.3, 0.7])],
        [PERSON, HAND, det("object", [0.39, 0.44, 0.4, 0.5], float("nan"))],
        [PERSON, HAND, det("object", HAND["box"])],
    ],
)
def test_abstains_without_plausible_contact_and_a_unique_owner(rows):
    assert bind_holding(rows) is None


def test_small_localization_gap_costs_confidence():
    near = det("object", [0.421, 0.475, 0.45, 0.506], OBJECT["score"])
    contact = bind_holding([PERSON, HAND, OBJECT])
    approximate = bind_holding([PERSON, HAND, near])
    assert 0 < approximate["hand_object_gap"] < 0.002
    assert 0 < approximate["score"] < contact["score"]


def test_two_people_touching_one_object_has_no_unique_holder():
    first = person([0.05, 0.05, 0.48, 0.98], [0.40, 0.48])
    second = person([0.52, 0.05, 0.95, 0.98], [0.59, 0.48])
    left = det("hand", [0.38, 0.40, 0.46, 0.50])
    right = det("hand", [0.54, 0.40, 0.62, 0.50])
    shared = det("object", [0.41, 0.44, 0.60, 0.46])
    assert bind_holding([first, second, left, right, shared]) is None


def test_writer_wrist_outside_person_box_overrides_bystander_coverage():
    writer = person([0.43, 0.10, 0.96, 0.99], [0.424, 0.51], 0.62)
    bystander = person([0.05, 0.02, 0.58, 0.98], [0.16, 0.24], 0.99)
    hit = bind_holding([writer, bystander, HAND, OBJECT])
    assert hit["evidence"]["person"] == writer
    assert hit["wrist"] == writer["wrists"][0]["point"]
    assert hit["wrist_score"] == 0.8 and hit["wrist_side"] == "right"


@pytest.mark.parametrize(
    "wrists",
    [
        [],
        None,
        [None],
        [{"point": [1.1, 0.5], "score": 1}],
        [{"point": [0.39, 0.51], "score": 0}],
        [{"point": [0.1, 0.1], "score": 1}],
    ],
)
def test_overlap_alone_cannot_establish_ownership(wrists):
    no_owner = {**PERSON, "wrists": wrists}
    assert bind_holding([no_owner, HAND, OBJECT]) is None
