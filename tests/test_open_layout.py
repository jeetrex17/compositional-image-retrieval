import pytest

from cir.open_layout import match_layout, parse_layout


def det(label, box, score=0.8):
    return {"label": label, "box": box, "score": score}


@pytest.mark.parametrize("wording", ["next to", "beside", "adjacent to", "alongside"])
def test_unknown_noun_phrases_and_proximity(wording):
    spec = parse_layout(f"Show me a human {wording} a potty box.")
    assert spec == {
        "objects": {"subject": "human", "object": "potty box"},
        "relations": [["subject", "next_to", "object"]],
    }


@pytest.mark.parametrize(
    "query",
    [
        "dog not near a chair",
        "two dogs beside a chair",
        "a dog left of a person holding a cup",
        "a cup beside a lamp and a chair",
        "a dog beside a person without a bag",
        "a dog between two",
        "pen is held by someone",
        "a dog left of a person with a cat right of that same bike",
    ],
)
def test_does_not_discard_unsupported_constraints(query):
    assert parse_layout(query) is None


def test_qualified_nouns_are_preserved():
    assert parse_layout("a red notebook beside a writing desk")["objects"] == {
        "subject": "red notebook",
        "object": "writing desk",
    }


def test_next_to_requires_aligned_nearby_distinct_instances():
    spec = parse_layout("item alpha beside item beta")
    first = det("item alpha", [0.1, 0.1, 0.3, 0.3])
    for box in [
        [0.75, 0.10, 0.95, 0.30],
        [0.31, 0.31, 0.49, 0.49],
        [0.14, 0.14, 0.23, 0.23],
        [0.11, 0.11, 0.31, 0.31],
        [0.4, 0.1, float("nan"), 0.3],
    ]:
        assert match_layout(spec, [first, det("item beta", box)], (800, 500)) is None
    second = det("item beta", [0.31, 0.12, 0.55, 0.32])
    assert (
        match_layout(spec, [first, second], (800, 500))["evidence"]["object"] == second
    )
    swapped = parse_layout("item beta next to item alpha")
    assert match_layout(swapped, [first, second], (800, 500))["score"] == pytest.approx(
        match_layout(spec, [first, second], (800, 500))["score"]
    )


def test_near_allows_diagonal_and_uses_true_image_dimensions():
    spec = parse_layout("vial near flask")
    rows = [det("vial", [0.1, 0.1, 0.25, 0.25]), det("flask", [0.29, 0.29, 0.44, 0.44])]
    assert match_layout(spec, rows, (600, 600))
    assert match_layout(spec, rows, (3600, 250)) is None


def test_between_requires_two_different_anchor_instances():
    spec = parse_layout("pen between two books")
    midpoint = det("pen", [0.48, 0.25, 0.53, 0.65])
    left = det("books", [0.1, 0.2, 0.3, 0.8])
    right = det("books", [0.65, 0.25, 0.9, 0.8])
    assert not match_layout(spec, [midpoint, left, left], (400, 300))
    assert match_layout(spec, [midpoint, left, right], (400, 300))


def test_chain_is_bound_to_one_anchor():
    spec = parse_layout("cup beside a lamp with a pen below that same lamp")
    a = det("lamp", [0.2, 0.75, 0.3, 0.95])
    b = det("lamp", [0.7, 0.1, 0.8, 0.3])
    cup = det("cup", [0.08, 0.76, 0.19, 0.85])
    pen = det("pen", [0.70, 0.5, 0.85, 0.53])
    assert not match_layout(spec, [a, b, cup, pen], (500, 500))
    assert match_layout(
        spec, [a, b, cup, det("pen", [0.3, 0.96, 0.45, 0.99])], (500, 500)
    )


@pytest.mark.parametrize(
    "query, direction",
    [
        ("a pen underneath a counter", "below"),
        ("a nib above a pen holder", "above"),
        ("a trolley on the right side of a bin", "right"),
        ("the sketchbook to the left of a quill", "left"),
        ("a trolley close to a bin", "near"),
    ],
)
def test_pair_directions(query, direction):
    assert parse_layout(query)["relations"] == [["subject", direction, "object"]]


def test_opposite_sides_preserves_center_and_distinct_objects():
    spec = parse_layout("a pen and quill on opposite sides of the same holder")
    assert spec == parse_layout("a holder between a pen and quill")
    explicit = parse_layout(
        "pen left of a holder and quill on the other side of that holder"
    )
    assert explicit["relations"] == [
        ["first", "left", "anchor"],
        ["last", "right", "anchor"],
    ]
    assert (
        parse_layout("pen near a holder and quill on the other side of that holder")
        is None
    )


def test_invalid_dimensions_and_unsupported_relation():
    spec = parse_layout("pen left of desk")
    rows = [det("pen", [0.1, 0.2, 0.2, 0.3]), det("desk", [0.5, 0.4, 0.9, 0.9])]
    with pytest.raises(ValueError):
        match_layout(spec, rows, (0, 250))
    unknown = {**spec, "relations": [["subject", "touching", "object"]]}
    with pytest.raises(ValueError):
        match_layout(unknown, rows, (500, 500))


@pytest.mark.parametrize(
    "query",
    [
        "pen beside notebook alongside pencil",
        "pen beside notebook adjacent to pencil",
        "pen beside " + "a" * 121,
    ],
)
def test_detector_phrase_must_fit_one_role(query):
    assert parse_layout(query) is None


def test_adjacency_real_landscape_gap_and_occlusion_controls():
    spec = parse_layout("person beside object")
    person = det("person", [0.60, 0.06, 0.84, 0.99])
    neighbor = det("object", [0.11, 0.58, 0.51, 0.92])
    behind = det("object", [0.42, 0.21, 0.65, 0.50])
    assert match_layout(spec, [person, neighbor], (384, 257))
    assert match_layout(spec, [person, behind], (384, 257)) is None


def test_adjacency_rejects_seated_overlap_and_tank_behind_subject():
    spec = parse_layout("person beside object")
    person = det("person", [0.27, 0.29, 0.82, 0.79])
    for box in [[0.21, 0.43, 1.0, 1.0], [0.70, 0.43, 1.0, 0.80]]:
        assert match_layout(spec, [person, det("object", box)], (288, 384)) is None


def test_proximity_reports_edge_gap_in_inspected_photo_pixels():
    rows = [det("pen", [0.1, 0.2, 0.3, 0.4]), det("book", [0.32, 0.2, 0.52, 0.4])]
    size = (800, 400)
    assert match_layout(parse_layout("pen beside book"), rows, size)[
        "box_gap_px"
    ] == pytest.approx(16)
    touching = [rows[0], det("book", [0.3, 0.2, 0.52, 0.4])]
    assert (
        match_layout(parse_layout("pen near book"), touching, size)["box_gap_px"] == 0
    )
    assert "box_gap_px" not in match_layout(
        parse_layout("pen left of book"), rows, size
    )
