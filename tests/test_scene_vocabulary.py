import pytest

from cir import scene_web as language

LABELS = (
    "person",
    "car",
    "bus",
    "truck",
    "bicycle",
    "dog",
    "couch",
    "cell phone",
    "bottle",
    "mouse",
)


@pytest.mark.parametrize(
    ("term", "token", "labels"),
    [
        ("automobiles", "car", ("car",)),
        ("women", "woman", ("person",)),
        ("men", "man", ("person",)),
        ("people", "person", ("person",)),
        ("children", "child", ("person",)),
        ("vehicles", "vehicle", ("bicycle", "car", "bus", "truck")),
        ("sofas", "couch", ("couch",)),
        ("mobile phones", "cell phone", ("cell phone",)),
        ("mice", "mouse", ("mouse",)),
    ],
)
def test_vocabulary_uses_only_available_detector_labels(term, token, labels):
    assert language.canonical_noun(term, LABELS) == token
    assert set(language.option_labels(term, LABELS)) == set(labels)
    assert language.canonical_noun(term, ()) is None


def test_narrower_terms_keep_the_attribute_for_ranking_and_display():
    for noun in ("woman", "man", "child"):
        assert language.needs_semantic_ranking(noun)
        assert "person" in language.wording_note(noun).lower()
    assert not language.needs_semantic_ranking("vehicle")
    assert language.wording_note("car") is None


def test_synonyms_people_and_category_sets_in_composed_queries():
    assert language.parse_relation_query(
        "vehicles are left of automobiles", LABELS
    ) == ("vehicle", "left", "car")
    spec = language.parse_scene_query("a man between two women", LABELS)
    assert spec["objects"] == {"first": "man", "anchor": "woman", "last": "woman"}
    spec = language.parse_scene_query(
        "a dog right of a woman with an automobile left of that person", LABELS
    )
    assert spec["objects"] == {"first": "dog", "anchor": "woman", "last": "car"}
    assert (
        language.parse_scene_query(
            "a dog right of a woman with an automobile left of that man", LABELS
        )
        is None
    )


@pytest.mark.parametrize(
    "query",
    [
        "red automobile left of woman",
        "two vehicles above a woman",
        "man holding a stick left of a car",
    ],
)
def test_vocabulary_preserves_unimplemented_constraints(query):
    assert language.parse_relation_query(query, LABELS) is None


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Show me photos of the automobiles", "car"),
        ("a woman?", "woman"),
        ("vehicles", "vehicle"),
        ("2 cars", None),
        ("the men holding pens", None),
        ("red cars", None),
    ],
)
def test_complete_bare_noun_phrase(query, expected):
    assert language.parse_object_query(query, LABELS) == expected
