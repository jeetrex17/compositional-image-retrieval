import pytest

from cir.counted_support import match_counted_support, parse_counted_support


def det(label, box):
    return dict(label=label, box=box, score=0.95)


BENCH = det("bench", [0.1, 0.5, 0.8, 0.9])
LEFT = det("person", [0.16, 0.14, 0.36, 0.91])
RIGHT = det("person", [0.47, 0.2, 0.72, 0.84])
SPEC = (2, "person", "bench")


def test_parse_full_counted_query():
    labels = ("person", "bench", "cat", "table")
    assert parse_counted_support("Two people on a bench", labels) == SPEC
    assert parse_counted_support("2 persons sitting on the bench", labels) == SPEC
    assert parse_counted_support("three cats on a table", labels) == (3, "cat", "table")
    assert parse_counted_support("two people on a bench by a river", labels) is None


@pytest.mark.parametrize(
    "rows",
    [
        [LEFT, BENCH],
        [LEFT, LEFT, BENCH],
        [LEFT, RIGHT, BENCH, det("person", [0.36, 0.1, 0.47, 0.8])],
        [LEFT, det("person", [0.85, 0.1, 0.99, 0.8]), BENCH],
        [LEFT, det("person", [0.45, 0.01, 0.61, 0.19]), BENCH],
    ],
)
def test_count_only_distinct_people_on_one_bench(rows):
    assert match_counted_support(SPEC, rows) is None


def test_evidence_counts_conditions():
    match = match_counted_support(SPEC, [LEFT, RIGHT, BENCH, LEFT])
    assert sorted(x["label"] for x in match["evidence"].values()) == [
        "bench",
        "person",
        "person",
    ]


def test_partial_detection_inside_one_person_cannot_supply_second_person():
    whole = det("person", [0.40, 0.31, 0.78, 0.85])
    partial = det("person", [0.56, 0.31, 0.78, 0.56])
    assert match_counted_support(SPEC, [whole, partial, BENCH]) is None
