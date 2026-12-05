import pytest

from cir.search import SearchIndex, recall_at_k

import numpy as np


def test_search_uses_cosine_similarity_and_original_image_ids():
    database = np.array([[1, 0], [10, 10], [-2, 0]], dtype=np.float32)
    queries = np.array([[2, 0], [-1, 0]], dtype=np.float32)
    index = SearchIndex.build([71, 9, 40], database)

    ids, scores = index.search(queries, 10)

    np.testing.assert_array_equal(ids, [[71, 9, 40], [40, 9, 71]])
    np.testing.assert_allclose(scores, [[1, 0.7071068, -1], [1, -0.7071068, -1]])
    np.testing.assert_array_equal(database, [[1, 0], [10, 10], [-2, 0]])
    np.testing.assert_array_equal(queries, [[2, 0], [-1, 0]])


def test_round_trip_preserves_model_id_and_rankings(tmp_path):
    index = SearchIndex.build([82, 3], [[1, 0], [0, 1]], model_id="test/model")
    index.save(tmp_path / "index")

    loaded = SearchIndex.load(tmp_path / "index")
    ids, scores = loaded.search([[0, 3]], 1)

    assert loaded.model_id == "test/model"
    np.testing.assert_array_equal(loaded.image_ids, [82, 3])
    np.testing.assert_array_equal(ids, [[3]])
    np.testing.assert_allclose(scores, [[1]])


@pytest.mark.parametrize(
    ("image_ids", "vectors", "message"),
    [
        ([1, 1], [[1, 0], [0, 1]], "distinct"),
        ([1], [[1, 0], [0, 1]], "one image ID"),
        ([1], [[0, 0]], "nonzero"),
        ([1], [[float("nan"), 0]], "finite"),
        ([1], [1, 0], "matrix"),
        ([], [], "matrix"),
        ([1.5], [[1, 0]], "integer"),
    ],
)
def test_rejects_invalid_index_data(image_ids, vectors, message):
    with pytest.raises(ValueError, match=message):
        SearchIndex.build(image_ids, vectors)


@pytest.mark.parametrize("top_k", [0, -1, True])
def test_rejects_invalid_result_count(top_k):
    index = SearchIndex.build([71], [[1, 0]])

    with pytest.raises(ValueError, match="top_k"):
        index.search([[1, 0]], top_k)


def test_rejects_query_with_wrong_dimension():
    index = SearchIndex.build([71], [[1, 0]])

    with pytest.raises(ValueError, match="dimension"):
        index.search([[1, 0, 0]], 1)


def test_recall_measures_how_often_the_paired_image_is_in_top_k():
    assert recall_at_k([[2, 1, 3], [1, 2, 3], [2, 1, 3]], [2, 3, 8], (1, 2, 3)) == {
        "recall@1": 1 / 3,
        "recall@2": 1 / 3,
        "recall@3": 2 / 3,
    }


def test_recall_keeps_large_k_metrics_for_small_galleries():
    assert recall_at_k([[2], [1]], [2, 3]) == {
        "recall@1": 0.5,
        "recall@5": 0.5,
        "recall@10": 0.5,
    }


def test_recall_rejects_an_unpaired_query():
    with pytest.raises(ValueError, match="one expected image"):
        recall_at_k([[2, 1], [1, 2]], [1])


def test_round_trip_does_not_renormalize_saved_vectors(tmp_path):
    index = SearchIndex.build([1], [[6, 7, 9]])
    index.save(tmp_path)

    _, expected_scores = index.search([[1, 0, 0]], 1)
    _, restored_scores = SearchIndex.load(tmp_path).search([[1, 0, 0]], 1)

    np.testing.assert_array_equal(restored_scores, expected_scores)


def test_corrupt_index_reports_which_file_is_invalid(tmp_path):
    (tmp_path / "index.npz").write_bytes(b"this is not an index")

    with pytest.raises(ValueError, match=r"Invalid search index at .*index\.npz"):
        SearchIndex.load(tmp_path)


def test_scores_only_requested_photo_ids_in_order():
    index = SearchIndex.build([71, 9, 40], [[1, 0], [1, 1], [-1, 0]])
    np.testing.assert_allclose(
        index.score_images([[2, 0]], iter([40, 9, 40])), [-1, 2**-0.5, -1]
    )
    assert index.score_images([[2, 0]], []).size == 0
    with pytest.raises(ValueError, match="image ID"):
        index.score_images([[2, 0]], [70])
    with pytest.raises(ValueError, match="one query"):
        index.score_images([[2, 0], [0, 1]], [9])
