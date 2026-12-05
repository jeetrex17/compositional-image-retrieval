"""Shared ranking policy for grounded relationship results."""


def relation_rank_key(row):
    """Order by relation strength, then full-query cosine, then image ID."""
    return -row["score"], -row.get("similarity_score", float("-inf")), row["image_id"]
