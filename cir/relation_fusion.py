"""Evaluate a fixed reciprocal-rank fusion of spatial moments and region evidence."""

import argparse
import json
from pathlib import Path

import numpy as np

from .relation_external import design, evaluate, paired_interval


def rank_votes(matrix, positive_only=False):
    """Give equal scores the mean of their possible ranks. Missing geometry gets no vote."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 2D score matrix.")
    votes = np.zeros(matrix.shape)
    for i, row in enumerate(matrix):
        order = np.argsort(-row, kind="stable")
        sorted_scores = row[order]
        starts = np.flatnonzero(np.r_[True, sorted_scores[1:] != sorted_scores[:-1]])
        ends = np.r_[starts[1:], len(row)]
        ranks = (starts + 1 + ends) / 2
        votes[i, order] = np.repeat(1 / (60 + ranks), ends - starts)
    if positive_only:
        votes[matrix <= 0] = 0
    return votes


def align(scores, query_ids, image_ids, canonical):
    if (
        scores.shape != (len(canonical), len(canonical))
        or len(set(canonical)) != len(canonical)
        or set(query_ids) != set(canonical)
        or set(image_ids) != set(canonical)
    ):
        raise ValueError(
            "Score axes require a distinct complete set of the expected IDs."
        )
    q = {key: i for i, key in enumerate(query_ids)}
    gallery = {key: i for i, key in enumerate(image_ids)}
    return scores[np.ix_([q[i] for i in canonical], [gallery[i] for i in canonical])]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "moment", "grounded", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a fresh output file.")
    with args.manifest.open() as src:
        pairs, _ = design(json.loads(line) for line in src)
    ids = [r["image_id"] for pair in pairs for r in pair]
    with np.load(args.moment, allow_pickle=False) as z:
        moment = align(z["fused"], z["image_ids"], z["image_ids"], ids)
    with np.load(args.grounded, allow_pickle=False) as z:
        regions = align(z["owlv2_regions_96B"], z["query_ids"], z["image_ids"], ids)
    scores = rank_votes(moment) + rank_votes(regions, positive_only=True)
    evidence = np.ones(scores.shape, dtype=bool)
    reference = evaluate(pairs, moment, evidence)
    fusion = evaluate(pairs, scores, evidence)
    r1 = [
        np.equal(np.asarray(v["ranks"]).reshape(-1, 2), 1).mean(axis=1)
        for v in (reference, fusion)
    ]
    report = {
        "method": "Equal reciprocal ranks, constant 60, midrank ties, zero geometry abstains.",
        "moment": reference,
        "fusion": fusion,
        "strict_difference_ci95": paired_interval(
            reference["group_hits"], fusion["group_hits"]
        ),
        "recall1_difference_ci95": paired_interval(*r1),
    }
    with args.output.open("x") as out:
        json.dump(report, out)
        out.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
