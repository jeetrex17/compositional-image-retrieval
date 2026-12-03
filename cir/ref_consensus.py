"""Label-blind agreement selection and finite-gallery selective grounding audit."""

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

from .witness_audit import iou


def choose(boxes):
    candidates = [
        (
            sum(
                iou(box, other)
                for j, other in enumerate(boxes)
                if i != j and other is not None
            )
            / 2,
            i,
        )
        for i, box in enumerate(boxes)
        if box is not None
    ]
    if not candidates:
        return None, 0.0
    confidence, index = max(candidates, key=lambda pair: (pair[0], -pair[1]))
    return boxes[index], confidence


def remaining_bound(population, sampled, observed, alpha):
    """Invert Pr_K[X <= observed] for sampling without replacement."""
    denominator = comb(population, sampled)
    for errors in range(population - sampled + observed, observed - 1, -1):
        lower_tail = (
            sum(
                comb(errors, x) * comb(population - errors, sampled - x)
                for x in range(max(0, sampled - population + errors), observed + 1)
            )
            / denominator
        )
        if lower_tail > alpha:
            return errors - observed
    raise ArithmeticError("No compatible population count")


def selective(ids, agreement, correct, seed):
    n = len(ids)
    if n != 128 or len(set(ids)) != n:
        raise ValueError("Expected the frozen 128 distinct photos")
    calibration = np.zeros(n, dtype=bool)
    calibration[np.random.default_rng(seed).choice(n, n // 2, replace=False)] = True
    order = np.lexsort((ids, -np.asarray(agreement)))
    rows = []
    chosen = 0
    for size in (16, 32, 64, 96, 128):
        ranks = order[:size]
        seen = ranks[calibration[ranks]]
        unseen = ranks[~calibration[ranks]]
        observed = int((~correct[seen]).sum())
        bound = remaining_bound(size, len(seen), observed, 0.01)
        if len(unseen) and bound / len(unseen) <= 0.20:
            chosen = size
        rows.append(
            dict(
                prefix=size,
                revealed=len(seen),
                revealed_errors=observed,
                remaining=len(unseen),
                upper_errors=bound,
                actual_remaining_errors=int((~correct[unseen]).sum()),
            )
        )
    return dict(
        chosen_prefix=chosen,
        calibration_image_ids=ids[calibration].tolist(),
        prefixes=rows,
    )


def crop_diagonal(path, ids, sent_ids):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(ids, data["image_ids"]) or not np.array_equal(
            sent_ids, data["sent_ids"]
        ):
            raise ValueError("Panel and encoder order disagree")
        scores = data["crop_scores"][np.arange(len(ids)), np.arange(len(ids))]
        return [
            data["boxes"][i, s.argmax()].tolist() if np.isfinite(s).any() else None
            for i, s in enumerate(scores)
        ]


def analyze(panel, owl, sig, tiny, seed):
    if len({len(x) for x in (panel, owl, sig, tiny)}) != 1:
        raise ValueError("Incomplete predictions")
    rows = []
    for record, a, b, c in zip(panel, owl, sig, tiny, strict=True):
        choices = [a, b, c]
        predicted, conf = choose(choices)
        truth = record["target_box"]
        correct = [
            box is not None and iou(box, truth) >= 0.50 for box in [*choices, predicted]
        ]
        rows.append(
            dict(
                image_id=record["image_id"],
                sent_id=record["sent_id"],
                agreement=conf,
                changed=predicted != a,
                owl=correct[0],
                siglip2=correct[1],
                tinyclip=correct[2],
                consensus=correct[3],
                any_model=any(correct[:3]),
            )
        )
    ids = np.array([r["image_id"] for r in rows])
    hits = np.array([r["consensus"] for r in rows])
    base = np.array([r["owl"] for r in rows])
    delta = hits.astype(float) - base
    samples = np.random.default_rng(2026).choice(delta, (2000, len(delta)))
    return dict(
        counts={
            k: sum(r[k] for r in rows)
            for k in ("owl", "siglip2", "tinyclip", "consensus", "any_model", "changed")
        },
        corrected=int((hits & ~base).sum()),
        lost=int((base & ~hits).sum()),
        paired_delta_interval=np.quantile(
            samples.mean(axis=1), [0.025, 0.975]
        ).tolist(),
        selective=selective(ids, np.array([r["agreement"] for r in rows]), hits, seed),
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/local/frontier"))
    parser.add_argument(
        "--results", type=Path, default=Path("reports/results/frontier")
    )
    args = parser.parse_args()
    panel = json.loads((args.data / "panel.json").read_text())
    ids = np.array([r["image_id"] for r in panel])
    sent = np.array([r["sent_id"] for r in panel])
    with np.load(args.data / "owl.npz", allow_pickle=False) as d:
        if not np.array_equal(ids, d["image_id"]) or not np.array_equal(
            sent, d["sent_id"]
        ):
            raise ValueError("OWL order differs from manifest")
        owl = d["boxes"][np.arange(len(ids)), np.arange(len(ids))].tolist()
    sig, tiny = [
        crop_diagonal(args.data / (name + ".npz"), ids, sent)
        for name in ("siglip2", "tinyclip")
    ]
    policy = json.loads((args.results / "consensus-policy.json").read_text())
    result = analyze(panel, owl, sig, tiny, policy["partition_seed"])
    (args.results / "consensus-results.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
