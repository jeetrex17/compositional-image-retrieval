"""Test a fixed unary projection of the earlier three-object witness selector."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .grounding_frontier import change, overlap, rank


def unary(slots, model):
    """Return the mean of three separately standardized original role contributions."""
    packed = np.asarray(slots, dtype=float) / 255
    b = packed[:, 2:]
    width, height = (b[:, 2:] - b[:, :2]).T
    raw = np.column_stack(
        (
            packed[:, 1],
            np.log(width * height),
            np.log(width / height),
            np.minimum(b[:, :2], 1 - b[:, 2:]).min(axis=1),
        )
    )

    def roles(name):
        return np.asarray(model[name])[:12].reshape(3, 4)

    return (
        (((raw[:, None, :] - roles("mean")) / roles("scale")) * roles("coefficient"))
        .sum(axis=-1)
        .mean(axis=1)
    )


def choose(text, confidence, prior, live):
    best = live[np.lexsort((live, -text[live]))[:3]]
    if not len(best):
        return [], None, None, None
    return (
        best.tolist(),
        int(best[0]),
        int(best[np.argmax(confidence[best])]),
        int(best[np.argmax(prior[best])]),
    )


def report(panel, scores, model):
    ids = scores["image_ids"]
    if not np.array_equal(ids, [r["image_id"] for r in panel]) or not np.array_equal(
        scores["sent_ids"], [r["sent_id"] for r in panel]
    ):
        raise ValueError("Panel order differs")
    rows = []
    for i, r in enumerate(panel):
        slots = scores["slots"][i]
        live = np.flatnonzero((slots[:, 1] > 0) & (slots[:, 0] > 0))
        p = np.full(len(slots), -np.inf)
        p[live] = unary(slots[live], model)
        pool, text, conf, prior = choose(
            scores["crop_scores"][i, i], slots[:, 1], p, live
        )
        row = {k: r[k] for k in ("image_id", "sent_id")}
        row.update(rank_whole=rank(scores["whole_scores"][i], ids, i), pool=pool)
        vals = overlap(slots[:, 2:] / 255, np.array(r["target_box"]))
        for name, slot in (("text", text), ("confidence", conf), ("prior", prior)):
            row[name + "_slot"] = slot
            row[name + "_iou"] = float(vals[slot]) if slot is not None else 0.0
        row["oracle_iou"] = max((float(vals[j]) for j in pool), default=0.0)
        rows.append(row)

    def counts(mask):
        yes = {
            k: np.array([r[k + "_iou"] >= 0.5 for r in rows]) & mask
            for k in ("text", "confidence", "prior", "oracle")
        }
        return {
            "counts": {k: int(v.sum()) for k, v in yes.items()},
            "prior_minus_text": change(yes["prior"], yes["text"]),
            "prior_minus_confidence": change(yes["prior"], yes["confidence"]),
        }

    return {
        "queries": len(rows),
        "whole_joint_at_5": counts(np.array([r["rank_whole"] <= 5 for r in rows])),
        "source_grounding": counts(np.ones(len(rows), dtype=bool)),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "scores", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("reports/results/transfer/witness-rerank-model.json"),
    )
    args = parser.parse_args()
    panel = json.loads(args.panel.read_text())
    with np.load(args.scores, allow_pickle=False) as z:
        scores = {
            name: z[name]
            for name in (
                "image_ids",
                "sent_ids",
                "slots",
                "crop_scores",
                "whole_scores",
            )
        }
    result = report(panel, scores, json.loads(args.model.read_text()))
    for k, p in (
        ("panel", args.panel),
        ("scores", args.scores),
        ("model", args.model),
        ("policy", Path("reports/results/frontier/ref-prior-policy.json")),
    ):
        result[k + "_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
