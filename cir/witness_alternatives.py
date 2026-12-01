"""Decompose unconfirmed returned evidence into retained alternative availability."""

import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path

from .scene_eval import program
from .scene_index import SceneIndex, SceneQuery
from .voc_transfer import DESIGN, read_regions
from .witness_audit import coco_regions, match_witness


def compatible_slots(key, slots, labels, gold):
    axis = {"horizontal": 0, "vertical": 1}[key[3]]
    decoded = {
        j: (
            labels[int(row[0]) - 1],
            tuple(row[2:].astype(float) / 255),
            int(row[2 + axis]) + int(row[4 + axis]),
        )
        for j, row in enumerate(slots)
        if row[0] and row[1]
    }
    by_role = [
        [j for j, (name, _, _) in decoded.items() if name == noun] for noun in key[:3]
    ]
    for assignment in product(*by_role):
        if len(set(assignment)) != 3:
            continue
        a, b, c = (decoded[j][2] for j in assignment)
        if not a < b < c:
            continue
        predicted = {
            role: decoded[j][1] for role, j in zip("abc", assignment, strict=True)
        }
        if match_witness(key, predicted, gold) is not None:
            return assignment
    return None


STATES = ("selected_confirmed", "alternative_only", "no_compatible_retained")


def decompose(idx, selected, gold):
    ids = {int(Path(n).stem): j for j, n in enumerate(idx.image_ids)}
    counts = Counter()
    rows = []
    for q in selected["queries"]:
        key = q["key"]
        hits = idx.search(SceneQuery.from_dict(program(key)), limit=10)
        cases = []
        sub = Counter()
        for hit, record in zip(hits, q["hits"], strict=True):
            i = int(Path(hit.image_id).stem)
            same_boxes = all(
                list(hit.boxes[role]) == record["predicted_boxes"][role]
                for role in "abc"
            )
            if i != record["id"] or not same_boxes:
                raise ValueError("Loaded index did not reproduce original witness")
            if not record["positive"]:
                continue
            orig = match_witness(key, hit.boxes, gold[i]) is not None
            if orig != record["confirmed"]:
                raise ValueError("Selected witness audit differs")
            assignment = compatible_slots(
                key, idx._regions[ids[i]], idx.labels, gold[i]
            )
            if orig and assignment is None:
                raise ValueError(
                    "A confirmed selected witness disappeared from the index"
                )
            state = (
                "selected_confirmed"
                if orig
                else "alternative_only"
                if assignment is not None
                else "no_compatible_retained"
            )
            sub[state] += 1
            cases.append(
                {
                    "id": i,
                    "rank": record["rank"],
                    "state": state,
                    "one_compatible_slot_tuple": assignment,
                }
            )
        counts.update(sub)
        rows.append(
            {"key": key, "counts": {k: sub[k] for k in STATES}, "positives": cases}
        )
    if sum(counts.values()) != selected["overall"]["counts"]["positive"]:
        raise ValueError("Inconsistent positive counts")
    return {
        "counts": {k: counts[k] for k in STATES},
        "positive_slots": sum(counts.values()),
        "queries": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True, type=Path)
    p.add_argument("--selected", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--voc", type=Path)
    g.add_argument("--coco-annotations", type=Path)
    args = p.parse_args()
    sel = json.loads(args.selected.read_text())
    if hashlib.sha256(args.index.read_bytes()).hexdigest() != sel["index_sha256"]:
        raise ValueError("Unexpected index")
    positive_ids = {r["id"] for q in sel["queries"] for r in q["hits"] if r["positive"]}
    gold = (
        {
            i: read_regions(args.voc / "Annotations" / f"{i:06}.xml", i)[1]
            for i in positive_ids
        }
        if args.voc
        else coco_regions(args.coco_annotations)
    )
    result = decompose(SceneIndex.load(args.index), sel, gold)
    result.update(
        index_sha256=sel["index_sha256"],
        selected_sha256=hashlib.sha256(args.selected.read_bytes()).hexdigest(),
        policy_sha256=hashlib.sha256(
            DESIGN.with_name("witness-alternatives-design.json").read_bytes()
        ).hexdigest(),
    )
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result["counts"]))


if __name__ == "__main__":
    main()
