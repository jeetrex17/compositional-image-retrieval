"""Evaluate human–object verb changes on matched V-COCO test photo pairs."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .bivlc import clip_pair_scores, pair_results
from .relation_detect import digest


REVISION = "489cc4db74f2f10ab4b134f67da3874afbf245ab"
VCOCO_SHA = "71de9842b5c102b2f972e35362787e7ba00c29dcabc32eedac65c0ec13361a23"
SPLIT_SHA = "53a3d56987caff97125eea0f8a4c768c91f70a27eee146970faf0befaaa2fb23"
# Each verb has one well-defined object role in the query template.
VERBS = {
    "hold": ("obj", "holding"),
    "sit": ("instr", "sitting on"),
    "ride": ("instr", "riding"),
    "look": ("obj", "looking at"),
    "hit": ("instr", "hitting something with"),
    "eat": ("obj", "eating"),
    "jump": ("instr", "jumping with"),
    "lay": ("instr", "lying on"),
    "talk_on_phone": ("instr", "talking on"),
    "carry": ("obj", "carrying"),
    "throw": ("obj", "throwing"),
    "catch": ("obj", "catching"),
    "cut": ("instr", "cutting something with"),
    "work_on_computer": ("instr", "working on"),
    "ski": ("instr", "skiing on"),
    "surf": ("instr", "surfing on"),
    "skateboard": ("instr", "skateboarding on"),
    "drink": ("instr", "drinking from"),
    "kick": ("obj", "kicking"),
    "read": ("obj", "reading"),
    "snowboard": ("instr", "snowboarding on"),
}
SEED = 2026


def ground_truth(actions, instances, allowed):
    names = {c["id"]: c["name"] for c in instances["categories"]}
    annotations = {
        r["id"]: (r["image_id"], names[r["category_id"]])
        for r in instances["annotations"]
        if r["image_id"] in allowed
    }
    roles, active = defaultdict(set), defaultdict(set)
    agents = None
    for action in actions:
        verb = action["action_name"]
        if verb not in VERBS:
            continue
        current = list(zip(action["image_id"], action["ann_id"], strict=True))
        if agents is not None and current != agents:
            raise ValueError("Actions must rate the same agents in official order")
        agents = current
        labels = np.asarray(action["label"])
        matrix = np.asarray(action["role_object_id"]).reshape(
            len(action["role_name"]), -1
        )
        if (
            matrix.shape[1] != len(labels)
            or len(labels) != len(current)
            or not np.array_equal(matrix[0], action["ann_id"])
            or not np.isin(labels, [0, 1]).all()
        ):
            raise ValueError("Invalid V-COCO agent/role rows")
        objects = matrix[action["role_name"].index(VERBS[verb][0])]
        for (img, _), flag, obj in zip(current, labels, objects, strict=True):
            if img not in allowed or not flag:
                continue
            active[img].add(verb)
            if obj:
                obj_img, noun = annotations[int(obj)]
                if obj_img != img:
                    raise ValueError("Object belongs to a different image")
                if noun != "person":
                    roles[noun, verb].add(img)
    return roles, active


def match_pairs(roles, active):
    rng = random.Random(SEED)
    strata = []
    for noun in sorted({n for n, _ in roles}):
        verbs = sorted(v for n, v in roles if n == noun)
        for a, b in combinations(verbs, 2):
            first = sorted(i for i in roles[noun, a] if b not in active[i])
            second = sorted(i for i in roles[noun, b] if a not in active[i])
            if first and second:
                rng.shuffle(first)
                rng.shuffle(second)
                strata.append((noun, a, b, first, second))
    rng.shuffle(strata)
    pairs, used = [], set()
    for _ in range(3):
        for noun, a, b, one, two in strata:
            ia = next((i for i in one if i not in used), None)
            ib = next((i for i in two if i not in used), None)
            if ia is not None and ib is not None:
                used.update((ia, ib))
                pairs.append(
                    {
                        "object": noun,
                        "verbs": [a, b],
                        "images": [ia, ib],
                        "prompts": [
                            f"a person {VERBS[v][1]} the {noun}" for v in (a, b)
                        ],
                    }
                )
                if len(pairs) == 64:
                    return pairs
    return pairs


def crop_box(rows, noun, size):
    selected = [
        max(
            (r for r in rows if r["label"] == name),
            key=lambda r: r["score"],
            default=None,
        )
        for name in ("person", noun)
    ]
    if any(r is None for r in selected):
        return None
    boxes = np.asarray([r["box"] for r in selected])
    if (
        boxes.shape != (2, 4)
        or not np.isfinite(boxes).all()
        or (boxes[:, :2] >= boxes[:, 2:]).any()
    ):
        raise ValueError("Invalid predicted box")
    lower, upper = boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)
    padding = (upper - lower) * 0.1
    coords = np.r_[
        np.maximum(lower - padding, 0), np.minimum(upper + padding, 1)
    ] * np.tile(size, 2)
    return (*map(math.floor, coords[:2]), *map(math.ceil, coords[2:]))


def strict_hits(scores):
    return pair_results(np.asarray([scores], dtype=float))[0].tolist()


def evaluate(plan, detections, directory, clip, blip):
    results = []
    for pair in plan["pairs"]:
        photos, boxes = [], []
        for image_id in pair["images"]:
            name = f"{image_id:012d}.jpg"
            with Image.open(directory / name) as image:
                photos.append(image.convert("RGB"))
                boxes.append(crop_box(detections[name], pair["object"], image.size))
        prompts = pair["prompts"]
        clip_scores = clip_pair_scores(clip, photos, prompts)[0]
        full = np.asarray(
            blip.score_pairs([im for im in photos for _ in prompts], prompts * 2)
        ).reshape(2, 2)
        selected = [i for i, box in enumerate(boxes) if box is not None]
        cropped = full.copy()
        if selected:
            small = [photos[i].crop(boxes[i]) for i in selected]
            cropped[selected] = np.asarray(
                blip.score_pairs(
                    [im for im in small for _ in prompts], prompts * len(small)
                )
            ).reshape(-1, 2)
        results.append(
            dict(
                pair,
                crop_boxes=boxes,
                crop_available=[b is not None for b in boxes],
                tinyclip=clip_scores.tolist(),
                full=full.tolist(),
                crop=cropped.tolist(),
                fused=((full + cropped) / 2).tolist(),
            )
        )
    return results


def summarize(rows):
    if not rows:
        raise ValueError("No eligible matched pairs.")
    metrics = {}
    for key in ("tinyclip", "full", "crop", "fused"):
        hits = np.asarray([strict_hits(r[key]) for r in rows], int)
        metrics[key] = dict(
            zip(
                ("strict_image_to_text", "strict_text_to_image", "group"),
                hits.sum(axis=0).tolist(),
                strict=True,
            )
        )
    diff = np.array(
        [int(strict_hits(r["fused"])[1]) - int(strict_hits(r["full"])[1]) for r in rows]
    )
    rng = np.random.default_rng(SEED)
    replicates = rng.choice(diff, size=(10000, len(rows))).mean(axis=1)
    return dict(
        trials=len(rows),
        crop_available_photos=sum(sum(r["crop_available"]) for r in rows),
        **metrics,
        primary=dict(
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            delta=diff.mean(),
            paired_95=np.quantile(replicates, [0.025, 0.975]).tolist(),
        ),
    )


def prepare(args):
    if digest(args.vcoco) != VCOCO_SHA or digest(args.split) != SPLIT_SHA:
        raise ValueError(
            "Expected the pinned official V-COCO test annotations and split."
        )
    ids = set(map(int, args.split.read_text().split()))
    gallery = {int(p.stem) for p in args.images.glob("*.jpg")}
    with (
        ZipFile(args.coco_zip) as archive,
        archive.open("annotations/instances_val2017.json") as member,
    ):
        instances = json.load(member)
    allowed = ids & gallery
    roles, active = ground_truth(json.loads(args.vcoco.read_text()), instances, allowed)
    pairs = match_pairs(roles, active)
    return dict(
        vcoco_revision=REVISION,
        vcoco_test_images=len(ids),
        coco_gallery_images=len(gallery),
        overlap=len(allowed),
        seed=SEED,
        max_pairs=64,
        max_per_stratum=3,
        pairs=pairs,
        selection="Distinct photos, shared role noun, positive target verb; no annotated agent has the opposing verb in that image.",
        primary="Change in strict text-to-image success from whole BLIP to an equal mean of whole and predicted union-crop BLIP. Missing boxes fall back to full.",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for name in ("vcoco", "split", "coco-zip", "images", "output"):
        prep.add_argument("--" + name, type=Path, required=True)
    score = commands.add_parser("score")
    for name in ("plan", "detections", "images", "tinyclip", "blip", "output"):
        score.add_argument("--" + name, type=Path, required=True)
    score.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Specify a fresh output path.")
    if args.command == "prepare":
        report = prepare(args)
    else:
        from .models import CLIPEncoder, BLIPReranker
        from .bivlc_analysis import tinyclip_path
        from .bivlc_panel import blip_path

        plan = json.loads(args.plan.read_text())
        with args.detections.open() as f:
            rows = [json.loads(line) for line in f]
        det = {r["image_id"]: r["detections"] for r in rows}
        if len(det) != len(rows):
            raise ValueError("Duplicate detector image ID")
        result = evaluate(
            plan,
            det,
            args.images,
            CLIPEncoder(str(tinyclip_path(args.tinyclip)), args.device),
            BLIPReranker(str(blip_path(args.blip)), args.device),
        )
        report = dict(
            plan_sha256=digest(args.plan),
            detections_sha256=digest(args.detections),
            device=args.device,
            summary=summarize(result),
            scores=result,
        )
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
