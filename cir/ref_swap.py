"""Same-image, same-category human referring-expression pairs."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from math import ceil, floor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from .witness_audit import iou as overlap


def digest(value):
    return sha256(("refswap1:" + value).encode("ascii")).digest()


def choose(records, excluded, limit=128):
    images = defaultdict(list)
    for row in records:
        if row["image_id"] not in excluded:
            images[row["image_id"]].append(row)

    def compatible(a, b):
        return (
            a["ref_id"] != b["ref_id"]
            and a["category"] == b["category"]
            and overlap(a["target_box"], b["target_box"]) < 0.50
            and " ".join(a["text"].casefold().split())
            != " ".join(b["text"].casefold().split())
        )

    pairs = []
    for image in sorted(images, key=lambda i: digest(f"image:{i}")):
        candidates = (
            (a, b)
            for a, b in combinations(
                sorted(images[image], key=lambda r: r["sent_id"]), 2
            )
            if compatible(a, b)
        )
        pair = min(
            candidates,
            key=lambda ab: digest(f"pair:{ab[0]['sent_id']}:{ab[1]['sent_id']}"),
            default=None,
        )
        if pair is not None:
            pairs.append(pair)
        if len(pairs) == limit:
            break
    return sorted(pairs, key=lambda ab: ab[0]["image_id"])


def crop_coords(box, size):
    w, h = size
    x, y, r, b = np.clip(box, 0, 1)
    return floor(x * w), floor(y * h), ceil(r * w), ceil(b * h)


def assess(targets, boxes, detected_scores, gold_scores):
    matrix = np.asarray([[overlap(t, b) for b in boxes] for t in targets])
    wins = np.argmax(detected_scores, axis=1).tolist() if len(boxes) else [-1, -1]
    ok = [bool(i >= 0 and matrix[q, i] >= 0.50) for q, i in enumerate(wins)]
    feasible = [np.flatnonzero(row >= 0.50) for row in matrix]
    available = any(a != b for a in feasible[0] for b in feasible[1])
    s = np.asarray(gold_scores, dtype=float)
    pref = [s[0, 0] - s[0, 1], s[1, 1] - s[1, 0]]
    return {
        "winning_slots": wins,
        "correct": ok,
        "both_grounded": all(ok) and wins[0] != wins[1],
        "individual": sum(ok) / 2,
        "available": available,
        "gold_preference": np.sign(pref).astype(int).tolist(),
        "gold_both": bool(min(pref) > 0),
        "gold_assignment": int(np.sign(sum(pref))),
    }


def interval(values):
    values = np.asarray(values, float)
    ix = np.random.default_rng(2026).integers(len(values), size=(2000, len(values)))
    ci = np.quantile(values[ix].mean(axis=1), [0.025, 0.975])
    return {"rate": float(values.mean()), "ci95": ci.tolist()}


def summarize(rows):
    result = {
        k: interval([r[k] for r in rows])
        for k in ("both_grounded", "individual", "available", "gold_both")
    }
    for key in ("gold_assignment", "gold_preference"):
        values = np.array([r[key] for r in rows]).reshape(-1)
        result[key] = {
            "wins": int(sum(values > 0)),
            "ties": int(sum(values == 0)),
            "losses": int(sum(values < 0)),
        }
    return result


def candidate_view(image, coords, context):
    if not context:
        return image.crop(coords)
    marked = image.copy()
    ImageDraw.Draw(marked).ellipse(
        coords, outline=(255, 0, 0), width=max(2, round(0.0125 * min(image.size)))
    )
    marked.thumbnail((384, 384), Image.Resampling.LANCZOS)
    return marked


def prepare_crops(pairs, index, image_root, crop_root, context=False):
    crop_root.mkdir(exist_ok=True, parents=True)
    with np.load(index) as packed:
        selected = {
            int(Path(str(name)).stem): i for i, name in enumerate(packed["image_ids"])
        }
        regions = packed["regions"]
    tasks = []
    for a, b in pairs:
        photo = a["image_id"]
        slots = regions[selected[photo]]
        if np.any(slots[(slots[:, 0] > 0), 1] == 0):
            raise ValueError("Unexpected zero confidence among live slots")
        boxes = (slots[slots[:, 0] > 0, 2:].astype(float) / 255).tolist()
        targets = [a["target_box"], b["target_box"]]
        paths = []
        with Image.open(image_root / f"{photo:012d}.jpg") as opened:
            image = opened.convert("RGB")
            for i, box in enumerate(targets + boxes):
                path = crop_root / f"{photo:012d}-{i:02d}.png"
                coords = crop_coords(box, image.size)
                if coords[2] <= coords[0] or coords[3] <= coords[1]:
                    raise ValueError("Empty crop")
                candidate_view(image, coords, context).save(path)
                paths.append(path)
        tasks.append(
            {
                "paths": paths,
                "texts": [a["text"], b["text"]],
                "targets": targets,
                "boxes": boxes,
                "image_id": photo,
                "sent_ids": [a["sent_id"], b["sent_id"]],
                "ref_ids": [a["ref_id"], b["ref_id"]],
            }
        )
    return tasks


def score(tasks, model, device, batch):
    from .relation_external import encode_siglip, load_checkpoint, read_rgb

    paths = [p for t in tasks for p in t["paths"]]
    texts = [s for t in tasks for s in t["texts"]]
    if model == "siglip2":
        checkpoint = load_checkpoint(model, Path("data/local/relations/models/siglip2"))
        return encode_siglip(paths, texts, checkpoint, device, batch)
    from .models import CLIPEncoder

    clip = CLIPEncoder("data/local/tinyclip", device)

    def normalized(parts):
        matrix = np.concatenate(parts)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    img = normalized(
        [
            clip.encode_images(read_rgb(paths[i : i + batch]))
            for i in range(0, len(paths), batch)
        ]
    )
    txt = normalized(
        [clip.encode_texts(texts[i : i + batch]) for i in range(0, len(texts), batch)]
    )
    return txt @ img.T


def evaluate_scores(tasks, scores):
    offset, rows = 0, []
    for q, t in enumerate(tasks):
        n = len(t["paths"])
        m = scores[2 * q : 2 * q + 2, offset : offset + n]
        if m.shape != (2, n) or not np.isfinite(m).all():
            raise ValueError("Missing or nonfinite region score")
        offset += n
        rows.append(
            {
                **{k: t[k] for k in ("image_id", "sent_ids", "ref_ids")},
                **assess(t["targets"], t["boxes"], m[:, 2:], m[:, :2]),
                "box_scores": m[:, 2:].tolist(),
                "gold_scores": m[:, :2].tolist(),
            }
        )
    if scores.shape != (2 * len(tasks), offset):
        raise ValueError("Unexpected score matrix shape")
    return rows


def write(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("select", "siglip2", "tinyclip", "compare"))
    p.add_argument("--root", type=Path, default=Path("data/local/frontier"))
    p.add_argument("--out", type=Path, default=Path("reports/results/frontier"))
    p.add_argument("--device", default="mps")
    p.add_argument("--context", action="store_true")
    p.add_argument(
        "--image-zip",
        type=Path,
        help="Original COCO train2017 ZIP, for the select action",
    )
    p.add_argument("--batch-size", type=int, default=12)
    args = p.parse_args()
    root, out = args.root, args.out
    if args.action == "select":
        panel = json.loads((root / "panel.json").read_text())
        pairs = choose(
            json.loads((root / "eligible.json").read_text()),
            {x["image_id"] for x in panel},
        )
        if not pairs:
            raise ValueError("No disjoint qualifying pairs")
        write(root / "swap-panel.json", pairs)
        if args.image_zip:
            images = root / "images"
            images.mkdir(exist_ok=True)
            checks = {}
            with ZipFile(args.image_zip) as archive:
                for a, _ in pairs:
                    i = int(a["image_id"])
                    filename = f"{i:012d}.jpg"
                    pixels = archive.read("train2017/" + filename)
                    dest = images / filename
                    if dest.exists() and dest.read_bytes() != pixels:
                        raise ValueError("Conflicting COCO image")
                    if not dest.exists():
                        dest.write_bytes(pixels)
                    checks[str(i)] = sha256(pixels).hexdigest()
            write(out / "swap-pixels.json", checks)
        write(
            out / "swap-panel.json",
            {
                "pairs": [
                    [[x[k] for k in ("image_id", "ref_id", "sent_id")] for x in ab]
                    for ab in pairs
                ],
                "private_sha256": sha256(
                    (root / "swap-panel.json").read_bytes()
                ).hexdigest(),
            },
        )
    elif args.action == "compare":
        loaded = [
            json.loads((out / f"swap-{model}.json").read_text())["rows"]
            for model in ("siglip2", "tinyclip")
        ]
        a, b = loaded
        if [(r["image_id"], r["sent_ids"]) for r in a] != [
            (r["image_id"], r["sent_ids"]) for r in b
        ]:
            raise ValueError("Mismatched paired panels")
        write(
            out / "swap-comparison.json",
            {
                k: interval(
                    [float(x[k]) - float(y[k]) for x, y in zip(a, b, strict=True)]
                )
                for k in ("both_grounded", "individual", "gold_both")
            },
        )
    else:
        pairs = json.loads((root / "swap-panel.json").read_text())
        tasks = prepare_crops(
            pairs,
            Path("data/local/whole-scenes/expanded.npz"),
            root / "images",
            root / ("swap-context" if args.context else "swap-crops"),
            args.context,
        )
        scores = score(tasks, args.action, args.device, args.batch_size)
        rows = evaluate_scores(tasks, scores)
        report = {
            "model": args.action,
            "images": len(rows),
            "summary": summarize(rows),
            "rows": rows,
            "panel_sha256": sha256((root / "swap-panel.json").read_bytes()).hexdigest(),
            "policy_sha256": sha256(
                (out / "swap-protocol.json").read_bytes()
            ).hexdigest(),
        }
        suffix = "-context" if args.context else ""
        if args.context:
            report["context_policy_sha256"] = sha256(
                (out / "swap-context-policy.json").read_bytes()
            ).hexdigest()
            baseline = json.loads((out / f"swap-{args.action}.json").read_text())
            if baseline["panel_sha256"] != report["panel_sha256"]:
                raise ValueError("Context comparison panel differs")
            report["context_minus_crop"] = {
                k: interval(
                    [
                        float(x[k]) - float(y[k])
                        for x, y in zip(rows, baseline["rows"], strict=True)
                    ]
                )
                for k in ("both_grounded", "gold_both", "individual")
            }
        write(out / f"swap-{args.action}{suffix}.json", report)
        print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
