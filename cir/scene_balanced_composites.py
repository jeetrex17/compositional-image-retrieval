"""Build semantic twins with identical foreground geometry and opposite correct states."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

from .scene_composites import (
    PREDICATE,
    SIZE,
    _judgment,
    audit,
    make_bank,
    object_rows,
    partition_sources,
    query_for,
    render,
    save_pair,
    take_cutout,
    write_outputs,
)

DIRECTIONS = {(-1, 0): "left", (1, 0): "right", (0, -1): "above", (0, 1): "below"}


def choose(bank, family, rng):
    others = sorted(set(bank.assets) - {"person"})
    repeated = [n for n in others if len({a["image_id"] for a in bank.assets[n]}) >= 2]
    for _ in range(600):
        if family == "same_witness":
            a, b, c = rng.choice(others, size=3, replace=False).tolist()
            names = dict(a=a, b=b, c=c, p1="person", p2="person")
        else:
            a, b = rng.choice(repeated, size=2, replace=False).tolist()
            t = str(rng.choice([n for n in others if n not in (a, b)]))
            names = dict(target=t, a1=a, a2=a, b1=b, b2=b)
        assets = {}
        used = set()
        for k, n in names.items():
            pool = [r for r in bank.assets.get(n, ()) if r["image_id"] not in used]
            if not pool:
                break
            r = pool[int(rng.integers(len(pool)))]
            assets[k] = r
            used.add(r["image_id"])
        if len(assets) != len(names):
            continue
        choices = [
            i
            for i in bank.sources
            if i not in used and bank.annotated[i].isdisjoint(names.values())
        ]
        if len(choices) >= 2:
            return names, assets, rng.choice(choices, size=2, replace=False).tolist()
    raise ValueError("Could not build two opposite queries from this source block.")


def transform(point, x_sign, y_sign, swap):
    x, y = point
    if x_sign < 0:
        x = 1 - x
    if y_sign < 0:
        y = 1 - y
    return (y, x) if swap else (x, y)


def queries(names, family, signs, swap):
    if family == "between":
        label = names["target"]
        return [
            query_for(
                {"target": label, "anchor1": names[k], "anchor2": names[k]},
                {},
                "between",
            )
            for k in ("a1", "b1")
        ]

    def direction(x, y):
        v = (x * signs[0], y * signs[1])
        return DIRECTIONS[v[::-1] if swap else v]

    av = direction(0, -1)
    out = []
    for key, bv in (("b", direction(1, 0)), ("c", direction(-1, 0))):
        n, m = names[key], names["a"]
        caption = f"The {n} is {PREDICATE[bv]} a person and the {m} is {PREDICATE[av]} that same person."
        out.append(
            (
                caption,
                dict(
                    objects={key: n, "p": "person", "a": m},
                    relations=[[key, bv, "p"], ["a", av, "p"]],
                ),
            )
        )
    return out


def arrangement(family, counter, rng):
    if family == "same_witness":
        # Only p1 satisfies the a/p vertical condition in both states. p2
        # satisfies each alternate horizontal requirement without satisfying a/p.
        moved = "p1"
        positions = dict(
            p1=(0.14, 0.77),
            p2=(0.50, 0.16),
            a=(0.48, 0.46),
            b=(0.72, 0.33),
            c=(0.28, 0.33),
        )
        alternative = (0.86, 0.77)
    else:
        moved = "target"
        positions = dict(
            target=(0.31, 0.50),
            a1=(0.11, 0.46),
            a2=(0.48, 0.23),
            b1=(0.55, 0.77),
            b2=(0.90, 0.48),
        )
        alternative = (0.73, 0.50)
    jitter = {k: rng.uniform(-0.015, 0.015, 2) for k in positions}
    sx, sy = rng.choice([-1, 1], size=2).tolist()
    swap = family == "same_witness" and counter % 2 == 1
    states = []
    for pos in (positions, {**positions, moved: alternative}):
        states.append(
            {
                k: transform(np.asarray(v) + jitter[k], sx, sy, swap)
                for k, v in pos.items()
            }
        )
    return states, moved, (sx, sy), swap


def layers_for(assets, images, photos, swap, rng):
    layers = {}
    for k, obj in assets.items():
        p = images / photos[obj["image_id"]]["file_name"]
        cut = take_cutout(p, obj)
        limits = (0.21, 0.15) if swap else (0.16, 0.26)
        scale = float(rng.uniform(0.9, 1.0)) * min(
            n * frac / v for n, frac, v in zip(SIZE, limits, cut.size, strict=True)
        )
        size = tuple(max(1, round(v * scale)) for v in cut.size)
        layers[k] = cut.resize(size, Image.Resampling.LANCZOS)
    return layers


def backdrop_for(path, objects):
    """Use a low-clutter photographic crop; keep its source coordinates for audit."""
    with Image.open(path) as im:
        photo = im.convert("RGB")
    w, h = photo.size
    size = min(w, h * 4 / 3)
    proposals = []
    for frac in (0.48, 0.66, 0.84):
        ww, hh = max(2, round(size * frac)), max(2, round(size * frac * 0.75))
        for x in np.linspace(0, w - ww, 4).round().astype(int):
            for y in np.linspace(0, h - hh, 4).round().astype(int):
                # Minimize annotated object intrusion; prefer larger contiguous backdrop.
                overlap = sum(
                    max(0, min(x + ww, bx + bw) - max(x, bx))
                    * max(0, min(y + hh, by + bh) - max(y, by))
                    for bx, by, bw, bh in (obj["bbox"] for obj in objects)
                )
                proposals.append(
                    (
                        (overlap / (ww * hh), -ww * hh, int(x), int(y)),
                        (int(x), int(y), int(x + ww), int(y + hh)),
                    )
                )
    bounds = min(proposals)[1]
    return ImageOps.fit(
        photo.crop(bounds), SIZE, method=Image.Resampling.LANCZOS
    ), bounds


def twin_rows(
    bank, photos, annotations, source_dir, out, seed, n, index, split, family
):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2, index]))
    names, assets, backgrounds = choose(bank, family, rng)
    states, moved, signs, swap = arrangement(family, index // 2, rng)
    layers = layers_for(assets, source_dir, photos, swap, rng)
    questions = queries(names, family, signs, swap)
    template = hashlib.sha256(f"balanced-twin/{seed}/{index}".encode()).hexdigest()[:20]
    rows = []
    for twin, (bg, (caption, query)) in enumerate(
        zip(backgrounds, questions, strict=True)
    ):
        backdrop, bounds = backdrop_for(
            source_dir / photos[bg]["file_name"], annotations[bg]
        )
        rendered = [render(backdrop, layers, centers) for centers in states]
        pos, neg = rendered[twin], rendered[1 - twin]
        paths = {}
        changed = save_pair(
            out,
            [pos, neg],
            paths,
            f"balanced/{seed}",
            index * 2 + twin,
            {"moved": moved},
        )
        rows.append(
            dict(
                pair_id=f"cb-{index * 2 + twin:04d}",
                twin_id=template,
                **paths,
                split=split,
                source_block=n,
                family=family,
                query=query,
                caption=caption,
                moved=moved,
                changed_pixels=changed,
                background_id=bg,
                background_crop_xyxy=bounds,
                objects=object_rows(names, assets, pos[1], neg[1]),
            )
        )
    return rows


def build_balanced(archive, images, output, *, seed=2026, blocks=30, twins_per_block=5):
    if blocks < 2 or twins_per_block < 2 or seed < 0:
        raise ValueError(
            "Supply two or more blocks and twins per block; choose a nonnegative seed."
        )
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    with ZipFile(archive) as z:
        data = json.loads(z.read("annotations/instances_val2017.json"))
    photos = {i["id"]: i for i in data["images"] if i["license"] == 4}
    for row in photos.values():
        name = row["file_name"]
        if Path(name).name != name or not (images / name).is_file():
            raise ValueError(f"Missing or invalid COCO source ID {row['id']}")
    classes = {c["id"]: c["name"] for c in data["categories"]}
    annotations = defaultdict(list)
    for a in data["annotations"]:
        if a["image_id"] in photos:
            annotations[a["image_id"]].append(a)
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    rows = []
    for block, ids in enumerate(partition_sources(photos, seed, blocks)):
        split = "dev" if block < max(1, blocks // 5) else "test"
        bank = make_bank(ids, annotations, classes, photos)
        for j in range(twins_per_block):
            i = block * twins_per_block + j
            family = "same_witness" if i % 2 == 0 else "between"
            rows.extend(
                twin_rows(
                    bank,
                    photos,
                    annotations,
                    images,
                    output,
                    seed,
                    block,
                    i,
                    split,
                    family,
                )
            )
    summary = write_outputs(output, data, photos, rows, seed, blocks)
    report = {
        **summary,
        "version": 2,
        "semantic_twins": len(rows) // 2,
        "image_format": "Lossless RGB PNG. Segmented photographic cutouts on two distinct low-clutter photographic crops per twin. Within each pair a single cutout is translated.",
        "design": "After a foreground-centroid shortcut was discovered in v1, v2 was fixed before v2 model scoring. Every twin uses the same five foreground assets, exact sizes and positions in both movement states. Each asks a different query, with the opposite state correct. Backgrounds are sampled once without replacement and held fixed within each pair.",
        "uncertainty": "Twins remain in the same disjoint source block. Resample entire source blocks.",
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def centrality(row, state, weighted):
    boxes = np.asarray([o[state + "_box"] for o in row["objects"]])
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1) if weighted else None
    centroid = np.average(centers, axis=0, weights=area)
    return -float(np.linalg.norm(centroid - 0.5))


def balanced_audit(archive, images, output):
    checked = audit(archive, images, output)
    rows = [
        json.loads(line)
        for line in (output / "manifest.jsonl").read_text().splitlines()
    ]
    twins = defaultdict(list)
    for row in rows:
        twins[row["twin_id"]].append(row)
    for group in twins.values():
        if len(group) != 2:
            raise ValueError("Incomplete semantic twin.")
        a, b = group
        if (
            a["source_block"] != b["source_block"]
            or a["split"] != b["split"]
            or a["caption"] == b["caption"]
            or a["background_id"] == b["background_id"]
        ):
            raise ValueError("Invalid twin split, pairing or semantic difference.")
        for x, y in zip(a["objects"], b["objects"], strict=True):
            if (
                x["annotation_id"] != y["annotation_id"]
                or x["label"] != y["label"]
                or x["positive_box"] != y["negative_box"]
                or x["negative_box"] != y["positive_box"]
            ):
                raise ValueError(
                    "Foreground assets and geometry do not counterbalance."
                )
        if a["family"] == "same_witness":
            for r in (a, b):
                for c in r["query"]["relations"]:
                    if not _judgment(
                        {**r, "query": {**r["query"], "relations": [c]}}, "negative"
                    ):
                        raise ValueError(
                            "Negative is missing an independent predicate witness."
                        )

    def get_score(weighted):
        delta = np.array(
            [
                centrality(r, "positive", weighted)
                - centrality(r, "negative", weighted)
                for r in rows
            ]
        )
        return float(np.mean((np.sign(delta) + 1) / 2))

    return dict(
        **checked,
        verified_twins=len(twins),
        verified_pairs=len(rows),
        centroid_accuracy_ties_half=get_score(False),
        area_weighted_centroid_accuracy_ties_half=get_score(True),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--archive",
        type=Path,
        default=Path("data/local/coco/downloads/annotations_trainval2017.zip"),
    )
    p.add_argument("--images", type=Path, default=Path("data/local/coco/val2017"))
    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/local/whole-scenes/composites-balanced"),
    )
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    report = (
        balanced_audit(args.archive, args.images, args.output)
        if args.audit
        else build_balanced(args.archive, args.images, args.output, seed=args.seed)
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
