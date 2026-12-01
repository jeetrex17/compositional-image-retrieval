"""Build paired spatial counterfactuals from segmented CC BY COCO photographs."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from itertools import permutations
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

SIZE = (640, 480)
PREDICATE = {
    "left": "to the left of",
    "right": "to the right of",
    "above": "above",
    "below": "below",
}
INVERSE = {"left": "right", "right": "left", "above": "below", "below": "above"}
# Thin, fractured or diffuse masks are poor cutout assets.
CLASSES = frozenset(
    """person,bicycle,car,motorcycle,bus,truck,boat,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,suitcase,frisbee,skateboard,surfboard,sports ball,bottle,wine glass,cup,bowl,banana,apple,sandwich,orange,broccoli,carrot,pizza,donut,cake,chair,couch,potted plant,tv,laptop,keyboard,cell phone,microwave,oven,toaster,refrigerator,book,clock,vase,teddy bear""".split(
        ","
    )
)


def partition_sources(ids, seed, blocks):
    rng = np.random.default_rng(seed)
    ordered = rng.permutation(sorted(ids)).tolist()
    return [ordered[i::blocks] for i in range(blocks)]


def layout(family, variant, rng):
    """A pair of separated layouts with the same assets and exact one-object motion."""
    axis = (variant % 2) if family == "same_witness" else 0
    ascending = (variant // 2) % 2 == 0
    slots = np.linspace(0.10, 0.90, 5) + rng.uniform(-0.012, 0.012, 5)
    if not ascending:
        slots = 1 - slots
    if family == "same_witness":
        if (variant // 4) % 2 == 0:
            occupied = {"a": 1, "b": 3, "p1": 2, "p2": 0}
            moved, to = "p1", 4
        else:
            occupied = {"a": 0, "b": 3, "p1": 1, "p2": 4}
            moved, to = "a", 2
    elif family == "between":
        if variant % 2 == 0:
            occupied = {"target": 2, "anchor1": 1, "anchor2": 3}
            moved, to = "target", 4
        else:
            occupied = {"target": 2, "anchor1": 0, "anchor2": 4}
            moved, to = "anchor2", 1
    else:
        raise ValueError("Unknown composite family.")
    cross = {k: float(rng.uniform(0.32, 0.68)) for k in occupied}

    def point(k, slot):
        at = float(slots[slot])
        return (at, cross[k]) if axis == 0 else (cross[k], at)

    positive = {k: point(k, slot) for k, slot in occupied.items()}
    return dict(
        axis=axis,
        ascending=ascending,
        moved=moved,
        positive=positive,
        negative={**positive, moved: point(moved, to)},
    )


def take_cutout(path, asset):
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    mask = Image.new("L", rgb.size)
    draw = ImageDraw.Draw(mask)
    for poly in asset["segmentation"]:
        if len(poly) < 6 or len(poly) % 2:
            raise ValueError("Malformed COCO segmentation polygon.")
        draw.polygon(poly, fill=255)
    crop = mask.getbbox()
    if crop is None:
        raise ValueError("Empty COCO segmentation mask.")
    out = rgb.crop(crop).convert("RGBA")
    out.putalpha(mask.crop(crop))
    return out


def eligible(row, images, name):
    if name not in CLASSES or row["image_id"] not in images:
        return False
    if (
        row["iscrowd"]
        or not isinstance(row["segmentation"], list)
        or not row["segmentation"]
    ):
        return False
    _, _, w, h = row["bbox"]
    return min(w, h) >= 28 and row["area"] >= 1400 and row["area"] >= 0.35 * w * h


@dataclass(frozen=True)
class Bank:
    assets: dict
    sources: tuple
    annotated: dict


def make_bank(ids, ann_by_image, classes, images):
    assets = defaultdict(list)
    annotated = {}
    for i in ids:
        rows = ann_by_image[i]
        annotated[i] = {classes[a["category_id"]] for a in rows}
        for a in rows:
            name = classes[a["category_id"]]
            if eligible(a, images, name):
                assets[name].append(a)
    return Bank(dict(assets), tuple(ids), annotated)


def choose_assets(bank, family, rng):
    others = sorted(set(bank.assets) - {"person"})
    repeats = [n for n in others if len({a["image_id"] for a in bank.assets[n]}) >= 2]
    if len(others) < 2 or (family == "between" and not repeats):
        raise ValueError("Source block lacks suitable categories.")
    for _ in range(300):
        if family == "same_witness":
            a, b = rng.choice(others, size=2, replace=False).tolist()
            roles = {"a": a, "b": b, "p1": "person", "p2": "person"}
        else:
            anchor = str(rng.choice(repeats))
            target = str(rng.choice([n for n in others if n != anchor]))
            roles = {"target": target, "anchor1": anchor, "anchor2": anchor}
        selected = {}
        taken = set()
        for role, name in roles.items():
            pool = [a for a in bank.assets.get(name, ()) if a["image_id"] not in taken]
            if not pool:
                break
            obj = pool[int(rng.integers(len(pool)))]
            selected[role] = obj
            taken.add(obj["image_id"])
        if len(selected) != len(roles):
            continue
        bgs = [
            i
            for i in bank.sources
            if i not in taken and bank.annotated[i].isdisjoint(roles.values())
        ]
        if bgs:
            return roles, selected, int(rng.choice(bgs))
    raise ValueError("No independent background and cutouts available in block.")


def query_for(roles, spec, family):
    if family == "between":
        first, second = roles["target"], roles["anchor1"]
        noun = {
            "sheep": "sheep",
            "bus": "buses",
            "surfboard": "surfboards",
            "bench": "benches",
            "knife": "knives",
            "wine glass": "wine glasses",
            "sandwich": "sandwiches",
            "broccoli": "pieces of broccoli",
            "teddy bear": "teddy bears",
            "potted plant": "potted plants",
            "sports ball": "sports balls",
            "couch": "couches",
        }.get(second, second + "s")
        caption = f"The {first} is horizontally between two {noun}."
        query = {
            "objects": roles,
            "relations": [["target", "between", "anchor1", "anchor2"]],
        }
    else:
        direction = (("left", "right") if spec["axis"] == 0 else ("above", "below"))[
            not spec["ascending"]
        ]
        a, b = roles["a"], roles["b"]
        caption = f"The {a} is {PREDICATE[direction]} a person and the {b} is {PREDICATE[INVERSE[direction]]} that same person."
        query = {
            "objects": {"a": a, "p": "person", "b": b},
            "relations": [["a", direction, "p"], ["p", direction, "b"]],
        }
    return caption, query


def transform_asset(path, ann, axis, rng):
    cut = take_cutout(path, ann)
    dims = (0.172, 0.48) if axis == 0 else (0.41, 0.17)
    factor = float(rng.uniform(0.88, 1.0)) * min(
        d * s / m for d, s, m in zip(dims, SIZE, cut.size, strict=True)
    )
    return cut.resize(
        tuple(max(1, round(s * factor)) for s in cut.size), Image.Resampling.LANCZOS
    )


def render(bg, layers, centers):
    canvas = bg.copy()
    boxes = {}
    for key, layer in layers.items():
        x, y = (
            round(v * n - m / 2)
            for v, n, m in zip(centers[key], SIZE, layer.size, strict=True)
        )
        box = (x, y, x + layer.width, y + layer.height)
        if min(x, y) < 0 or box[2] > SIZE[0] or box[3] > SIZE[1]:
            raise ValueError("A placed mask crosses the canvas boundary.")
        canvas.paste(layer, (x, y), layer)
        boxes[key] = box
    return canvas, boxes


def object_rows(roles, records, pos, neg):
    def normalized(box):
        return [v / n for v, n in zip(box, SIZE * 2, strict=True)]

    return [
        dict(
            instance=k,
            label=label,
            source_image_id=records[k]["image_id"],
            annotation_id=records[k]["id"],
            positive_box=normalized(pos[k]),
            negative_box=normalized(neg[k]),
        )
        for k, label in roles.items()
    ]


def save_pair(output, images, paths, seed, idx, spec):
    (pos, pboxes), (neg, nboxes) = images
    original = np.asarray(pos)
    changed = np.any(original != np.asarray(neg), axis=2)
    allowed = np.zeros_like(changed)
    for boxes in (pboxes, nboxes):
        x, y, u, v = boxes[spec["moved"]]
        allowed[y:v, x:u] = True
    if not changed.any() or np.any(changed & ~allowed):
        raise ValueError("Paired edit failed pixel-level support verification.")
    for state, im in (("positive", pos), ("negative", neg)):
        opaque = hashlib.sha256(f"v1/{seed}/{idx}/{state}".encode()).hexdigest()[:24]
        paths[state] = "images/" + opaque + ".png"
        im.save(output / paths[state], compress_level=2)
    return int(changed.sum())


def make_pair(bank, photos, source_dir, out, split, block, idx, seed, family):
    rng = np.random.default_rng(np.random.SeedSequence([seed, idx]))
    spec = layout(family, idx // 2, rng)
    roles, assets, bg = choose_assets(bank, family, rng)
    with Image.open(source_dir / photos[bg]["file_name"]) as photo:
        backdrop = ImageOps.fit(
            photo.convert("RGB"), SIZE, method=Image.Resampling.LANCZOS
        )
    layers = {
        k: transform_asset(
            source_dir / photos[r["image_id"]]["file_name"], r, spec["axis"], rng
        )
        for k, r in assets.items()
    }
    result = [render(backdrop, layers, spec[t]) for t in ("positive", "negative")]
    paths = {}
    changed = save_pair(out, result, paths, seed, idx, spec)
    caption, query = query_for(roles, spec, family)
    return dict(
        pair_id=f"sc-{idx:04d}",
        **paths,
        split=split,
        source_block=block,
        family=family,
        query=query,
        caption=caption,
        moved=spec["moved"],
        changed_pixels=changed,
        background_id=bg,
        objects=object_rows(roles, assets, result[0][1], result[1][1]),
    )


def credit(source, license_row):
    url = source.get("flickr_url", "")
    m = re.search(r"/(\d+)_[^/]+\.[a-z]+$", url, re.I)
    return dict(
        image_id=source["id"],
        filename=source["file_name"],
        license=license_row,
        flickr_url=url,
        flickr_page=("https://www.flickr.com/photo.gne?id=" + m[1] if m else None),
        coco_url=source["coco_url"],
    )


def build(archive, images, output, *, seed=2026, blocks=30, pairs_per_block=10):
    if blocks < 2 or pairs_per_block < 2 or pairs_per_block % 2 or seed < 0:
        raise ValueError(
            "Use two or more blocks and an even positive pair count per block."
        )
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    with ZipFile(archive) as z:
        data = json.loads(z.read("annotations/instances_val2017.json"))
    photos = {i["id"]: i for i in data["images"] if i["license"] == 4}
    for pic in photos.values():
        if (
            Path(pic["file_name"]).name != pic["file_name"]
            or not (images / pic["file_name"]).is_file()
        ):
            raise ValueError(f"Missing or invalid COCO photograph {pic['id']}.")
    classes = {c["id"]: c["name"] for c in data["categories"]}
    ann = defaultdict(list)
    for a in data["annotations"]:
        if a["image_id"] in photos:
            ann[a["image_id"]].append(a)
    partitions = partition_sources(photos, seed, blocks)
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    rows = []
    for n, ids in enumerate(partitions):
        split = "dev" if n < max(1, blocks // 5) else "test"
        bank = make_bank(ids, ann, classes, photos)
        for j in range(pairs_per_block):
            family = "same_witness" if j % 2 == 0 else "between"
            rows.append(
                make_pair(
                    bank,
                    photos,
                    images,
                    output,
                    split,
                    n,
                    n * pairs_per_block + j,
                    seed,
                    family,
                )
            )
    return write_outputs(output, data, photos, rows, seed, blocks)


def write_outputs(output, data, photos, rows, seed, blocks):
    used = {row["background_id"] for row in rows}
    used.update(obj["source_image_id"] for row in rows for obj in row["objects"])
    license_row = next(r for r in data["licenses"] if r["id"] == 4)
    sources = [credit(photos[i], license_row) for i in sorted(used)]
    manifest = output / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    (output / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    summary = dict(
        version=1,
        seed=seed,
        size=list(SIZE),
        pairs=len(rows),
        images=2 * len(rows),
        splits=dict(Counter(r["split"] for r in rows)),
        families=dict(Counter(r["family"] for r in rows)),
        source_blocks=blocks,
        unique_source_photos=len(used),
        source_license=license_row,
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        image_format="Lossless RGB PNG. COCO polygon cutouts on center-cropped photographs. Only one cutout translated; all changed pixels verified within its before/after boxes.",
        source_partition="Seeded permutation of sorted CC BY 2.0 COCO validation source IDs distributed round-robin to disjoint blocks. No source is shared between blocks. A background has no COCO annotation for any queried category.",
        limitations="These are composites assembled from COCO photographs. Layout biases, cutout edges and unannotated incidental objects may affect results. Figure metadata and staged substitutions do not establish generalization to other image sources.",
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _judgment(row, state):
    specs = row["query"]["objects"]
    objects = row["objects"]
    directions = {"left": (0, 1), "right": (0, -1), "above": (1, 1), "below": (1, -1)}
    for assignment in permutations(objects, len(specs)):
        if any(
            obj["label"] != expected
            for obj, expected in zip(assignment, specs.values(), strict=True)
        ):
            continue
        centers = {
            k: (np.asarray(obj[state + "_box"][:2]) + obj[state + "_box"][2:]) / 2
            for k, obj in zip(specs, assignment, strict=True)
        }
        valid = []
        for a, p, b, *other in row["query"]["relations"]:
            if p == "between":
                edges = sorted((centers[b][0], centers[other[0]][0]))
                valid.append(edges[0] < centers[a][0] < edges[1])
            else:
                axis, sign = directions[p]
                valid.append((centers[b][axis] - centers[a][axis]) * sign > 0)
        if all(valid):
            return True
    return False


def _audit_pair(row, annotations, photos, images, output):
    moved = [o for o in row["objects"] if o["positive_box"] != o["negative_box"]]
    if len(moved) != 1 or moved[0]["instance"] != row["moved"]:
        raise ValueError("Expected exactly one moved object.")
    obj = moved[0]
    cut = take_cutout(
        images / photos[obj["source_image_id"]]["file_name"],
        annotations[obj["annotation_id"]],
    )
    mask = np.zeros(SIZE[::-1], dtype=bool)
    states = []
    for state in ("positive", "negative"):
        x, y, u, v = np.rint(np.asarray(obj[state + "_box"]) * (SIZE * 2)).astype(int)
        alpha = cut.resize((u - x, v - y), Image.Resampling.LANCZOS).getchannel("A")
        mask[y:v, x:u] |= np.asarray(alpha) > 0
        with Image.open(output / row[state]) as encoded:
            states.append(np.array(encoded))
    changed = np.any(states[0] != states[1], axis=2)
    if changed.sum() != row["changed_pixels"] or np.any(changed & ~mask):
        raise ValueError(
            f"Image pair contains a change outside its moved mask: {row['pair_id']}"
        )
    if not _judgment(row, "positive") or _judgment(row, "negative"):
        raise ValueError(f"Incorrect geometry label for {row['pair_id']}")


def audit(archive, images, output):
    """Independently verify published labels, source IDs and exact pixel-change masks."""
    with ZipFile(archive) as z:
        data = json.loads(z.read("annotations/instances_val2017.json"))
    photos = {r["id"]: r for r in data["images"]}
    annotations = {r["id"]: r for r in data["annotations"]}
    classes = {c["id"]: c["name"] for c in data["categories"]}
    manifest = output / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    previous = {}
    block_splits = {}
    for row in rows:
        block = row["source_block"]
        if block_splits.setdefault(block, row["split"]) != row["split"]:
            raise ValueError("One source block was assigned to multiple splits.")
        for i in [row["background_id"]] + [
            o["source_image_id"] for o in row["objects"]
        ]:
            if photos[i]["license"] != 4 or previous.setdefault(i, block) != block:
                raise ValueError(
                    "Disallowed asset license or source leakage between blocks."
                )
        for o in row["objects"]:
            ann = annotations[o["annotation_id"]]
            if (
                ann["image_id"] != o["source_image_id"]
                or classes[ann["category_id"]] != o["label"]
            ):
                raise ValueError(
                    "Source category or image disagrees with COCO annotations."
                )
        _audit_pair(row, annotations, photos, images, output)
    return dict(
        pairs_with_correct_labels_and_single_mask_edit=len(rows),
        distinct_source_photos=len(previous),
        distinct_source_blocks=len(block_splits),
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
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
        "--output", type=Path, default=Path("data/local/whole-scenes/composites")
    )
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument(
        "--audit",
        action="store_true",
        help="Verify an existing corpus against source masks, annotations and image pixels",
    )
    a = p.parse_args()
    print(
        json.dumps(
            audit(a.archive, a.images, a.output)
            if a.audit
            else build(a.archive, a.images, a.output, seed=a.seed),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
