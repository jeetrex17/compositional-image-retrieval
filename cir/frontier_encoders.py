"""Score human referring expressions against full images and every retained object crop."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from PIL import Image

from .models import CLIPEncoder
from .relation_external import CHECKPOINTS, encode_siglip, load_checkpoint, read_rgb
from .scene_transfer_dense import file_hash

TINY_WEIGHTS = "9339ee3d736344d0ddcaa6c03edc9f89688f08caaea5401220885233da726fcc"
POLICY = Path("reports/results/frontier/encoder-policy.json")


def read_panel(path):
    rows = json.loads(path.read_text())
    ids = [r["image_id"] for r in rows]
    if not ids or ids != sorted(set(ids)) or any(type(i) is not int for i in ids):
        raise ValueError("Expected unique, ordered numeric image IDs")
    if len({r["sent_id"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct expressions")
    for row in rows:
        image = (path.parent / row["image"]).resolve()
        if not image.is_relative_to(path.parent.resolve()) or not row["text"].strip():
            raise ValueError("Invalid panel image or text")
    return rows


def pixel_bounds(coords, size):
    scaled = coords.astype(np.float64) * np.tile(size, 2) / 255
    return tuple(
        np.concatenate((np.floor(scaled[:2]), np.ceil(scaled[2:]))).astype(int)
    )


def stage_images(rows, root, slots, directory):
    paths, positions = [], []
    for i, row in enumerate(rows):
        path = root / row["image"]
        paths.append(path)
        positions.append((i, -1))
        with Image.open(path) as original:
            rgb = original.convert("RGB")
        for slot_id, slot in enumerate(slots[i]):
            if slot[0] and slot[1]:
                target = directory / f"crop-{i}-{slot_id}.png"
                rgb.crop(pixel_bounds(slot[2:], rgb.size)).save(
                    target, compress_level=1
                )
                paths.append(target)
                positions.append((i, slot_id))
    return paths, positions


def score_layout(matrix, positions, count):
    if matrix.shape != (count, len(positions)) or not np.isfinite(matrix).all():
        raise ValueError("Invalid model output")
    whole = np.zeros((count, count), dtype=np.float32)
    crops = np.full((count, count, 16), -np.inf, dtype=np.float32)
    for col, (image, slot) in enumerate(positions):
        if slot == -1:
            whole[:, image] = matrix[:, col]
        else:
            crops[:, image, slot] = matrix[:, col]
    return whole, crops


def tiny_scores(paths, texts, model, device, batch):
    encoder = CLIPEncoder(str(model), device)

    def unit_batches(items, encode):
        out = np.concatenate(
            [encode(items[i : i + batch]) for i in range(0, len(items), batch)]
        )
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    tv = unit_batches(texts, encoder.encode_texts)
    iv = unit_batches(paths, lambda group: encoder.encode_images(read_rgb(group)))
    return tv @ iv.T


def panel_slots(index, rows):
    with np.load(index, allow_pickle=False) as data:
        mapping = {int(Path(name).stem): j for j, name in enumerate(data["image_ids"])}
        slots = data["regions"][[mapping[row["image_id"]] for row in rows]]
    if slots.dtype != np.uint8 or slots.shape != (len(rows), 16, 6):
        raise ValueError("Expected packed 16-slot detector outputs")
    return slots


def run(args):
    start = monotonic()
    rows = read_panel(args.panel)
    slots = panel_slots(args.index, rows)
    if args.encoder == "siglip2":
        load_checkpoint("siglip2", args.model)
        weights = CHECKPOINTS["siglip2"][2]
    else:
        weights = file_hash(args.model / "model.safetensors")
        if weights != TINY_WEIGHTS:
            raise ValueError("Unexpected TinyCLIP weights")
    with TemporaryDirectory(prefix="refcoco-crops-") as tmp:
        paths, positions = stage_images(rows, args.panel.parent, slots, Path(tmp))
        print(
            f"Encoding {len(rows)} queries and {len(paths)} images or crops", flush=True
        )
        forward = encode_siglip if args.encoder == "siglip2" else tiny_scores
        matrix = forward(paths, [r["text"] for r in rows], args.model, args.device, 8)
    whole, crops = score_layout(matrix, positions, len(rows))
    with args.out.open("xb") as f:
        np.savez_compressed(
            f,
            whole_scores=whole,
            crop_scores=crops,
            slots=slots,
            boxes=slots[:, :, 2:].astype(np.float64) / 255,
            confidences=slots[:, :, 1].astype(np.float64) / 255,
            image_ids=[r["image_id"] for r in rows],
            sent_ids=[r["sent_id"] for r in rows],
        )
    record = dict(
        model=args.encoder,
        weights_sha256=weights,
        device=args.device,
        batch=8,
        versions={k: version(k) for k in ("torch", "transformers", "numpy", "pillow")},
        auxiliary_sha256={
            p.name: file_hash(p)
            for p in sorted(args.model.iterdir())
            if p.suffix in {".json", ".model", ".txt"}
        },
        policy_sha256=file_hash(POLICY),
        panel_sha256=file_hash(args.panel),
        index_sha256=file_hash(args.index),
        result_sha256=file_hash(args.out),
        jpeg_sha256={
            str(r["image_id"]): file_hash(args.panel.parent / r["image"]) for r in rows
        },
        gallery=len(rows),
        crops=len(positions) - len(rows),
        elapsed_seconds=monotonic() - start,
    )
    args.report.write_text(json.dumps(record, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder", choices=("tinyclip", "siglip2"), required=True)
    for name in ("model", "panel", "index", "out", "report"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="mps")
    args = p.parse_args()
    if args.out.exists() or args.report.exists():
        p.error("Choose fresh output files")
    run(args)


if __name__ == "__main__":
    main()
