"""Extract frozen COCO detector boxes for a relationship index, without network access."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile


WEIGHTS_FILENAME = "fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth"
WEIGHTS_URL = "https://download.pytorch.org/models/" + WEIGHTS_FILENAME
WEIGHTS_SHA256 = "fb6a3cc702b1df54c18a44b26708cd083614211062d0c36d2ca7bf9270df3533"


def image_files(root):
    if not root.is_dir():
        raise ValueError(f"Image directory does not exist: {root}")
    paths = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpeg", ".jpg", ".png", ".webp"}
    )
    if not paths:
        raise ValueError(f"No supported images in {root}")
    return paths


def normalize_detections(boxes, ids, scores, categories, size, threshold, limit):
    width, height = size
    if width <= 0 or height <= 0 or not (len(boxes) == len(ids) == len(scores)):
        raise ValueError("Invalid detector output dimensions")
    records = []
    for box, label_id, score in zip(boxes, ids, scores):
        if not 0 <= label_id < len(categories) or len(box) != 4:
            raise ValueError("Unexpected detector label or box")
        if not all(math.isfinite(x) for x in (*box, score)) or not 0 <= score <= 1:
            raise ValueError("Invalid detector score or coordinates")
        label = categories[label_id]
        if score < threshold or label in {"N/A", "__background__"}:
            continue
        xyxy = [
            max(0.0, min(1.0, value / dim))
            for value, dim in zip(box, (width, height) * 2)
        ]
        if xyxy[2] > xyxy[0] and xyxy[3] > xyxy[1]:
            records.append({"label": label, "score": score, "box": xyxy})
    return sorted(records, key=lambda r: -r["score"])[:limit]


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def manifest_digest(root, paths):
    value = hashlib.sha256()
    for path in paths:
        stat = path.stat()
        entry = (path.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns)
        value.update((json.dumps(entry) + "\n").encode("utf8"))
    return value.hexdigest()


@contextmanager
def locked_run(output, settings):
    meta = Path(str(output) + ".meta.json")
    lock = Path(str(output) + ".lock")
    partial = Path(str(output) + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if meta.exists():
            if json.loads(meta.read_text()) != settings:
                raise ValueError(
                    "Output settings or image manifest differ from this run"
                )
        elif partial.exists() or output.exists():
            raise ValueError("Existing output has no matching settings")
        else:
            with tempfile.NamedTemporaryFile(
                dir=output.parent, mode="w", delete=False
            ) as f:
                json.dump(settings, f, sort_keys=True)
                f.write("\n")
            os.replace(f.name, meta)
        yield partial


def completed_rows(stream, ids, partial):
    stream.seek(0)
    count = 0
    while True:
        position = stream.tell()
        line = stream.readline()
        if not line:
            return count
        if not line.endswith(b"\n") and partial:
            stream.seek(position)
            stream.truncate()
            return count
        row = json.loads(line)
        if (
            count >= len(ids)
            or row.get("image_id") != ids[count]
            or not isinstance(row.get("detections"), list)
        ):
            raise ValueError("Existing output does not match the input image order")
        count += 1


def extract(root, paths, output, settings, score_batch, batch_size):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    ids = [p.relative_to(root).as_posix() for p in paths]
    return extract_items(
        paths,
        ids,
        manifest_digest(root, paths),
        output,
        settings,
        score_batch,
        batch_size,
    )


def extract_items(items, ids, manifest, output, settings, score_batch, batch_size):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    run = dict(
        settings, batch_size=batch_size, image_count=len(ids), image_manifest=manifest
    )
    with locked_run(output, run) as partial:
        if output.exists():
            with output.open("rb") as stream:
                if completed_rows(stream, ids, False) != len(ids):
                    raise ValueError("Published result is incomplete")
            return
        with partial.open("a+b") as stream:
            first = completed_rows(stream, ids, True)
            for start in range(first, len(items), batch_size):
                batch = items[start : start + batch_size]
                results = score_batch(batch)
                if len(results) != len(batch):
                    raise ValueError("Detector returned the wrong number of images")
                for offset, detections in enumerate(results):
                    row = {"image_id": ids[start + offset], "detections": detections}
                    stream.write(
                        (json.dumps(row, allow_nan=False) + "\n").encode("utf8")
                    )
                stream.flush()
                if start == first or (start - first) // batch_size % 50 == 0:
                    print(f"{start + len(batch)}/{len(items)} images", flush=True)
            os.fsync(stream.fileno())
        os.link(partial, output)
        partial.unlink()


def load_detector(weights, device):
    import torch
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_fpn,
    )

    spec = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
    if spec.url != WEIGHTS_URL:
        raise RuntimeError("Unexpected torchvision COCO weight specification")
    # The official factory selects FrozenBatchNorm for pretrained models. Point
    # its cache at the verified file so it builds that exact model offline.
    previous = torch.hub.get_dir()
    with tempfile.TemporaryDirectory() as temp:
        cache = Path(temp) / "checkpoints"
        cache.mkdir()
        (cache / WEIGHTS_FILENAME).symlink_to(weights.resolve())
        torch.hub.set_dir(temp)
        try:
            model = fasterrcnn_mobilenet_v3_large_fpn(weights=spec).to(device).eval()
        finally:
            torch.hub.set_dir(previous)
    return model, spec.meta["categories"]


def infer_batch(model, categories, paths, device, threshold, limit):
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor

    images, sizes = [], []
    for path in paths:
        with Image.open(path) as img:
            sizes.append(img.size)
            images.append(to_tensor(img.convert("RGB")).to(device))
    with torch.inference_mode():
        predictions = model(images)
    return [
        normalize_detections(
            pred["boxes"].tolist(),
            pred["labels"].tolist(),
            pred["scores"].tolist(),
            categories,
            size,
            threshold,
            limit,
        )
        for pred, size in zip(predictions, sizes)
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images", type=Path, required=True, help="Recursively scanned image root"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help=f"Official checkpoint: {WEIGHTS_URL}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSONL, one row per relative image path",
    )
    parser.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.20)
    parser.add_argument("--max-detections", type=int, default=24)
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.max_detections <= 0 or not 0 <= args.threshold <= 1:
        parser.error(
            "Require positive batch size and detection cap and threshold in [0,1]"
        )
    paths = image_files(args.images)
    checkpoint_hash = digest(args.weights)
    if checkpoint_hash != WEIGHTS_SHA256:
        parser.error("Weight file SHA-256 does not match the pinned checkpoint")

    import torch
    import torchvision

    model, labels = load_detector(args.weights, args.device)
    settings = dict(
        detector_url=WEIGHTS_URL,
        weights_sha256=checkpoint_hash,
        threshold=args.threshold,
        max_detections=args.max_detections,
        device=args.device,
        cudnn_enabled=bool(torch.backends.cudnn.enabled),
        torch_version=str(torch.__version__),
        torchvision_version=str(torchvision.__version__),
    )

    def score(batch):
        return infer_batch(
            model, labels, batch, args.device, args.threshold, args.max_detections
        )

    extract(args.images, paths, args.output, settings, score, args.batch_size)


if __name__ == "__main__":
    main()
