"""Rank a fixed expression/photo panel with OWLv2, then evaluate annotated sources."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .relation_external import load_checkpoint
from .witness_audit import iou


def input_rows(panel):
    rows = [(r["image_id"], r["sent_id"], r["text"], r["image"]) for r in panel]
    ids = [r[0] for r in rows]
    if not rows or ids != sorted(set(ids)) or len({r[1] for r in rows}) != len(rows):
        raise ValueError("Expected sorted unique image and sentence IDs")
    for _, _, text, name in rows:
        if not text.strip() or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid text or relative image path")
    return rows


def choose_boxes(logits, proposals, size):
    """OWLv2 predicts boxes on a square canvas padded on the bottom/right."""
    if not np.isfinite(logits).all() or not np.isfinite(proposals).all():
        raise ValueError("Nonfinite model output")
    patches = logits.argmax(axis=0)
    scores = logits[patches, np.arange(len(patches))]
    return scores, normalized_boxes(proposals[patches], size)


def normalized_boxes(proposals, size):
    center, wh = np.split(proposals.astype(float), 2, axis=1)
    corners = np.column_stack((center - wh / 2, center + wh / 2))
    return np.clip(corners * max(size) / np.tile(size, 2), 0, 1)


def evaluate(ids, sent_ids, gold, scores, boxes):
    n = len(ids)
    rows = np.arange(n)
    if scores.shape != (n, n) or boxes.shape != (n, n, 4):
        raise ValueError("Expected complete gallery and region predictions")
    order = np.lexsort((np.broadcast_to(ids, scores.shape), -scores), axis=1)
    rank = order.argsort(axis=1)[rows, rows] + 1
    overlaps = np.array(
        [iou(g, b) for g, b in zip(gold, boxes[rows, rows], strict=True)]
    )
    grounded = overlaps >= 0.5
    draws = np.random.default_rng(2026).integers(n, size=(2000, n))
    metrics = {}
    for k in (1, 5, 10):
        hit = rank <= k
        joint = hit & grounded
        ci = np.quantile(joint[draws].mean(axis=1), [0.025, 0.975])
        metrics[str(k)] = dict(
            source_hits=int(hit.sum()),
            joint_hits=int(joint.sum()),
            joint_recall_ci95=ci.tolist(),
        )
    return dict(
        n=n,
        grounded_given_source=int(grounded.sum()),
        metrics=metrics,
        rows=[
            dict(
                image_id=int(i),
                sent_id=int(s),
                source_rank=int(r),
                source_iou=float(v),
                source_prediction=b.tolist(),
            )
            for i, s, r, v, b in zip(
                ids, sent_ids, rank, overlaps, boxes[rows, rows], strict=True
            )
        ],
    )


def load_owl(model_dir, device):
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    model_dir = load_checkpoint("owlv2", model_dir)
    dtype = torch.float32 if device == "cpu" else torch.float16
    processor = Owlv2Processor.from_pretrained(model_dir, local_files_only=True)
    model = (
        Owlv2ForObjectDetection.from_pretrained(
            model_dir, dtype=dtype, local_files_only=True
        )
        .eval()
        .to(device)
    )
    return model, processor, dtype


def forward(model, processor, dtype, device, image, texts):
    limit = model.config.text_config.max_position_embeddings
    batch = processor(
        text=[list(texts)],
        images=image,
        truncation=True,
        max_length=limit,
        padding="max_length",
        return_tensors="pt",
    ).to(device=device, dtype=dtype)
    pred = model(**batch)
    return pred.logits[0].float().cpu().numpy(), pred.pred_boxes[
        0
    ].float().cpu().numpy()


def run(panel_path, model_dir, device, matrix, output):
    import torch

    panel = json.loads(panel_path.read_text())
    rows = input_rows(panel)
    model, processor, dtype = load_owl(model_dir, device)
    ids, sent_ids, texts, paths = zip(*rows, strict=True)
    scores, boxes = [], []
    limit = model.config.text_config.max_position_embeddings
    lengths = processor.tokenizer(list(texts), truncation=False, verbose=False)[
        "input_ids"
    ]
    with torch.inference_mode():
        for name in paths:
            with Image.open(panel_path.parent / name) as source:
                image = source.convert("RGB")
            logits, proposals = forward(model, processor, dtype, device, image, texts)
            s, b = choose_boxes(logits, proposals, image.size)
            scores.append(s)
            boxes.append(b)
            if len(scores) % 16 == 0:
                print(f"scored {len(scores)}/{len(paths)} images", flush=True)
    score_matrix, box_matrix = np.array(scores).T, np.swapaxes(boxes, 0, 1)
    np.savez_compressed(
        matrix, image_id=ids, sent_id=sent_ids, scores=score_matrix, boxes=box_matrix
    )
    result = evaluate(
        ids, sent_ids, [r["target_box"] for r in panel], score_matrix, box_matrix
    )
    result.update(
        truncated_queries=sum(len(t) > limit for t in lengths),
        token_limit=limit,
        panel_sha256=hashlib.sha256(panel_path.read_bytes()).hexdigest(),
        matrix_sha256=hashlib.sha256(matrix.read_bytes()).hexdigest(),
        device=device,
        dtype=str(dtype),
        torch_version=torch.__version__,
    )
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def fixed_rank(panel, owl_path, encoder_path):
    """Compare the selected source regions under identical whole-image rankings."""
    n = len(panel)
    index = np.arange(n)
    ids, sent_ids, _, _ = zip(*input_rows(panel), strict=True)
    gold = [r["target_box"] for r in panel]
    with np.load(owl_path) as owl, np.load(encoder_path) as enc:
        for name, values in (("image_id", ids), ("sent_id", sent_ids)):
            if not np.array_equal(owl[name], values) or not np.array_equal(
                enc[name + "s"], values
            ):
                raise ValueError("Score identities disagree with the panel")
        scores = enc["whole_scores"]
        rank = (
            np.lexsort((np.broadcast_to(ids, scores.shape), -scores), axis=1).argsort(
                axis=1
            )[index, index]
            + 1
        )
        crops = enc["crop_scores"][index, index]
        chosen = enc["boxes"][index, crops.argmax(axis=1)]
        has_slot = np.isfinite(crops).any(axis=1)
        crop_ok = has_slot & np.array(
            [iou(a, b) >= 0.5 for a, b in zip(chosen, gold, strict=True)]
        )
        owl_ok = np.array(
            [
                iou(a, b) >= 0.5
                for a, b in zip(owl["boxes"][index, index], gold, strict=True)
            ]
        )
    draws = np.random.default_rng(2026).integers(n, size=(2000, n))
    metrics = {}
    for k in (1, 5, 10):
        hit = rank <= k
        diff = (owl_ok & hit).astype(int) - (crop_ok & hit).astype(int)
        metrics[str(k)] = dict(
            source_hits=int(hit.sum()),
            crop_joint_hits=int((hit & crop_ok).sum()),
            owl_joint_hits=int((hit & owl_ok).sum()),
            corrected=int((diff > 0).sum()),
            lost=int((diff < 0).sum()),
            delta_ci95=np.quantile(diff[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        )
    return dict(
        queries=n,
        metrics=metrics,
        encoder_sha256=hashlib.sha256(encoder_path.read_bytes()).hexdigest(),
        owl_sha256=hashlib.sha256(owl_path.read_bytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel", type=Path, default=Path("data/local/frontier/panel.json")
    )
    parser.add_argument(
        "--model", type=Path, default=Path("data/local/relations/models/owlv2")
    )
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="mps")
    parser.add_argument(
        "--matrix", type=Path, default=Path("data/local/frontier/owl.npz")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/results/frontier/owl.json")
    )
    parser.add_argument(
        "--fixed-rank",
        type=Path,
        nargs="+",
        help="Compare other whole-image rankings using saved scores",
    )
    args = parser.parse_args()
    if args.fixed_rank:
        if args.output.name == "owl.json":
            parser.error("--fixed-rank requires its own --output")
        panel = json.loads(args.panel.read_text())
        results = {p.stem: fixed_rank(panel, args.matrix, p) for p in args.fixed_rank}
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        return
    run(args.panel, args.model, args.device, args.matrix, args.output)


if __name__ == "__main__":
    main()
