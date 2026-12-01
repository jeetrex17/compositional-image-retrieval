"""Independent SigLIP2 spatial-moment baseline for the What'sUp reversal gallery.

Method reference and comparison protocol: github.com/mahdims/vl-spatial-moment,
commit 309d1c7903d3fc3f60f21911f88989ffff677b20, dense.py and sketch_storage.py.
"""

import argparse
import json
from math import isqrt
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .relation_external import (
    CHECKPOINTS,
    design,
    evaluate,
    load_checkpoint,
    load_paths,
    read_rgb,
)


def horizontal_moment(patches, head):
    """Apply SigLIP's MAP value/output head to individual positions, then pool by x."""
    _, count, channels = patches.shape
    side = isqrt(count)
    if side * side != count:
        raise ValueError("Expected a square patch grid without prefix tokens")
    attn = head.attention
    bias = attn.in_proj_bias
    values = F.linear(
        patches,
        attn.in_proj_weight[2 * channels :],
        bias[2 * channels :] if bias is not None else None,
    )
    values = attn.out_proj(values)
    joint = values + head.mlp(head.layernorm(values))
    x = torch.linspace(-1, 1, side, device=patches.device).repeat(side)
    return F.normalize((joint.float() * x[None, :, None]).mean(1))


def score_channels(pools, moments, query_text, signed_noun_difference):
    """Equal-weight fusion scales entire score distributions without image labels."""
    native = query_text @ pools.T
    spatial = signed_noun_difference @ moments.T
    fused = native / max(native.std(), 1e-12) + spatial / max(spatial.std(), 1e-12)
    return {"native": native, "moment": spatial, "fused": fused}


def hash_vectors(images, queries):
    """Use the same dataset-independent sign projection for index and queries."""
    plane = np.random.default_rng(2026).standard_normal(
        (images.shape[1], 384), dtype=np.float32
    )
    return tuple(np.packbits(v @ plane > 0, axis=1) for v in (images, queries))


def hamming_scores(image_codes, query_codes):
    counts = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
        axis=1, dtype=np.uint8
    )
    output = []
    for query in query_codes:
        distance = counts[image_codes ^ query].sum(axis=1)
        output.append(1.0 - 2.0 * distance / (8 * image_codes.shape[1]))
    return np.asarray(output, dtype=np.float32)


def _binary_channels(pools, moments, query_text, signed_noun_difference):
    native, tq = hash_vectors(pools, query_text)
    spatial, sq = hash_vectors(moments, signed_noun_difference)
    ns, ss = hamming_scores(native, tq), hamming_scores(spatial, sq)
    fused = ns / max(ns.std(), 1e-12) + ss / max(ss.std(), 1e-12)
    return np.concatenate((native, spatial), axis=1), fused


@torch.inference_mode()
def encode(pairs, nouns, root, checkpoint, device, batch_size):
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(checkpoint)
    model = AutoModel.from_pretrained(checkpoint, dtype=torch.float32).eval().to(device)
    rows = [row for pair in pairs for row in pair]
    paths = load_paths(rows, root)
    pools, moments = [], []
    for start in range(0, len(paths), batch_size):
        images = read_rgb(paths[start : start + batch_size])
        pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(
            device
        )
        out = model.vision_model(pixel_values=pixels)
        pools.append(F.normalize(out.pooler_output.float()).cpu().numpy())
        moments.append(
            horizontal_moment(out.last_hidden_state, model.vision_model.head)
            .cpu()
            .numpy()
        )
    prompts = [r["caption"] for r in rows] + [f"a photo of a {noun}" for noun in nouns]
    embeddings = []
    for start in range(0, len(prompts), batch_size):
        inputs = processor(
            text=prompts[start : start + batch_size],
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        ).to(device)
        embeddings.append(
            F.normalize(model.get_text_features(**inputs).float()).cpu().numpy()
        )
    embeddings = np.concatenate(embeddings)
    word = dict(zip(nouns, embeddings[len(rows) :], strict=True))
    signs = [1 if r["relation"] == "left" else -1 for r in rows]
    signed = np.stack(
        [
            s * (word[r["object"]] - word[r["subject"]])
            for s, r in zip(signs, rows, strict=True)
        ]
    )
    return (
        np.concatenate(pools),
        np.concatenate(moments),
        embeddings[: len(rows)],
        signed,
    )


def _metrics(pairs, scores):
    raw = evaluate(pairs, scores, np.ones_like(scores, dtype=bool))
    return {k: v for k, v in raw.items() if not isinstance(v, list)}


def _author_check(pairs, channels):
    """Replicate original A evaluation with author-published paired margin scaling."""
    selected = [i for i, pair in enumerate(pairs) if pair[0]["subset"] == "A"]
    if not selected:
        return None
    photo = np.asarray([j for i in selected for j in (2 * i, 2 * i + 1)])
    scores = [channels[k][np.ix_(photo, photo)] for k in ("native", "moment")]
    i = np.arange(len(photo))
    scales = [max(np.std(s[i, i] - s[i, i ^ 1]), 1e-12) for s in scores]
    return _metrics(
        [pairs[i] for i in selected], scores[0] / scales[0] + scores[1] / scales[1]
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/local/relations/manifest.jsonl")
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("Choose a fresh output directory")
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    pairs, nouns = design(rows)
    path = load_checkpoint("siglip2", args.checkpoint)
    tensors = encode(
        pairs, nouns, args.manifest.parent, path, args.device, args.batch_size
    )
    scores = score_channels(*tensors)
    codes, scores["binary96"] = _binary_channels(*tensors)
    names = [r["image_id"] for p in pairs for r in p]
    result = {
        "model": CHECKPOINTS["siglip2"],
        "source_commit": "309d1c7903d3fc3f60f21911f88989ffff677b20",
        "device": args.device,
        "dtype": "float32",
        "gallery": len(names),
        "horizontal_index_bytes_per_image": 2 * tensors[0].shape[1] * 4,
        "binary_index_bytes_per_image": int(codes.nbytes // len(codes)),
        "binary_shared_projection_bytes": int(384 * tensors[0].shape[1] * 4),
        "all": {name: _metrics(pairs, s) for name, s in scores.items()},
        "subset_A_authors_pair_scaling": _author_check(pairs, scores),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / "index96.npy", codes, allow_pickle=False)
    with (args.output / "scores.npz").open("xb") as stream:
        np.savez_compressed(stream, image_ids=names, **scores)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
