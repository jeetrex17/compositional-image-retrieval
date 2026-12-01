"""Evaluate frozen open-vocabulary grounding against global retrieval on What'sUp."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

CHECKPOINTS = {
    "owlv2": (
        "google/owlv2-base-patch16-ensemble",
        "cfd3195ba4ea9592eec887ded089f4c08eff231d",
        "e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7",
    ),
    "siglip2": (
        "google/siglip2-base-patch16-224",
        "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
        "612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b",
    ),
}
PROCESSOR_DIGESTS = {
    "owlv2": "34692043e236b5d0cd600d7a1008a5f2df68eb4da3725c5092990c83ecac9ace",
    "siglip2": "99eb8668583d011314d5f7a10f3f84f84d1df722b72c515c95369faf02c7b9ac",
}
MIN_CONFIDENCE = 0.1


def design(rows):
    """Freeze a gallery of complete left/right groups and one shared vocabulary."""
    groups = {}
    ids = set()
    for row in rows:
        if row["relation"] not in {"left", "right"}:
            continue
        path = Path(row["path"])
        if path.is_absolute() or ".." in path.parts or row["image_id"] in ids:
            raise ValueError("Duplicate image or invalid relative path")
        ids.add(row["image_id"])
        group = groups.setdefault(row["group"], {})
        if row["relation"] in group:
            raise ValueError("Duplicate side in a reversal group")
        group[row["relation"]] = row
    if not groups or any(set(g) != {"left", "right"} for g in groups.values()):
        raise ValueError("Each reversal group requires both directions")
    pairs = [(groups[k]["left"], groups[k]["right"]) for k in sorted(groups)]
    identities = [(a["subject"], a["object"]) for a, b in pairs]
    if len(set(identities)) != len(pairs) or any(
        (b["subject"], b["object"]) != nouns
        for (_, b), nouns in zip(pairs, identities, strict=True)
    ):
        raise ValueError("Expected one consistent, unique ordered noun pair per group")
    return pairs, sorted({noun for nouns in identities for noun in nouns})


def geometry(boxes, subject, obj):
    """Compute signed directional scores from top-noun center and confidence."""
    sx, sc = boxes[:, subject, :].T
    ox, oc = boxes[:, obj, :].T
    valid = (sc >= MIN_CONFIDENCE) & (oc >= MIN_CONFIDENCE)
    delta = ox - sx
    values = np.sqrt(sc * oc) * valid
    return np.stack(
        (np.maximum(delta, 0) * values, np.maximum(-delta, 0) * values), axis=1
    ), valid


def evaluate(pairs, scores, evidence, *, positive_gallery_scores=False):
    """Rows are queries, columns are photos in the fixed group/side order."""
    n = len(pairs) * 2
    if (
        scores.shape != (n, n)
        or evidence.shape != scores.shape
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid score or evidence matrix")
    indices = np.arange(n)
    paired = scores[indices, indices] > scores[indices, indices ^ 1]
    complete = (
        (evidence[indices, indices] & evidence[indices, indices ^ 1])
        .reshape(-1, 2)
        .all(axis=1)
    )
    strict = paired.reshape(-1, 2).all(axis=1) & complete
    image_ids = np.array([row["image_id"] for pair in pairs for row in pair])
    # Use opaque IDs for score ties; group ordering would otherwise leak the target.
    tie_order = np.argsort(image_ids)
    order = tie_order[np.argsort(-scores[:, tie_order], axis=1, kind="stable")]
    ranks = np.argmax(order == indices[:, None], axis=1) + 1
    supported = evidence[indices, indices]
    if positive_gallery_scores:
        supported = supported & (scores[indices, indices] > 0)
    return {
        "groups": len(pairs),
        "strict_correct": int(strict.sum()),
        "strict_accuracy": float(strict.mean()),
        "complete_pairs": int(complete.sum()),
        "individual_correct": int((paired & supported).sum()),
        "gallery_recall_at_1": float(((ranks <= 1) & supported).mean()),
        "gallery_recall_at_10": float(((ranks <= 10) & supported).mean()),
        "group_hits": strict.tolist(),
        "group_complete": complete.tolist(),
        "ranks": ranks.tolist(),
        "target_evidence": supported.tolist(),
    }


def paired_interval(baseline, experimental):
    delta = np.subtract(experimental, baseline, dtype=float)
    rng = np.random.default_rng(2026)
    samples = rng.choice(delta, size=(10000, len(delta))).mean(axis=1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def packed_evaluation(pairs, nouns, corners, confidences):
    from .relation_index import RelationIndex

    rows = [row for pair in pairs for row in pair]
    records = []
    for row, coords, scores in zip(rows, corners, confidences, strict=True):
        detections = [
            {"label": noun, "score": float(score), "box": box}
            for noun, score, box in zip(nouns, scores, coords, strict=True)
            if score >= MIN_CONFIDENCE and np.all(box[:2] < box[2:])
        ]
        records.append({"image_id": row["image_id"], "detections": detections})
    index = RelationIndex.build(records, bytes_per_image=96)
    positions = {identifier: i for i, identifier in enumerate(index.image_ids)}
    columns = [positions[row["image_id"]] for row in rows]
    out = {}
    matrices = {}
    for method in ("pairs", "regions", "bag"):
        sample = np.asarray(
            [
                index.scores(row["subject"], row["relation"], row["object"], method)[
                    columns
                ]
                for row in rows
            ]
        )
        # A zero score from incorrect direction still has evidence if its reverse scores.
        support = (sample > 0) | (sample[np.arange(len(sample)) ^ 1] > 0)
        result = evaluate(pairs, sample, support, positive_gallery_scores=True)
        result["packed_payload_bytes"] = index.nbytes(method)
        key = f"owlv2_{method}_96B"
        out[key] = result
        matrices[key] = sample
    return out, matrices


def report(pairs, nouns, vision_file, global_file, output):
    ids = [row["image_id"] for pair in pairs for row in pair]
    with (
        np.load(vision_file, allow_pickle=False) as v,
        np.load(global_file, allow_pickle=False) as g,
    ):
        if (
            list(v["image_ids"]) != ids
            or list(g["image_ids"]) != ids
            or list(v["vocabulary"]) != nouns
        ):
            raise ValueError("Embedding IDs or vocabulary differ from the manifest")
        corners = v["xyxy"] if "xyxy" in v else None
        boxes = v["boxes"]
        global_scores = g["scores"]
    if (
        boxes.shape != (len(ids), len(nouns), 2)
        or not np.isfinite(boxes).all()
        or np.any((boxes < 0) | (boxes > 1))
    ):
        raise ValueError("Invalid normalized detector output")
    det_scores = []
    det_evidence = []
    for left, _ in pairs:
        scores, valid = geometry(
            boxes, nouns.index(left["subject"]), nouns.index(left["object"])
        )
        det_scores.extend(scores.T)
        det_evidence.extend((valid, valid))
    methods = {
        "owlv2": evaluate(
            pairs,
            np.asarray(det_scores),
            np.asarray(det_evidence),
            positive_gallery_scores=True,
        ),
        "siglip2": evaluate(
            pairs, global_scores, np.ones_like(global_scores, dtype=bool)
        ),
    }
    matrices = {"owlv2": np.asarray(det_scores)}
    if corners is not None:
        packed, packed_matrices = packed_evaluation(
            pairs, nouns, corners, boxes[:, :, 1]
        )
        methods.update(packed)
        matrices.update(packed_matrices)
    ci = paired_interval(
        methods["siglip2"]["group_hits"], methods["owlv2"]["group_hits"]
    )
    output.mkdir(parents=True, exist_ok=False)
    with (output / "grounded-scores.npz").open("xb") as stream:
        np.savez_compressed(stream, image_ids=ids, query_ids=ids, **matrices)
    with (output / "pairs.jsonl").open("x") as f:
        for i, (a, b) in enumerate(pairs):
            row = {
                "group": a["group"],
                "subset": a["subset"],
                "left": a["image_id"],
                "right": b["image_id"],
            }
            for name, method in methods.items():
                row[name] = {
                    "correct": method["group_hits"][i],
                    "complete": method["group_complete"][i],
                    "ranks": method["ranks"][2 * i : 2 * i + 2],
                    "target_evidence": method["target_evidence"][2 * i : 2 * i + 2],
                }
            f.write(json.dumps(row) + "\n")
    result = {
        name: {k: v for k, v in method.items() if not isinstance(v, list)}
        for name, method in methods.items()
    }
    subsets = np.array([row["subset"] for row, _ in pairs])
    result["by_subset"] = {
        str(subset): {
            "groups": int((subsets == subset).sum()),
            "strict_correct": {
                key: int(np.array(method["group_hits"])[subsets == subset].sum())
                for key, method in methods.items()
            },
        }
        for subset in sorted(set(subsets))
    }
    raw_hits = np.asarray(methods["owlv2"]["group_hits"])
    baseline_hits = np.asarray(methods["siglip2"]["group_hits"])
    result["owlv2_vs_siglip2"] = {
        "both_correct": int((raw_hits & baseline_hits).sum()),
        "owlv2_only": int((raw_hits & ~baseline_hits).sum()),
        "siglip2_only": int((~raw_hits & baseline_hits).sum()),
        "neither": int((~raw_hits & ~baseline_hits).sum()),
    }
    result["strict_difference_95ci"] = ci
    if corners is not None:
        result["packed_pair_minus_regions_95ci"] = paired_interval(
            methods["owlv2_regions_96B"]["group_hits"],
            methods["owlv2_pairs_96B"]["group_hits"],
        )
    result["checkpoints"] = CHECKPOINTS
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def load_paths(rows, root):
    paths = [(root / row["path"]).resolve() for row in rows]
    if any(not p.is_relative_to(root.resolve()) or not p.is_file() for p in paths):
        raise ValueError("Photo is missing or outside the benchmark directory")
    return paths


def read_rgb(paths):
    images = []
    for path in paths:
        with Image.open(path) as im:
            images.append(im.convert("RGB"))
    return images


def processor_digest(folder):
    """Fingerprint the complete pinned config, preprocessing, and tokenizer inputs."""
    digests = {}
    for path in folder.iterdir():
        if path.suffix in {".json", ".txt", ".model"}:
            with path.open("rb") as stream:
                digests[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def load_checkpoint(name, location):
    from huggingface_hub import snapshot_download

    repo, revision, digest = CHECKPOINTS[name]
    path = (
        location
        if location
        else Path(
            snapshot_download(
                repo,
                revision=revision,
                allow_patterns=[
                    "*.json",
                    "*.txt",
                    "tokenizer.model",
                    "model.safetensors",
                ],
            )
        )
    )
    if processor_digest(path) != PROCESSOR_DIGESTS[name]:
        raise ValueError("Checkpoint configuration or processor digest mismatch")
    with (path / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Checkpoint SHA-256 mismatch")
    return path


def encode_owl(paths, nouns, checkpoint, device, batch_size):
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    processor = Owlv2Processor.from_pretrained(checkpoint)
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = (
        Owlv2ForObjectDetection.from_pretrained(checkpoint, dtype=dtype)
        .eval()
        .to(device)
    )
    prompts = [f"a photo of a {noun}" for noun in nouns]
    results = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = read_rgb(paths[start : start + batch_size])
            batch = processor(
                text=[prompts] * len(images), images=images, return_tensors="pt"
            )
            batch = batch.to(device=device, dtype=dtype)
            out = model(**batch)
            confidence, idx = out.logits.float().sigmoid().max(dim=1)
            proposals = out.pred_boxes.float().gather(
                1, idx[:, :, None].expand(-1, -1, 4)
            )
            midpoint = proposals[:, :, :2]
            half = proposals[:, :, 2:] / 2
            padded = torch.cat((midpoint - half, midpoint + half), dim=2)
            xy_scale = torch.tensor(
                [
                    [max(im.size) / im.width, max(im.size) / im.height] * 2
                    for im in images
                ],
                device=device,
            )
            corners = (padded * xy_scale[:, None, :]).clamp(0, 1)
            original_x = (midpoint[:, :, 0] * xy_scale[:, 0, None]).clamp(0, 1)
            results.append(
                torch.cat(
                    (original_x[:, :, None], confidence[:, :, None], corners), dim=2
                )
                .cpu()
                .numpy()
            )
            if start % (10 * batch_size) == 0:
                print(f"OWLv2 {start + len(images)}/{len(paths)}", flush=True)
    return np.concatenate(results)


def encode_siglip(paths, captions, checkpoint, device, batch_size):
    import torch
    from transformers import AutoModel, AutoProcessor
    from torch.nn.functional import normalize

    processor = AutoProcessor.from_pretrained(checkpoint)
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = AutoModel.from_pretrained(checkpoint, dtype=dtype).eval().to(device)
    images = []
    texts = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            batch = processor(
                images=read_rgb(paths[start : start + batch_size]), return_tensors="pt"
            ).to(device=device, dtype=dtype)
            images.append(
                normalize(model.get_image_features(**batch).float()).cpu().numpy()
            )
        for start in range(0, len(captions), batch_size):
            text = processor(
                text=[c.lower() for c in captions[start : start + batch_size]],
                padding="max_length",
                max_length=model.config.text_config.max_position_embeddings,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            texts.append(
                normalize(model.get_text_features(**text).float()).cpu().numpy()
            )
    return np.concatenate(texts) @ np.concatenate(images).T


def local_pair_baselines(pairs, root, clip, blip, output, batch_size):
    """BLIP is queried only on benchmark pairs; TinyCLIP also ranks the full gallery."""
    output.mkdir(parents=True, exist_ok=False)
    rows = [r for pair in pairs for r in pair]
    paths = load_paths(rows, root)
    captions = [r["caption"] for r in rows]
    iv, tv = [], []
    for start in range(0, len(rows), batch_size):
        iv.append(clip.encode_images(read_rgb(paths[start : start + batch_size])))
        tv.append(clip.encode_texts(captions[start : start + batch_size]))

    def unit(parts):
        vectors = np.concatenate(parts)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    scores = unit(tv) @ unit(iv).T
    clip_result = evaluate(pairs, scores, np.ones_like(scores, dtype=bool))
    matrices = []
    for start in range(0, len(pairs), batch_size):
        imgs = read_rgb(paths[2 * start : 2 * (start + batch_size)])
        texts = captions[2 * start : 2 * (start + batch_size)]
        # Rows are queries, columns images. The four combinations cover both decisions.
        img_pairs = [
            img
            for k in range(0, len(imgs), 2)
            for _ in range(2)
            for img in imgs[k : k + 2]
        ]
        txt_pairs = [t for t in texts for _ in range(2)]
        outs = np.asarray(blip.score_pairs(img_pairs, txt_pairs)).reshape(-1, 2, 2)
        matrices.extend(outs)
    blip_scores = np.stack(matrices)
    flags = (blip_scores[:, 0, 0] > blip_scores[:, 0, 1]) & (
        blip_scores[:, 1, 1] > blip_scores[:, 1, 0]
    )
    result = {
        "groups": len(pairs),
        "tinyclip": {k: v for k, v in clip_result.items() if not isinstance(v, list)},
        "blip": {
            "strict_correct": int(flags.sum()),
            "strict_accuracy": float(flags.mean()),
        },
        "paired_difference_95ci": paired_interval(clip_result["group_hits"], flags),
    }
    with (output / "scores.npz").open("xb") as stream:
        np.savez_compressed(
            stream,
            image_ids=[r["image_id"] for r in rows],
            tinyclip=scores,
            blip=blip_scores,
        )
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["owlv2", "siglip2", "evaluate", "local-baselines"]
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--tinyclip", type=Path, default=Path("data/local/tinyclip"))
    parser.add_argument("--blip", type=Path)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    pairs, nouns = design(
        json.loads(line) for line in args.manifest.read_text().splitlines()
    )
    rows = [row for pair in pairs for row in pair]
    ids = [r["image_id"] for r in rows]
    args.work.mkdir(parents=True, exist_ok=True)
    if args.action == "local-baselines":
        from .bivlc_analysis import tinyclip_path
        from .bivlc_panel import blip_path
        from .models import CLIPEncoder, BLIPReranker

        result = local_pair_baselines(
            pairs,
            args.manifest.parent,
            CLIPEncoder(str(tinyclip_path(args.tinyclip)), args.device),
            BLIPReranker(str(blip_path(args.blip)), args.device),
            args.work / "local-baselines",
            args.batch_size,
        )
        print(json.dumps(result, indent=2))
        return
    if args.action == "evaluate":
        result = report(
            pairs,
            nouns,
            args.work / "owlv2.npz",
            args.work / "siglip2.npz",
            args.work / "results",
        )
        print(json.dumps(result, indent=2))
        return
    artifact = args.work / (args.action + ".npz")
    if artifact.exists():
        parser.error("Choose a fresh work directory for this encoding")
    paths = load_paths(rows, args.manifest.parent)
    checkpoint = load_checkpoint(args.action, args.model_dir)
    if args.action == "owlv2":
        detected = encode_owl(paths, nouns, checkpoint, args.device, args.batch_size)
        values = {
            "boxes": detected[:, :, :2],
            "xyxy": detected[:, :, 2:],
            "vocabulary": nouns,
        }
    else:
        values = {
            "scores": encode_siglip(
                paths,
                [r["caption"] for r in rows],
                checkpoint,
                args.device,
                args.batch_size,
            )
        }
    with artifact.open("xb") as f:
        np.savez_compressed(f, image_ids=ids, **values)


if __name__ == "__main__":
    main()
