"""Evaluate a frozen Qwen3-VL image reranker from independent text/photo scores."""

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .scene_composite_eval import SIDES, block_interval, read_test, sha, twin_summary

REVISION = "4bd860ac4f15ad1897a214615cccc700f8f71818"
WEIGHT_SHA = "466ec01961061e9d7f804b4fb1625fb6f406106cd1567e026096d4736fa9d5b9"
TEMPLATE_SHA = "47c758cb74d7f1e20e22483949a5ba4c8c1f4515126ad173da1c63211f472aa7"
INSTRUCTION = (
    "Given a search query, retrieve relevant candidates that answer the query."
)


def input_prompt(caption):
    """The official reranker.jinja accepts query and document roles."""
    return [
        {"role": "system", "content": INSTRUCTION},
        {"role": "query", "content": [{"type": "text", "text": caption}]},
        {"role": "document", "content": [{"type": "image"}]},
    ]


def composite_items(rows):
    items = []
    for row in rows:
        for side in SIDES:
            image = row[side]
            if not re.fullmatch(r"images/[a-f0-9]{24}\.png", image):
                raise ValueError(f"Expected an opaque composite identifier: {image}")
            items.append(
                dict(
                    item_id=row["pair_id"] + "/" + image,
                    caption=row["caption"],
                    image=image,
                )
            )
    return sorted(
        items, key=lambda item: hashlib.sha256(item["item_id"].encode()).digest()
    )


def noun_caption(key):
    seen = set()
    phrases = []
    for noun in sorted(key[:3]):
        article = "another" if noun in seen else ("an" if noun[0] in "aeiou" else "a")
        phrases.append(f"{article} {noun}")
        seen.add(noun)
    return f"a photo containing {phrases[0]}, {phrases[1]}, and {phrases[2]}."


def candidate_items(panel, noun_only=False):
    rows = []
    for query in panel["queries"]:
        ids = sorted(query["positive"] + query["foil"] + query["other"])
        if len(ids) != len(set(ids)):
            raise ValueError("Candidate strata overlap")
        caption = query["caption"]
        prefix = hashlib.sha256(caption.encode()).hexdigest()[:16]
        if noun_only:
            caption = noun_caption(query["key"])
        for i in ids:
            if type(i) is not int or not 0 <= i < 1_000_000:
                raise ValueError("Expected a numeric VOC image ID")
            rows.append(
                dict(item_id=f"{prefix}/{i:06d}", caption=caption, image=f"{i:06d}.jpg")
            )
    return rows


class QwenReranker:
    """Use the published chat template and yes/no head on the last hidden state."""

    def __init__(self, directory, device):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        template = directory / "additional_chat_templates/reranker.jinja"
        if (
            sha(directory / "model.safetensors") != WEIGHT_SHA
            or sha(template) != TEMPLATE_SHA
        ):
            raise ValueError(
                "Model weights or prompt template differ from the pinned revision"
            )
        self.template = template.read_text()
        self.processor = AutoProcessor.from_pretrained(
            directory, local_files_only=True, padding_side="left"
        )
        lm = Qwen3VLForConditionalGeneration.from_pretrained(
            directory,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).eval()
        vocab = self.processor.tokenizer.get_vocab()
        if (vocab["yes"], vocab["no"]) != (9693, 2152):
            raise ValueError("Unexpected yes/no tokens")
        weights = lm.lm_head.weight.detach()
        # Official score_linear is initialized with a native-dtype subtraction.
        yes, no = weights[9693], weights[2152]
        self.native_head = (yes - no).to(device)
        self.precise_head = (yes.float() - no.float()).to(device)
        self.backbone = lm.model.to(device)
        self.device = device

    def __call__(self, caption, path):
        import torch
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        text = self.processor.tokenizer.apply_chat_template(
            input_prompt(caption),
            tokenize=False,
            chat_template=self.template,
            add_generation_prompt=True,
        )
        with Image.open(path) as original:
            image = original.convert("RGB")
        height, width = smart_resize(
            image.height, image.width, factor=32, min_pixels=4096, max_pixels=1310720
        )
        if (width, height) != image.size:
            image = image.resize((width, height), Image.Resampling.BICUBIC)
        inputs = self.processor(
            text=[text], images=[image], return_tensors="pt", do_resize=False
        )
        if not 0 < inputs.input_ids.shape[1] <= 8192:
            raise ValueError("Input exceeds the official reranker context budget")
        with torch.inference_mode():
            hidden = self.backbone(
                **inputs.to(self.device), use_cache=False
            ).last_hidden_state[0, -1]
            margin = torch.nn.functional.linear(
                hidden.float(), self.precise_head[None]
            ).item()
            native_prob = (
                torch.nn.functional.linear(hidden, self.native_head[None])
                .sigmoid()
                .item()
            )
        return float(margin), float(native_prob)


def score_all(items, images, journal, run_key, score):
    from filelock import FileLock

    expected = {item["item_id"]: item for item in items}
    if len(expected) != len(items):
        raise ValueError("Duplicate item identifier")
    journal.parent.mkdir(parents=True, exist_ok=True)
    found = {}
    with FileLock(str(journal) + ".lock", timeout=0):
        if journal.exists():
            for line in journal.read_text().splitlines():
                row = json.loads(line)
                key = row["item_id"]
                if (
                    row["run"] != run_key
                    or key not in expected
                    or key in found
                    or any(row[k] != expected[key][k] for k in ("caption", "image"))
                ):
                    raise ValueError("Incompatible journal")
                found[key] = row
        start = time.monotonic()
        with journal.open("a", buffering=1) as out:
            for item in items:
                if item["item_id"] in found:
                    continue
                p = Path(item["image"])
                if p.is_absolute() or ".." in p.parts:
                    raise ValueError("Use relative image paths within the corpus")
                margin, prob = score(item["caption"], images / p)
                if not math.isfinite(margin) or not 0 <= prob <= 1:
                    raise ValueError("Nonfinite model output")
                row = {
                    **item,
                    "run": run_key,
                    "margin": margin,
                    "official_probability": prob,
                }
                out.write(json.dumps(row) + "\n")
                found[item["item_id"]] = row
                if len(found) == 1 or len(found) % 20 == 0:
                    print(
                        f"{len(found)}/{len(items)} scores, {time.monotonic() - start:.1f}s this session",
                        flush=True,
                    )
    return found


def summarize_pairs(rows, method):
    blocks = [r["source_block"] for r in rows]
    delta = np.subtract(*np.asarray([r[method] for r in rows]).T)
    wins = delta > 0
    return {
        "pairs": len(rows),
        "wins": int(wins.sum()),
        "ties": int((delta == 0).sum()),
        "losses": int((delta < 0).sum()),
        "strict_win_rate": float(wins.mean()),
        "ci95": block_interval(wins, blocks, 2026, 2000),
        **twin_summary(rows, {method: wins}, 2000),
    }


def compare(rows, baseline, name):
    reference = {r["pair_id"]: r for r in baseline}
    if len(rows) != len(reference):
        raise ValueError("Different reference panel")
    diffs = []
    for r in rows:
        b = reference[r["pair_id"]]
        if any(
            r[k] != b[k]
            for k in (*SIDES, "caption", "source_block", "twin_id", "family")
        ):
            raise ValueError("Baseline identities or captions differ")
        diffs.append(
            int(r["qwen_margin"][0] > r["qwen_margin"][1])
            - int(b[name][0] > b[name][1])
        )
    return dict(
        difference=float(np.mean(diffs)),
        ci95=block_interval(diffs, [r["source_block"] for r in rows], 2026, 2000),
    )


def pair_report(rows, found):
    outputs = []
    for row in rows:
        scores = [found[row["pair_id"] + "/" + row[side]] for side in SIDES]
        outputs.append(
            {
                **{
                    k: row[k]
                    for k in (
                        "pair_id",
                        "twin_id",
                        "family",
                        "source_block",
                        "caption",
                        *SIDES,
                    )
                },
                "qwen_margin": [s["margin"] for s in scores],
                "qwen_official_probability": [
                    s["official_probability"] for s in scores
                ],
            }
        )
    return outputs


def voc_report(panel, found, noun_only=False):
    from .scene_transfer_dense import panel_metrics

    expected = candidate_items(panel, noun_only)
    if {item["item_id"] for item in expected} != set(found):
        raise ValueError("Candidate scores differ from the frozen panel")
    report = {
        "candidate_pairs": len(found),
        "noun_only": noun_only,
        "model_revision": REVISION,
    }
    for field in ("margin", "official_probability"):

        def get_scores(query, ids):
            prefix = hashlib.sha256(query["caption"].encode()).hexdigest()[:16]
            return [found[f"{prefix}/{i:06d}"][field] for i in ids]

        report[field] = panel_metrics(panel["queries"], get_scores)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--images", type=Path, required=True)
    panel = parser.add_mutually_exclusive_group(required=True)
    panel.add_argument("--manifest", type=Path)
    panel.add_argument("--voc-candidates", type=Path)
    parser.add_argument(
        "--noun-only",
        action="store_true",
        help="Vocabulary/multiplicity diagnostic on the fixed VOC candidate panel",
    )
    panel.add_argument(
        "--items",
        type=Path,
        help="JSONL of item_id, caption, image for arbitrary candidate scoring",
    )
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, help="Result path without suffix")
    parser.add_argument(
        "--full-voc-report",
        type=Path,
        help="Original-caption report for the paired VOC noun-only diagnostic",
    )
    parser.add_argument(
        "--baseline", type=Path, help="OWL/SigLIP per-pair JSONL for paired differences"
    )
    args = parser.parse_args()
    if args.noun_only and not args.voc_candidates:
        parser.error("--noun-only requires --voc-candidates")
    if args.full_voc_report and not (args.noun_only and args.output_prefix):
        parser.error("--full-voc-report requires --noun-only and --output-prefix")
    if args.manifest and not args.output_prefix:
        parser.error("Provide --output-prefix for composite scoring")
    rows = read_test(args.manifest) if args.manifest else None
    if rows is not None:
        items = composite_items(rows)
    elif args.voc_candidates:
        items = candidate_items(
            json.loads(args.voc_candidates.read_text()), args.noun_only
        )
    else:
        items = [json.loads(s) for s in args.items.read_text().splitlines()]
    key = (
        sha(args.manifest or args.voc_candidates or args.items)
        + "/"
        + REVISION
        + "/"
        + args.device
        + ("/noun-only" if args.noun_only else "")
    )
    begin = time.monotonic()
    model = QwenReranker(args.model, args.device)
    print(f"Model loaded in {time.monotonic() - begin:.1f}s", flush=True)
    found = score_all(items, args.images, args.journal, key, model)
    if args.voc_candidates and args.output_prefix:
        report = voc_report(
            json.loads(args.voc_candidates.read_text()), found, args.noun_only
        )
        report["candidate_sha256"] = sha(args.voc_candidates)
        if args.full_voc_report:
            from .scene_transfer_dense import paired_panel_comparison

            full = json.loads(args.full_voc_report.read_text())
            if (
                full["candidate_sha256"] != report["candidate_sha256"]
                or full["model_revision"] != REVISION
                or full["noun_only"]
            ):
                raise ValueError(
                    "Reference must use full captions and the same panel and model"
                )
            report["full_minus_noun_only"] = {
                **paired_panel_comparison(full["margin"], report["margin"]),
                "ndcg_at_5_difference": (
                    full["margin"]["macro"]["ndcg@5"]
                    - report["margin"]["macro"]["ndcg@5"]
                ),
            }
        args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
        args.output_prefix.with_suffix(".json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
    if rows:
        out = pair_report(rows, found)
        summary = {}
        for name in ["all", *sorted({r["family"] for r in rows})]:
            subset = [r for r in out if name == "all" or r["family"] == name]
            summary[name] = {
                k: summarize_pairs(subset, k)
                for k in ("qwen_margin", "qwen_official_probability")
            }
        if args.baseline:
            baseline = [json.loads(s) for s in args.baseline.read_text().splitlines()]
            summary["paired_differences"] = {
                key: compare(out, baseline, key)
                for key in ("siglip2", "detector_bound")
            }
        import torch
        import transformers

        summary["run"] = dict(
            revision=REVISION,
            weights_sha256=WEIGHT_SHA,
            manifest_sha256=sha(args.manifest),
            device=args.device,
            torch=torch.__version__,
            transformers=transformers.__version__,
            dtype="bfloat16",
            attention="sdpa",
        )
        args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
        pairs_path = args.output_prefix.with_name(
            args.output_prefix.name + "-pairs.jsonl"
        )
        pairs_path.write_text("".join(json.dumps(r) + "\n" for r in out))
        args.output_prefix.with_suffix(".json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
