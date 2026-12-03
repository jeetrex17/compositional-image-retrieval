"""Score both expressions against both tight human target crops with frozen Qwen."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .ref_swap import crop_coords, interval
from .scene_vlm_rerank import REVISION, QwenReranker, score_all, sha


def prepare(pairs, root):
    items = []
    digest = hashlib.sha256()
    for a, b in pairs:
        photo = a["image_id"]
        if photo != b["image_id"] or a["sent_id"] == b["sent_id"]:
            raise ValueError("Inconsistent paired source")
        with Image.open(root / a["image"]) as original:
            image = original.convert("RGB")
        for i, row in enumerate((a, b)):
            name = f"{photo:012d}-{i:02d}.png"
            path = root / "swap-crops" / name
            gold = image.crop(crop_coords(row["target_box"], image.size))
            with Image.open(path) as crop:
                if not np.array_equal(
                    np.asarray(gold), np.asarray(crop.convert("RGB"))
                ):
                    raise ValueError(
                        "Gold crop pixels differ from original-source region"
                    )
            digest.update(bytes.fromhex(sha(path)))
            for q in (a, b):
                items.append(
                    dict(
                        item_id=f"{photo}/{q['sent_id']}/{i}",
                        image=name,
                        caption=q["text"],
                    )
                )
    return items, digest.hexdigest()


def preferences(scores):
    m = np.asarray(scores, dtype=float)
    left = m[0, 0] - m[0, 1]
    right = m[1, 1] - m[1, 0]
    return np.sign([left, right]).astype(int).tolist(), int(np.sign(left + right))


def describe(values):
    values = np.asarray(values)
    return dict(
        wins=int((values > 0).sum()),
        ties=int((values == 0).sum()),
        losses=int((values < 0).sum()),
    )


def assemble(pairs, found, baseline):
    reports = []
    if len(pairs) != len(baseline):
        raise ValueError("Baseline and panel lengths differ")
    for (a, b), ref in zip(pairs, baseline, strict=True):
        ids = [a["sent_id"], b["sent_id"]]
        photo = a["image_id"]
        if [photo, ids] != [ref["image_id"], ref["sent_ids"]]:
            raise ValueError("Baseline and panel identifiers differ")
        row = dict(image_id=photo, sent_ids=ids)
        for field in ("margin", "official_probability", "siglip2"):
            m = (
                ref["gold_scores"]
                if field == "siglip2"
                else [[found[f"{photo}/{s}/{j}"][field] for j in (0, 1)] for s in ids]
            )
            pref, match = preferences(m)
            row[field] = dict(
                scores=m,
                preference=pref,
                both_independent=min(pref) > 0,
                assignment=match,
            )
        reports.append(row)
    methods = {}
    for field in ("margin", "official_probability", "siglip2"):
        values = [r[field] for r in reports]
        methods[field] = dict(
            rowwise=describe([v["preference"] for v in values]),
            both_correct=sum(v["both_independent"] for v in values),
            joint=describe([v["assignment"] for v in values]),
            joint_interval=interval([v["assignment"] > 0 for v in values]),
        )

    def compare(method):
        return {
            metric: interval(
                [
                    int(r[method][metric] > 0) - int(r["siglip2"][metric] > 0)
                    for r in reports
                ]
            )
            for metric in ("both_independent", "assignment")
        }

    return dict(
        photos=len(pairs),
        methods=methods,
        vs_siglip2=compare("margin"),
        native_vs_siglip2=compare("official_probability"),
        rows=reports,
    )


def missing_score(caption, path):
    raise ValueError("Replay needs a complete journal")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/local/frontier"))
    p.add_argument("--out", type=Path, default=Path("reports/results/frontier"))
    p.add_argument("--model", type=Path, default=Path("data/local/transfer-study/qwen"))
    p.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    p.add_argument(
        "--replay",
        action="store_true",
        help="Require cached scores from the same device",
    )
    args = p.parse_args()
    panel = args.root / "swap-panel.json"
    pairs = json.loads(panel.read_text())
    items, digest = prepare(pairs, args.root)
    journal = args.root / "qwen-twin-journal.jsonl"
    found = score_all(
        items,
        args.root / "swap-crops",
        journal,
        "/".join((sha(panel), digest, REVISION, args.device)),
        missing_score if args.replay else QwenReranker(args.model, args.device),
    )
    baseline = args.out / "swap-siglip2.json"
    report = assemble(pairs, found, json.loads(baseline.read_text())["rows"])
    report.update(
        panel_sha256=sha(panel),
        crop_files_digest=digest,
        journal_sha256=sha(journal),
        baseline_sha256=sha(baseline),
        revision=REVISION,
        device=args.device,
    )
    (args.out / "qwen-twins.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
