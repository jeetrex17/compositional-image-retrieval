"""Compare frozen crop and occlusion outcomes; run using python -m scripts.evaluate_ref_occlusion_association."""

import argparse
import json
from pathlib import Path

from cir.frontier_intervention import association
from cir.scene_transfer_dense import file_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("reports/results/frontier"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = {}
    for name in ("tinyclip", "siglip2"):
        crop = args.results / f"swap-{name}.json"
        mask = args.results / f"intervention-{name}.json"
        report[name] = {
            "counts": association(
                json.loads(crop.read_text()), json.loads(mask.read_text())
            ),
            "crop_sha256": file_hash(crop),
            "edits_sha256": file_hash(mask),
        }
    report["policy_sha256"] = file_hash(
        args.results / "intervention-association-policy.json"
    )
    with args.out.open("x") as f:
        f.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
