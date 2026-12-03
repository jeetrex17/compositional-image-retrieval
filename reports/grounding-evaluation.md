# Human referring expressions and grounded retrieval

We evaluate two disjoint panels from the RefCOCOg UMD test split. The gallery panel has one original expression and one human-designated object in each of 128 photos. The twin panel gives two expressions for different instances of the same category in each of another 128 photos. Original wording and target identities stay fixed. Detector and encoder pretraining exposure is possible. The source-photo metric credits the benchmark photo; other relevant photos can exist. [Evaluation policy](results/frontier/grounding-protocol.json) · [Twin policy](results/frontier/swap-protocol.json)

## Read or recheck the numerical results

Each encoder report records one row per query with its source rank, selected slot and intersection-over-union (IoU) with the human target. Source R@5 counts source photos ranked in the first five. Joint R@5 also requires the selected box to reach .50 IoU. The confidence and text-conditioned selectors share exactly the same whole-photo ranks. Run this from the repository root using ordinary Python to independently reconstruct the primary counts from the released rows.

```sh
python - <<'PY'
import json
from pathlib import Path
for name in ("tinyclip", "siglip2"):
    report = json.loads(Path(f"reports/results/frontier/grounding-{name}.json").read_text())
    top = [row for row in report["rows"] if row["rank_whole"] <= 5]
    print(name, "queries", len(report["rows"]), "retrieved", len(top),
          "confidence", sum(row["confidence_iou"] >= .50 for row in top),
          "query-conditioned", sum(row["crop_iou"] >= .50 for row in top),
          "available", sum(row["oracle_iou"] >= .50 for row in top))
PY
```

The per-query reports include the same-category wording control. The single-box prior projects the four unary features of each role of the old COCO selector onto one slot. We average the three role contributions, omit relational features, and compare the resulting prior with confidence and text similarity over the *same* top-three text proposals. This is a separate exploratory transfer experiment. [SigLIP2 outcomes](results/frontier/grounding-siglip2.json) · [TinyCLIP outcomes](results/frontier/grounding-tinyclip.json) · [Prior specification](results/frontier/ref-prior-policy.json)

The [source archive](paper/instance-binding-source.zip) supplies score matrices and a text-free evaluation manifest under `predictions/human/`. From the **extracted** archive root, rerun `uv run --extra relations python -m cir.grounding_frontier --panel predictions/human/panel.json --scores predictions/human/siglip2.npz --output reproduced-siglip2.json`. Repeat with `tinyclip.npz` for the other encoder. Substitute `cir.ref_prior` to replay the projected-prior test. The public manifest preserves the coordinates and query ordering. Its file fingerprint differs from that of the private manifest containing the original text. Fitting weights or extracting new visual features is unnecessary for these numerical checks.

## Reproduce the panel and model inference

Use the repository root, Python 3.11, and `uv sync --locked --extra relations`. Use a fresh reproduction workspace with the reported JSONs archived elsewhere; keep the frozen `*-policy.json` and `*-protocol.json` inputs in place. Several inference commands require a new output file. The commands below use the original directory layout. Set `COCO_TRAIN_ZIP` to the official COCO 2017 train archive. The panel builder also requires the train/validation annotation ZIP, VOC 2007 XML, and the earlier selector's frozen training IDs to reproduce the exclusion screen. Build the 16-slot index from COCO detections as described in the [whole-scene reproduction guide](whole-scene-search.md#reproduction). Keep original photographs and human expressions local.

```sh
F=data/local/frontier
R=reports/results/frontier
IDX=data/local/whole-scenes/expanded.npz
mkdir -p "$F"
curl -fL 'https://huggingface.co/datasets/jxu124/refcocog/resolve/55319436ad54b9480cefda6b9d64397de92456dd/data/test-00000-of-00001-2316f36b19cd7f72.parquet' -o "$F/refcocog-test.parquet"
uv run --extra relations python -m cir.refcocog_panel --originals "$COCO_TRAIN_ZIP"
uv run --extra relations python -m cir.ref_swap select --image-zip "$COCO_TRAIN_ZIP"
```

The parquet SHA-256 is `215148d42089524ac6225f6ce3aa1d18dca16c3e2abb845ca6e070675bc90c5e`. The manifest lists its source, counts and exclusions; photo hashes identify the exact JPEG inputs. Paths for alternate inputs are available via `python -m cir.refcocog_panel --help`. [Source project](https://github.com/lichengunc/refer) · [Gallery manifest](results/frontier/refcocog-panel.json) · [Original photo hashes](results/frontier/refcocog-photos.json) · [Twin manifest](results/frontier/swap-panel.json)

The following commands assume the pinned TinyCLIP, SigLIP2, OWLv2 and Qwen reranker snapshots described in the [encoder policy](results/frontier/encoder-policy.json), [relationship study](relationship-search.md) and [reranker manifest](results/transfer/vlm-model.json). The reported runs used Apple Silicon MPS. Selecting another backend can change borderline preferences.

```sh
for enc in tinyclip siglip2; do
  model=data/local/tinyclip
  if [ "$enc" = siglip2 ]; then model=data/local/relations/models/siglip2; fi
  uv run --extra relations python -m cir.frontier_encoders --encoder "$enc" --model "$model" \
    --panel "$F/panel.json" --index "$IDX" --device mps --out "$F/$enc.npz" --report "$R/encoder-$enc.json"
  uv run --extra relations python -m cir.grounding_frontier --panel "$F/panel.json" \
    --scores "$F/$enc.npz" --output "$R/grounding-$enc.json"
  uv run --extra relations python -m cir.ref_prior --panel "$F/panel.json" \
    --scores "$F/$enc.npz" --output "$R/ref-prior-$enc.json"
done
uv run --extra relations python -m cir.frontier_owl
uv run --extra relations python -m cir.frontier_owl --fixed-rank "$F/tinyclip.npz" "$F/siglip2.npz" \
  --output "$R/owl-fixed-ranks.json"
uv run --extra relations python -m cir.ref_consensus
```

The OWLv2 fixed-rank and cross-model consensus comparisons use saved score matrices and coordinates. No further inference is required for these two operations or for `grounding_frontier` and `ref_prior`.

## Same-photo twins and interventions

Each twin pair designates two objects in the same photo. A switch requires two distinct selected boxes that both match the human targets. Gold-crop results give a model access to both designated rectangles. Proposal results require selecting among the detector's candidates. Context runs expand the crop around each candidate. Numeric outputs retain per-query candidate scores or per-pair outcomes. [Decoder protocol](results/frontier/swap-decoder-policy.json) · [Intervention protocol](results/frontier/intervention-policy.json)

```sh
for enc in tinyclip siglip2; do
  model=data/local/tinyclip
  if [ "$enc" = siglip2 ]; then model=data/local/relations/models/siglip2; fi
  uv run --extra relations python -m cir.ref_swap "$enc"
  uv run --extra relations python -m cir.ref_swap "$enc" --context
  uv run --extra relations python -m cir.frontier_intervention --panel "$F/swap-panel.json" \
    --encoder "$enc" --model "$model" --device mps --out "$R/intervention-$enc.json"
done
uv run --extra relations python -m cir.ref_swap compare
uv run --extra relations python -m cir.ref_swap_decoder
uv run --extra relations python -m cir.frontier_twins
uv run --extra relations python -m cir.frontier_qwen_twins
uv run --extra relations python -m scripts.evaluate_ref_occlusion_association --out "$R/intervention-association.json"
```

OWLv2 uses every unmodified expression to score regions of the full photo, including a twin-patch decoding experiment. Qwen scores all four expression-by-human-crop combinations for each twin. This gives Qwen access to the two human-marked boxes. Its numbers describe text-conditioned discrimination between those two crops. The crop encoder and full-image intervention runs read original photos. The decoder recomputes assignments from archived crop scores, panel annotations and packed boxes. The final association uses the saved intervention and grounding outcomes. Gray occlusion and blur alter pixels inside annotated rectangles. They are controlled tests of score sensitivity, with potential effects from background and occlusion artifacts.

If the original OWLv2 patch-score matrix or Qwen score journal is available at the recorded local path, run `uv run --extra relations python -m cir.frontier_twins --replay` or `uv run --extra relations python -m cir.frontier_qwen_twins --replay` to reconstruct that arm without a new model forward pass. The shipped aggregate and per-pair results remain readable without those private caches.

## Transfer to Ref-Adv-s / Open Images

This panel uses the publisher's expressions and referring boxes with independently obtained original Open Images pixels. Selection retains the publisher's authorship flags. The official release contains both human-authored and other expressions; subgroup counts belong with the overall result. The builder checks for exact RGB overlap with the two RefCOCOg cohorts. Cross-collection perceptual duplication and learned-model pretraining exposure remain possible. [Publisher's dataset](https://huggingface.co/datasets/dddraxxx/ref-adv-s) · [Selection and endpoints](results/frontier/refadv-policy.json)

```sh
A="$F/refadv"
mkdir -p "$A"
curl -fL 'https://huggingface.co/datasets/dddraxxx/ref-adv-s/resolve/e7a53e352b5885b8228fc6afa8645ab78e76d5f1/data/train-00000-of-00001.parquet' -o "$A/verified.parquet"
uv run --extra relations python -m cir.refadv
uv run --extra relations python -m cir.relation_detect --images "$A/images" \
  --weights data/local/relations/models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth \
  --device cpu --batch-size 2 --output "$A/detections.jsonl"
uv run --extra relations python -m cir.scene_index --detections "$A/detections.jsonl" --output "$A/regions.npz"
```

On this gallery SigLIP2 retrieves 107 sources at rank five, returns the intended region in 18 cases, and has a compatible retained proposal in 61 of those 107. For TinyCLIP these counts are 78, 13 and 43. OWLv2 returns 87 sources and 12 correct regions at rank five. [External SigLIP2 results](results/frontier/refadv-grounding-siglip2.json) · [OWLv2 results](results/frontier/refadv-owl.json)

The release SHA-256 is `415d6ba3c0fd0bc084bb757f1040cdfe9388d0880efac2fa18548af8eaa8456a`. Repeat the `frontier_encoders` calls above with `--panel "$A/panel.json" --index "$A/regions.npz" --out "$A/$enc.npz" --report "$R/refadv-encoder-$enc.json"`. Then pass those local files to `cir.grounding_frontier` with `--protocol "$R/refadv-policy.json" --output "$R/refadv-grounding-$enc.json"`. This panel supplies no shared category labels for the same-category wording control. OWLv2 accepts the same panel via `--panel "$A/panel.json" --matrix "$A/owl.npz" --output "$R/refadv-owl.json"`; its separate `--fixed-rank` operation can use the saved SigLIP2 whole-image scores.
