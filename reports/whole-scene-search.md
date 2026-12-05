# Can a search engine tell when two clues describe the same person?

Ask for “a dog left of a person with a bicycle to the right of that same person.” A photo can contain a dog left of one person and a bicycle right of another without answering the query. We built a text-to-image search engine that must point to one person who satisfies both clauses. A second query, “a cup between two bottles,” requires two distinct bottle detections.

## What the user can search

Whole-scene search takes two to four named objects and up to three spatial constraints. Each name binds to a different detection slot in the photo. Repeating a name reuses that slot. Left, right, above, below and horizontal between use the projected positions of object boxes. “Between” accepts either order of its two anchors. The browser recognizes common spatial phrases. The structured search API also accepts explicit object names and constraints. Results display the specific boxes that supported the match. Object names come from the detector’s COCO categories.

For each photo, a frozen Faster R-CNN MobileNet detector reads the original pixels. The index keeps up to 16 six-byte records containing category, confidence and normalized box coordinates. Category postings identify candidate photos. The search engine scores a joint assignment by its weakest relationship, keeps the strongest assignment in each photo, and uses an upper bound to skip candidates that cannot enter the top results. The evidence, ranking and score all use the same assignment. Two detections can occasionally refer to the same physical object. Captions and COCO annotations play no role in this ranking.

## Real photos

We froze 24 queries using the availability of annotation judgments, before inspecting the detector’s scores. Twelve use horizontal chains and twelve use vertical chains. A positive photo has one consistent assignment. In a difficult negative, each clause is true individually, but the clauses require different middle objects. The judgments use noncrowd COCO annotations, a minimum object area of 0.5% of the frame and a minimum center separation of 5% along the query axis. These definitions test ordering in the picture plane. They cannot establish depth, occlusion or a human interaction.

| Method on 5,000 validation photos | True match vs. difficult negative AUC | nDCG@10 | Recall@10 |
| --- | ---: | ---: | ---: |
| Frozen SigLIP2-B/16, whole image | 0.475 | 0.069 | 0.027 |
| Independent clauses, same predicted boxes | 0.510 | 0.457 | 0.167 |
| Shared object, same predicted boxes | 0.688 | 0.492 | 0.199 |

AUC is the probability of ranking a judged positive above a difficult negative, awarding half credit for a tie and averaging across the 24 queries. The shared-object rule removed support for 110 of 216 previously supported negative query–photo combinations. It also lost 56 of 569 supported positives. Its AUC gain was 0.177, with a paired 95% interval of 0.129 to 0.243. The nDCG@10 gain of 0.035 had an interval of −0.032 to 0.159.

The sample contains 791 positive and 304 difficult negative query–photo judgments. Every query involves a chair or a dining table. The interval resamples 13 noun groups on a fixed gallery, with some photos appearing in multiple groups. It measures uncertainty for this particular test. The group of 24 does not cover every relation or COCO category. [Frozen queries and photo judgments](results/scenes/real-protocol.json) · [Validation results by query](results/scenes/real-validation.json)

The SigLIP2 reference ranks every photo by its similarity to the same query expressed as a full sentence. Its lower scores on these fixed queries measure how much a global embedding misses when the relevant distinction is which instance satisfies a clause. [Frozen SigLIP2 scores](results/scenes/real-siglip2.json) · [Paired comparison](results/scenes/real-siglip2-comparison.json)

## Scaling the searchable gallery

The expanded gallery combines the 5,000 COCO 2017 validation photos with all 118,287 COCO 2017 training photos. The 19,336,861,798-byte training archive matched its reference SHA-256, and its filenames matched the complete set of training annotation IDs. The HPC processed original pixels in eight disjoint shards. The browser serves local previews with a maximum edge of 384 pixels for training photos and full-resolution local copies for validation photos. Full-resolution training originals remain on the HPC. The original retrieval experiments used a 5,000-photo validation embedding index. The expanded demo adds TinyCLIP embeddings computed from the 118,287 training previews. [Archive verification](results/scenes/train-archive.json)

We kept the 24 validation queries fixed and applied the same annotation rules to every added photo. The added photos include 16,079 positive and 6,061 difficult negative query–photo combinations. Treating these photos as unjudged distractors would penalize correct results. The detector was trained on COCO training images, so the pooled experiment measures behavior at gallery scale and carries training exposure. We also track whether the original validation positives stay in the top ten as the gallery grows.

| 123,287-photo gallery | AUC | nDCG@10 | Recall@10 of pooled positives | Recall@10 of original validation positives |
| --- | ---: | ---: | ---: | ---: |
| Independent clauses | 0.500 | 0.540 | 1.35% | 1.61% |
| Shared object | 0.694 | 0.640 | 1.54% | 2.31% |

The more stringent rule raised pooled AUC by 0.194 (paired interval 0.165–0.247). It also raised nDCG@10 by 0.100 (0.011–0.223). The fraction of original positives recovered in ten results dropped from 19.90% to 2.31% as more qualifying photos competed for those places. [Expanded results by query](results/scenes/real-expanded.json)

Of the 240 top-ten positions across all queries, 151 contained judged positives with shared-object scoring, compared with 131 under independent scoring. Of the 151 matches, 140 came from the added training split.

### Search latency and storage

On eight fixed queries, twelve repetitions per query, the expanded index took 4.81 ms median and 32.96 ms p95 for a warm top-ten search including serialization of the boxes. Exhaustively checking assignments over the same noun-posting candidates took 15.44 ms median and 285.60 ms p95. The ordered IDs, scores and witness boxes matched for every measured request. These times exclude network transfer, photo loading and rendering. Concurrent local workloads were uncontrolled. [Timing and protocol on 5,000 photos](results/scenes/scale-validation.json) · [Timing and protocol on 123,287](results/scenes/scale-expanded.json)

The running browser served the dog/person/bicycle and cup/bottle examples in 5.21 ms median and 7.47 ms p95 over 50 warm sequential loopback requests, timed through JSON decoding. Chrome loaded both top-ranked training photos from the local archive and displayed all three evidence boxes. The dog example matches a cyclist out with a dog and a second bicycle parked on his right. [Browser check](results/scenes/expanded-browser.json) · [HTTP timing samples](results/scenes/expanded-http.json)

The 19.73 MB index file stores 11.84 MB of packed region records (96 bytes per photo). The in-memory postings add 1.70 MB, alongside image IDs, category labels and runtime overhead. Separately, the 118,287 offline previews occupy 2.39 GB. Data processing used a total of 43 minutes and 49 seconds on a single 24 GB GPU slice per job. [Artifact sizes and checksums](results/scenes/gallery-verified.json) · [Compute record](results/scenes/compute.json)

## Controlled changes to a photograph

The original benchmark consists of photographic composites assembled from attributed COCO cutouts and backgrounds. In each pair one cutout moves. Both images retain the same objects. The generator records the foreground masks, and a pixel audit checks that every changed pixel falls within the moved mask at one of its two positions. The 30 source blocks keep all photos used in one block together. Six blocks are for development and 24 are held out. These are newly assembled scenes made with existing photos.

The first design had a shortcut. With access to the foreground boxes, a scorer that preferred the more centrally arranged scene could solve all 120 held-out “between” pairs without reading the object labels. We retained that version as an exploratory result. The revised benchmark pairs each example with a second query whose correct answer is reversed while foreground assets, sizes and positions stay fixed. This explicitly tests whether the query changes the answer. Real photos provide a separate measure of performance outside the renderer.

The revised design uses 583 source photos and 150 pairs of opposing questions. The held-out set has 240 edited pairs making 120 opposing-question trials. Across all 300 pairs, geometry-only scorers using the unweighted or area-weighted foreground centroid both score 50% with half credit for ties. Matching a renderer label from the original object boxes checks the construction. End-to-end retrieval must find the objects in the finished pixels. [Design and manifest checksum](results/scenes/balanced-design.json) · [Pixel and geometry audit](results/scenes/balanced-audit.json)

![Two questions about one cup moving between two teddy bears or between two trucks](results/scenes/balanced-twin.png)

Only the outlined cup moves within each row. The left arrangement puts it between the teddy bears. The right arrangement puts it between the trucks. The match labels give the ground truth. [Original photographers and licenses](results/scenes/balanced-twin-credits.json)

On the 240 held-out pairs, we count a strict win only when the correct photo gets a higher score. A system can tie by finding neither scene. Reporting wins, ties and losses keeps these failures visible.

| Input and method | Wins | Ties | Losses | Both opposing questions correct (of 120) |
| --- | ---: | ---: | ---: | ---: |
| Renderer boxes, shared object | 240 | 0 | 0 | 120 |
| Renderer boxes, independent clauses | 120 | 120 | 0 | 60 |
| Faster R-CNN, shared object | 16 | 223 | 1 | 1 |
| Faster R-CNN, independent clauses | 14 | 221 | 5 | 1 |
| OWLv2, shared object | 64 | 175 | 1 | 14 |
| OWLv2, independent clauses | 51 | 173 | 16 | 6 |
| SigLIP2-B/16, whole image | 123 | 0 | 117 | 29 |

Faster R-CNN found enough instances of the queried classes in both images of only 18 pairs. The shared-object scorer won 14 of those 18. It localized all five pasted objects in both images of only two pairs, using class agreement and an IoU of at least 0.5. The unconditional strict-win gain over independent clauses was 0.83 percentage points, with a source-block bootstrap interval of −0.83 to +2.50 points. SigLIP2 scored 51.25% with a 46.25–56.25% interval. These figures distinguish a working spatial scoring rule from the difficulty of finding every object in the edited photos. [Scores and uncertainty](results/scenes/balanced-fasterrcnn.json) · [All held-out predictions](results/scenes/balanced-fasterrcnn-pairs.jsonl)

Changing the detector improved coverage. We ran frozen OWLv2 on the held-out photos with the same fixed list of 80 COCO nouns for every image, confidence threshold 0.10 and per-class IoU suppression at 0.50. It supplied the required classes in both photos of 68 pairs. The shared-object rule added 13 strict wins over independent clauses, all on same-witness questions. The paired gain was 5.42 percentage points (95% interval 2.50–8.33). Compared with Faster R-CNN under the same binding rule, OWLv2 gained 20.00 points (13.75–26.67). Awarding half credit for ties changes the accuracy to 63.13% for OWLv2 and 53.13% for Faster R-CNN. Strict wins remain the primary comparison. OWLv2 is a benchmark experiment. The live gallery uses Faster R-CNN. [OWLv2 scores and uncertainty](results/scenes/balanced-owlv2.json) · [Detector comparison](results/scenes/balanced-detector-comparison.json)

## Reproduction

Install the project with `uv sync --locked --extra relations`. The ordinary caption demo and validation photo download are documented in the [README](../README.md). Use a verified COCO train archive and the pinned TorchVision MobileNet V3 Large FPN checkpoint. Keep train data, learned weights, intermediate detections and archives under your local data directory. The image server accepts either the original train ZIP or a smaller JPEG preview ZIP with the same member names. [COCO training archive](https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip) · [Detector weights](https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth)

The following shell example runs one pass over every training photo. Set `train_zip` and `weights` to the input files and choose a fresh output directory. The validation detections use the same checkpoint, as described in the [two-object experiment](relationship-search.md).

```sh
out=data/local/reproduction/scenes
mkdir -p "$out"
uv run python scripts/prepare_scene_gallery.py --archive "$train_zip" \
  --manifest-dir "$out/members" --shards 8
for manifest in "$out"/members/train-*.json
do
  shard=$(basename "$manifest" .json)
  uv run python -m cir.scene_archive_detect --archive "$train_zip" \
    --members "$manifest" --strip-prefix train2017 --weights "$weights" \
    --device cuda --output "$out/$shard-detections.jsonl" || exit 1
done
uv run python -m cir.scene_index \
  --detections data/local/relations/hpc-coco/detections.jsonl "$out"/train-*-detections.jsonl \
  --output "$out/expanded.npz"
uv run python -m cir.scene_eval score --protocol reports/results/scenes/real-protocol.json \
  --index "$out/expanded.npz" --pooled --output "$out/pooled.json"
uv run python -m cir.scene_balanced_composites --output "$out/composites"
uv run python -m cir.scene_balanced_composites --audit --output "$out/composites"
```

To reproduce the held-out composite comparison, use the pinned SigLIP2 and OWLv2 checkpoints from the two-object experiment. The annotation archive supplies the same 80 class names for every OWLv2 image.

```sh
manifest="$out/composites/manifest.jsonl"
uv run python -m cir.relation_detect --images "$out/composites" --weights "$weights" \
  --device cuda --output "$out/fasterrcnn.jsonl"
uv run python -m cir.scene_composite_eval siglip --manifest "$manifest" --device cuda \
  --model data/local/relations/models/siglip2 --output "$out/siglip2.npz"
uv run python -m cir.scene_composite_eval owl --manifest "$manifest" --device cuda \
  --model data/local/relations/models/owlv2 --output "$out/owlv2.jsonl"
for method in fasterrcnn owlv2
do
  uv run python -m cir.scene_composite_eval score --manifest "$manifest" \
    --detections "$out/$method.jsonl" --dense "$out/siglip2.npz" --output "$out/$method-results"
done
```

After preparing the scene index and preview ZIP, extend the validation embedding index once. This gives description, relationship and whole-scene search access to the same 123,287 photos.

```sh
uv run python -m scripts.expand_description_index
uv run python -m cir serve --model data/local/tinyclip --index-dir data/local/index-expanded \
  --relation-index data/local/relations/coco-spatial.npz \
  --scene-index data/local/whole-scenes/expanded.npz \
  --scene-images data/local/whole-scenes/train2017-previews.zip --port 8002
```

## Transfer, reranking and grounding

The VOC experiment excludes four test photos with Flickr IDs shared with COCO, leaving 4,948. All 24 queries selected using VOC annotation support and diversity enter the first analysis. The second carries the original 24 COCO programs over verbatim. Seventeen have both positives and disconnected foils. On the first panel shared binding raises foil AUC from .435 to .794 and nDCG@10 from .374 to .499. On the second it raises foil AUC from .572 to .651 and lowers nDCG@10 from .336 to .265. The paired intervals for both literal-transfer differences include zero. [Selection and judgments](results/transfer/voc-protocol.json) · [Full-gallery results](results/transfer/transfer-fasterrcnn.json) · [Literal transport](results/transfer/transfer-literal.json)

Matching a photo and grounding the explanation have separate judgments. Among 113 annotation-positive COCO top-ten results, the displayed boxes match a complete annotated chain in 44. Another 44 have a compatible assignment elsewhere in the same retained slots. On VOC these counts are 59 displayed and 22 alternative out of 90 positive results. The audit uses all 24 queries in each gallery, keeps repeated appearances under different queries, and allows any eligible annotated chain. [COCO assignments](results/transfer/witness-alternatives-coco.json) · [VOC assignments](results/transfer/witness-alternatives-voc.json)

Obtain the original VOC 2007 test archive from the dataset authors. The expected SHA-256 is in the source manifest. The commands below assume the extracted VOC2007 directory and an index made from the original JPEGs. The detector provenance records the checkpoint hash, inference settings and exact gallery-building commands. Use a new output directory for each independent run. Keep original photographs and model snapshots local. [VOC release](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/) · [Archive manifest](results/transfer/voc-source.json) · [Detector commands](results/transfer/transfer-detector-provenance.json)

```sh
study=reports/results/transfer
voc=data/local/transfer-study/VOCdevkit/VOC2007
index=data/local/transfer-study/voc-fasterrcnn.npz
run=$(mktemp -d)
uv run python -m cir.voc_transfer --voc "$voc" --output "$run/voc.json"
uv run python -m cir.voc_transfer --voc "$voc" --transport-from "$run/voc.json" --output "$run/transport.json"
uv run python -m cir.scene_transfer --index "$index" --protocol "$run/voc.json" \
  --report "$run/full.json" --judged "$run/judged.json"
uv run python -m cir.scene_transfer --index "$index" --protocol "$run/transport.json" \
  --report "$run/literal.json" --literal
uv run python -m cir.scene_transfer_dense dense --protocol "$run/voc.json" --images "$voc/JPEGImages" \
  --device mps --matrix "$run/scores.npz" --output "$run/dense.json" \
  --transport "$run/transport.json" "$run/transport.npz" "$run/dense-literal.json"
uv run python -m cir.scene_backoff gallery --index "$index" --protocol "$run/voc.json" \
  --matrix "$run/scores.npz" --output "$run/dense-tiebreak.json"
```

For the top-ten witness audit, use the **screened** index from the same detections so that the four excluded IDs cannot be returned by the ordinary search endpoint. To reconstruct it with the project's file format, retain detection rows whose photo IDs occur in the frozen gallery list before packing.

```sh
uv run python - "$run/voc.json" data/local/transfer-study/voc-detections.jsonl "$run/screened.npz" <<'PY'
import json, sys
from pathlib import Path
from cir.scene_index import SceneIndex

protocol, detections, output = map(Path, sys.argv[1:])
allowed = set(json.loads(protocol.read_text())["gallery_ids"])
with detections.open() as stream:
    rows = (json.loads(line) for line in stream)
    SceneIndex.build(row for row in rows if int(Path(row["image_id"]).stem) in allowed).save(output)
PY
uv run python -m cir.witness_audit --index "$run/screened.npz" --protocol "$run/voc.json" \
  --voc "$voc" --output "$run/witness.json"
uv run python -m cir.witness_alternatives --index "$run/screened.npz" --selected "$run/witness.json" \
  --voc "$voc" --output "$run/alternatives.json"
```

For the cross-encoder comparison, use Qwen/Qwen3-VL-Reranker-2B at revision `4bd860ac4f15ad1897a214615cccc700f8f71818`. Obtain the complete snapshot, including the reranker-specific chat template. The default relevance prompt and candidate list are identical across all full-query runs. The noun control removes relational words while preserving object identities and multiplicities. SigLIP2 and the geometry methods rank the same candidates. Use both score columns for precision sensitivity. [Pinned model files](results/transfer/vlm-model.json) · [Candidate policy](results/transfer/voc-candidates-policy.json) · [Candidate comparison](results/transfer/voc-candidates-comparison.json)

```sh
qwen=data/local/transfer-study/qwen
composites=data/local/whole-scenes/composites-balanced
uv run python -m cir.scene_vlm_rerank --model "$qwen" --device mps --images "$voc/JPEGImages" \
  --voc-candidates "$study/voc-candidates.json" --journal "$run/voc-vlm.jsonl" --output-prefix "$run/voc-vlm"
uv run python -m cir.scene_vlm_rerank --model "$qwen" --device mps --images "$voc/JPEGImages" \
  --voc-candidates "$study/voc-candidates.json" --noun-only --journal "$run/voc-vlm-nouns.jsonl" \
  --output-prefix "$run/voc-vlm-nouns" --full-voc-report "$run/voc-vlm.json"
uv run python -m cir.scene_transfer_dense compare --candidates "$study/voc-candidates.json" \
  --detector "$study/voc-candidates-detector.json" --dense "$study/voc-dense-candidates.json" \
  --journal "$run/voc-vlm.jsonl" --output "$run/comparison.json"
uv run python -m cir.scene_vlm_rerank --model "$qwen" --device mps --images "$composites" \
  --manifest "$composites/manifest.jsonl" --journal "$run/composite-vlm.jsonl" \
  --output-prefix "$run/vlm-composite" --baseline reports/results/scenes/balanced-owlv2-pairs.jsonl
uv run python -m cir.scene_backoff pairs --rows reports/results/scenes/balanced-owlv2-pairs.jsonl \
  --qwen "$run/vlm-composite-pairs.jsonl" --output "$run/combined.json"
```

For the language census, obtain the annotations and split files from the authors' Flickr30k Entities repository at commit `68b3d6f12d1d710f96233f6bd2b6de799d6f4e5b`. Then run `uv run python -m cir.scene_language_audit --source "$flickr_annotations" --output-dir "$run/language"`. The automatic census can be regenerated; the saved semantic review is a single model's assessment. [Source annotations](https://github.com/BryanPlummer/flickr30k_entities) · [Language protocol](results/transfer/language-protocol.json) · [Semantic assessment](results/transfer/language-semantic-verification.json)

For the exploratory explanation selector, a single category-independent logistic fit uses 813,864 ordered detector triples from a source-screened COCO train sample. On identical photo results it raises the number of annotation-confirmed triples from 44 to 59 of 240 on COCO and from 59 to 71 of 240 on VOC. The confidence-product control gives 51 and 53. The originally selected triples are preserved in the audit alongside the new predictions. [Fit specification](results/transfer/witness-rerank-design.json) · [Weights, feature scaling and training sample](results/transfer/witness-rerank-model.json) · [COCO per-hit decisions](results/transfer/witness-rerank-coco.json) · [VOC per-hit decisions](results/transfer/witness-rerank-voc.json)

```sh
mkdir "$run/selector"
cp "$study"/witness-*.json "$run/selector/"
uv run python -m cir.witness_rerank train --out "$run/selector"
uv run python -m cir.witness_rerank evaluate --out "$run/selector"
uv run python -m cir.witness_rerank photo-sensitivity --out "$run/selector"
```

The selector's primary intervals resample query noun groups. A post hoc check reused one weight per distinct photograph wherever it appeared and kept all queries fixed. It gave intervals of +3.08 to +9.87 percentage points for COCO and +2.46 to +7.85 for VOC. [Shared-photo sensitivity](results/transfer/witness-rerank-photo-sensitivity.json)

On the 240 source-separated composite pairs, Qwen's float32 margin makes 114 strict correct decisions and solves both questions in 27 of 120 opposing-query twins. Its native probabilities give 111 correct, nine tied and 120 incorrect preferences. Using the Qwen margin to break tied shared-assignment OWLv2 scores gives 143 correct and 48 correct twins. The corresponding SigLIP2 tie-break gives 152 correct and 48 correct twins. These are paired decisions on a controlled renderer. [Qwen predictions](results/transfer/vlm-composite.json) · [Qwen tie-break](results/transfer/backoff-owlv2-qwen.json) · [SigLIP2 tie-break](results/transfer/backoff-owlv2-siglip2.json)

On the matched eight-query VOC panel, Qwen scored .557 foil AUC and .440 nDCG@5 with the full spatial request. With only object names and counts the corresponding scores were .435 and .351. The .122 AUC difference has a descriptive two-sided sign-flip reference of .125 across the eight noun groups. [Full versus noun-only results](results/transfer/vlm-voc-noun.json)

The new VOC detector pass used 98 seconds on one 24 GB HPC GPU slice. Qwen ran locally on an Apple M4. After model loading, the 480 composite scores took 608.2 seconds in a single-image batch. These are offline measurement costs. [Detector provenance](results/transfer/transfer-detector-provenance.json) · [Reranker environment and commands](results/transfer/vlm-model.json) · [Output audit](results/transfer/vlm-audit.json)
