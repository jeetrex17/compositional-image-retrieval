# Relationship search under an index budget

**Main result.** On the 5,000-photo COCO gallery, object boxes with directional scoring reached 0.873 reversal AUC, versus 0.502 for the frozen SigLIP2-B/16 global embedding. On a separate controlled gallery, eight selected open-vocabulary object pairs per image retrieved the labeled photo first for 369/410 captions. These benchmarks cover different photos, ontologies and detection models.

The question is whether retaining a few selected pairs of objects is better than retaining independent boxes and joining them at search time. We froze a COCO benchmark before reading detector predictions, then tested a second question about serving the winning representation: how much work can be moved from the query to index construction?

## Searching 5,000 real photos

The offline detector is a frozen, COCO-supervised Faster R-CNN with a MobileNetV3-Large FPN backbone. We kept detections with confidence at least 0.20, up to 24 per photo. At query time the system knows the two category names and a direction. It scores two distinct detections by their geometric-mean confidence times their signed center separation, normalized by mean width or height and clipped to [0, 1]. A successful match returns the supporting boxes. Left, right, above and below refer to positions in the image plane. Detecting one object in front of another or deciding which actor is chasing the other requires different evidence. [Torchvision checkpoint](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn.html)

A box occupies six bytes for class, confidence and four coordinates. We tested two preselected storage policies at **96 bytes per image**. One retains the sixteen highest-confidence boxes. The other selects eight pairs from up to 24 detections, favoring high confidence and one pair per distinct unordered class combination before filling spare slots. We tested a third baseline that uses the same stored boxes and ignores their positions. These comparisons include the effects of selection and compression. Gallery IDs, vocabulary and search accelerators are accounted for separately.

The relevance judgments came exclusively from the COCO validation annotations. For a category pair to qualify, both objects had to occur once, be noncrowd, each cover at least 1% of the frame by mask area, and have a gap of at least 2% along the query axis. We required three or more annotated positive photos in **each** orientation. This left 17 noun pairs, 34 directed queries, and 189 query–photo matches across 159 photos. Only horizontal pairs met the threshold. Every query ranked all 5,000 photos. Unjudged photos receive zero relevance, so valid results in crowded scenes can be penalized. The reversal AUC directly compares known positives with photos containing the same objects in the opposite order, counting score ties as half a win. [Frozen protocol](results/relations/coco-protocol.json) · [Judgments](results/relations/coco-judgments.jsonl)

| Representation | nDCG@10 | Set recall@10 | Reversal AUC |
| --- | ---: | ---: | ---: |
| Global TinyCLIP | 0.038 | 0.054 | 0.509 |
| Global SigLIP2-B/16 | 0.082 | 0.100 | 0.502 |
| Objects, ignoring position | 0.229 | 0.245 | 0.500 |
| Eight selected pairs | 0.434 | 0.434 | 0.784 |
| Sixteen regions with spatial matching | **0.441** | **0.449** | **0.873** |

Against SigLIP2-B/16, region matching gained 0.360 nDCG (paired 95% interval 0.248 to 0.463) and 0.371 reversal AUC (0.331 to 0.410). The comparison uses a closed, COCO-trained detector against an open-text global encoder. [Strong global baseline](results/relations/coco-siglip2.json)

The primary paired nDCG difference for selected pairs minus regions was −0.0075 (95% interval −0.0435 to +0.0190). On reversal AUC the difference was −0.0883 (−0.1163 to −0.0593). Intervals use 2,000 paired bootstrap draws over the 17 noun pairs conditional on this gallery. The results favor retaining independent objects for directional discrimination. These frozen metrics rank unsupported rows after scored rows, breaking ties by numeric image ID. The live service returns positive matches with evidence. Restricting evaluation to positive matches gave exactly the same macro nDCG and recall for both spatial approaches on this query set. [Serving-policy comparison](results/relations/coco-serving.json) [Results](results/relations/coco-results.json) · [Per-query metrics](results/relations/coco-query-results.jsonl)

## Making the same rankings fast

For the live service, we compute all positive directed matches for the fixed vocabulary when building the index. Each posting list stores gallery row IDs and scores in rank order. Inverse expressions share evidence, so “dog left of chair” and “chair right of dog” resolve to the same list. When the user asks for boxes, we recover the supporting detections only for the returned photos. This trades build time and memory for faster queries and works for a fixed set of geometric predicates. A fixed gallery with only ten results ever requested could also use a bounded top-ten table. Our lists support retrieval beyond ten.

The speed baseline first intersects two independent noun posting lists and evaluates geometry only for candidate photos. For each of the 34 frozen queries we checked exact agreement against exhaustive scoring, including scores and tie ordering. We timed randomly interleaved in-memory calls that return and copy up to ten positive image IDs and scores. We excluded encoding, evidence reconstruction, JSON, transport and image rendering. These are Python/NumPy implementation comparisons on one machine. Rebuilding the index is necessary after changing detections or the scoring rule.

For the region method, noun postings plus geometry need 515,444 numeric bytes. Precomputed spatial postings need 801,550 bytes for rankings alone or 1,281,550 bytes with region geometry for boxes. The experimental web process also retains the alternate 480,000-byte geometry representation. These counts exclude shared image IDs, vocabulary, Python object overhead, temporary build arrays and model weights. [Timing, build cost and footprint](results/relations/postings-first-run.json)

The independent CPU rerun used one allocated Linux core and 100 shuffled repetitions of each query per strategy. Median ranking latency fell from 83.17 to 1.82 µs (45.7×). At p95 it fell from 458.20 to 2.25 µs (203.6×). The Mac run under concurrent workload gave a p95 ratio of 101.0× and higher absolute latency. Materialization took 177 ms on the HPC CPU versus 8.8 ms to build noun postings. A separate loopback HTTP test on the Mac measured 7.02 ms median and 27.70 ms p95 over 170 measured requests, including JSON decoding and both evidence boxes, excluding image downloads. All 204 requests including warm-up agreed with exhaustive ranking and box recovery. [HPC ranking measurements](results/relations/postings-hpc.json) · [Local HTTP test](results/relations/http-latency.json)

## Can a model reverse the relationship on unfamiliar photographs?

What’sUp provides controlled photographs with rearranged objects. We used all 205 left/right groups from its two controlled subsets (103 in A, 102 in B), making a 410-photo gallery. Every group has two physical arrangements of the same object pair and a caption for each. **Strict pair accuracy** requires each caption to prefer its own photo over the opposite arrangement. **Gallery Recall@1** requires the annotated photo to beat all 409 alternatives. Any additional valid but unannotated image receives no credit. The gallery and the query captions come from the benchmark. Ground-truth box coordinates never enter retrieval. This horizontal retrieval protocol differs from the authors’ complete spatial evaluation. [What’sUp paper](https://openreview.net/pdf?id=RN5KLywTll)

We reproduced the published spatial-moment approach for SigLIP2-B/16: a signed left-to-right pooling of visual patch features, queried by the difference between the two noun embeddings. On subset A, the authors’ original scaling and individual decision protocol reproduced their reported **189/206**. Our full-gallery variant combines normalized native and moment scores using two scale factors derived without target labels from the full query–gallery matrix. Those scales depend on the query distribution. The uncalibrated moment alone provides a useful control. [Authors’ implementation and settings](https://github.com/mahdims/vl-spatial-moment/tree/309d1c7903d3fc3f60f21911f88989ffff677b20) · [Authors’ published subset-A counts](https://github.com/mahdims/vl-spatial-moment/blob/309d1c7903d3fc3f60f21911f88989ffff677b20/code/cluster/results/sketch_siglip2-b.json)

| SigLIP2-B/16, matched FP32 inference | Both directions correct | Source photo first out of 410 | Source in top 10 |
| --- | ---: | ---: | ---: |
| Native pooled embedding | 4/205 | 129/410 | 333/410 |
| Published horizontal moment alone | 204/205 | 196/410 | 282/410 |
| Native plus horizontal moment | 204/205 | 242/410 | 337/410 |
| Our 96-byte binary approximation of native and moment | 200/205 | 130/410 | 266/410 |

The compressed method uses a frozen 384-bit random-hyperplane code for each channel and Hamming similarity. Storage is 39,360 bytes for 410 photos plus a shared, regenerable 1,179,648-byte projection. Compression preserved most directional decisions but lost much of the full-gallery ranking gain. Separate FP16 inference gave 5/205 strict pairs for the native model; the FP32 ablation above compares exactly matched features. [All variants, strata and storage](results/relations/whatsup-moment.json)

We also tested a frozen open-vocabulary OWLv2 detector with the same list of 65 nouns for every photo. Using that vocabulary provides benchmark-level information. The indexer never receives the query’s requested direction or the photo’s correct nouns. We used one prespecified OWLv2 localization per prompted noun, retained above its confidence threshold, before packing. Missing localization remains a failure in the strict evaluation. All counts below use the complete 205-group cohort.

| Open-vocabulary retrieval | Both directions correct | Source photo first out of 410 | Source in top 10 |
| --- | ---: | ---: | ---: |
| Objects without direction, 96 bytes/photo | 0/205 | 177/410 | 386/410 |
| Uncompressed top detections with geometry | 200/205 | 339/410 | 402/410 |
| Independent regions, 96 bytes/photo | 200/205 | 367/410 | 402/410 |
| Selected pairs, 96 bytes/photo | 200/205 | **369/410** | 402/410 |
| Equal-weight rank fusion of regions and dense native+moment | **204/205** | 318/410 | 402/410 |

Strict accuracy and full-gallery search reward different behavior. The dense spatial-moment method led on reversals, while the compact detection index retrieved more source photos at rank one. Both packed detection indexes cost 39,360 payload bytes for the gallery. The two additional first-place hits for selected pairs are a small observed difference. The fusion used reciprocal ranks with constant 60, equal midranks for ties and abstention for zero geometry; it improved first-place retrieval over dense native+moment by 18.54 percentage points (paired group 95% interval 14.39 to 22.68), but ranked fewer targets first than geometry alone. This was an exploratory comparison. The only directly reproduced published score is the original subset-A check. [Open-vocabulary results](results/relations/whatsup-grounded.json) · [Per-group evidence](results/relations/whatsup-groups.jsonl) · [Fusion results](results/relations/whatsup-fusion.json)

![Comparison of strict pair accuracy and first-place gallery retrieval across five frozen methods](results/relations/whatsup-comparison.png)

After scoring, we inspected the only official group missed by the uncompressed moment. The photograph labeled “pillow left of chair” shows the pillow on the viewer’s right and vice versa. The local images match the authors’ original archive bytes. The table retains the official labels. This post-hoc observation concerns one group.

## Actions require more than geometry

V-COCO provided a separate test of whether localizing a person and an object helps distinguish two actions involving the same object category. Among the 4,946 official V-COCO test photos, 579 occur in this gallery. We froze 64 disjoint photo pairs across 50 verb-pair/object strata (17 verbs, 23 object categories). Each image had an annotated positive action with the relevant noun and explicit negative labels for the competing verb for all annotated people. These matched photos still differ in scene context. [V-COCO source](https://github.com/s-gupta/v-coco/tree/489cc4db74f2f10ab4b134f67da3874afbf245ab/data)

| Both captions select the correct photo | Correct pairs |
| --- | ---: |
| Whole-photo TinyCLIP | 8/64 |
| Whole-photo BLIP | 22/64 |
| BLIP on predicted person–object crop, with whole-photo fallback | 22/64 |
| Mean of crop and whole-photo BLIP | 23/64 |

The proposed crop fusion fixed five pairs and broke four relative to whole-photo BLIP. The gain was 1.56 percentage points (paired 95% bootstrap interval −7.81 to +10.94). The detector supplied both classes on 107/128 photos. We retained all 21 missing localizations using the full-photo score. We matched the highest-confidence person and object independently, which can select people or objects unrelated to the actual interaction. Of the 128 photos, 94 occurred in BLIP’s published COCO pretraining manifest. The test provides little evidence for improved action recognition. The spatial index uses geometric predicates. [Frozen panel](results/relations/action-panel.json) · [All action scores](results/relations/action-scores.json)

## Open-vocabulary holding search

For “a person holding a pen,” the demo first proposes up to 24 photos by cosine similarity between the full query and each image embedding. OWLv2 reads their pixels and proposes boxes for a hand and the requested object. A person-specific wrist estimate links the hand to its possible holder. The result displays the evidence for that one assignment. Ambiguous ownership or missing evidence can leave a photo out. When an independent indexed detection closely covers the proposed object and strongly favors an incompatible category, the demo withholds that box and reports the disagreement.

The candidate limit applies to pixel inspection. A matching photo elsewhere in the gallery can be missed. Tiny objects, cropping and occlusion also affect the result, especially on the 384-pixel training previews. The holding score ranks estimated contacts in a still image.

In COCO photo 168022, two people sit over one book. A box-overlap rule attached the pen to the observer on the left. The pose-based check links the pen to the right wrist of the writer on the right. It also found the writing hand in photo 22371 and rejected the desk-only pens in photos 480212 and 76731. It missed the writing hands in photos 255483 and 498114. These are six qualitative checks.

To enable this mode, prepare the pinned OWLv2 checkpoint and TorchVision pose weights locally. The COCO captions archive is already present after the validation dataset download.

```sh
uv run --locked --extra relations python - <<'PYMODEL'
from huggingface_hub import snapshot_download
from cir.relation_external import CHECKPOINTS
repo, revision, _ = CHECKPOINTS["owlv2"]
snapshot_download(repo, revision=revision, local_dir="data/local/relations/models/owlv2",
    allow_patterns=["*.json", "*.txt", "model.safetensors"])
PYMODEL
curl -fL --no-clobber https://download.pytorch.org/models/keypointrcnn_resnet50_fpn_coco-fc266e95.pth \
  -o data/local/relations/models/keypointrcnn_resnet50_fpn_coco-fc266e95.pth
uv run --locked --extra relations --extra vocabulary python -m cir serve \
  --model data/local/tinyclip --scene-index data/local/demo-scenes/validation.npz \
  --holding-model data/local/relations/models/owlv2 \
  --holding-captions data/local/coco/downloads/annotations_trainval2017.zip
```

For the expanded gallery, add the holding flags to the full-gallery launch command. The pose checkpoint is loaded from the sibling file shown above or from an explicit `--holding-pose` path. [Expanded gallery setup](whole-scene-search.md#scaling-the-searchable-gallery)

## Open-vocabulary layout search

Enable this path with `--layout-model data/local/relations/models/owlv2` and a text encoder. A server already using `--holding-model` can share its OWLv2 detector. Layout checks alone require no pose weights. Add `--layout-crop-model data/local/relations/models/siglip2` to have SigLIP2 compare each proposed crop with the requested noun phrase before evaluating its position. This is enabled in the local demo.

For “a human next to a potty box,” the search keeps the phrase “potty box” and uses “person” as the detector prompt for “human.” Cosine similarity between the full query and each image embedding selects up to 24 candidate photos. OWLv2 then proposes boxes in each photo. The optional crop check compares support for the phrase with a generic object prompt and checks competing boxes against the full image. If an overlapping indexed detection suggests a different label, that label can rule out the proposal when the surrounding crop and full image both strongly favor it. For example, a dispenser beside a child can have a high detector score for “potty box” even when the toilet elsewhere in the same photo is a better match. For “next to,” two distinct boxes must have facing edges, a small gap relative to image and object size, and limited overlap. A person enclosing an object or two objects across the room can fail this check. “Near” allows a larger gap. These checks describe the two-dimensional photograph.

Left, right, above and below compare box centers in the photograph. These checks also support horizontal “between” and three-object queries that refer to a shared object. Indexed text layouts check the spatial index on a cosine shortlist of up to 256 photos. On both paths, the relation score orders the matches and full-query cosine breaks ties. A returned layout carries the particular boxes used for every role. The candidate limit and detector errors can cause missed matches. The interface reports how many photos it inspected and offers a separate image-similarity search.

## Reproduce the COCO experiments

Set up the COCO photos, official archives, pinned TinyCLIP checkpoint and full gallery index as in the README. On a machine with Torchvision, run the detector below. For Slurm, stage the official validation ZIP, the checkpoint, `cir/relation_detect.py` and `scripts/hpc_relations.sbatch` in a fresh private working directory and submit the script there. It uses one RTX 6000 MIG slice. The job verifies the archive and model digest. The lab run used two CPUs, batch size four and the cluster's CUDA PyTorch 2.12.0 and Torchvision 0.27.0. A first job encountered incompatible cuDNN libraries. The successful job ran CUDA convolutions with cuDNN disabled.

```sh
uv sync --locked --extra relations
mkdir -p data/local/relations/models
curl -fL --no-clobber https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth \
  -o data/local/relations/models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth
uv run --extra relations python -m cir.relation_detect --images data/local/coco/val2017 \
  --weights data/local/relations/models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth \
  --output data/local/relations/detections.jsonl --device cuda --batch-size 4
uv run python -m cir.relation_eval --detections data/local/relations/detections.jsonl \
  --output data/local/relations/coco-replica --save-index data/local/relations/replica.npz
uv run python -m cir.relation_postings_trial --index data/local/relations/replica.npz \
  --queries reports/results/relations/coco-judgments.jsonl --output data/local/relations/timings-replica.json
uv run python -m cir serve --model data/local/tinyclip --relation-index data/local/relations/replica.npz --port 8001
```

The detector completed all 5,000 photos in a 110-second Slurm run including startup. The initial failed attempt lasted 126 seconds. A separate two-second single-core job reproduced the latency comparison on Linux. Benchmark model comparisons outside those jobs used local Apple Silicon.

To run the same strong global baseline after fetching the SigLIP2 assets, run `uv run python -m cir.relation_siglip --core-queries data/local/relations/coco-replica/queries.jsonl --output data/local/relations/siglip2-replica --device cuda`. Its default local snapshot path is `data/local/relations/models/siglip2`.

Use a fresh result directory or filename for each trial. The detector supports resuming an interrupted run with identical settings. For CPU inference, pass `--device cpu`.


## Reproduce the external comparisons

The downloader verifies the pinned What’sUp archives and creates a manifest with opaque IDs. The commands below use the project's frozen model revisions. Choose `mps` on Apple Silicon or `cuda` on a GPU worker. The external evaluator and moment evaluator resolve their pinned checkpoints if a local directory is omitted. The COCO SigLIP2 CLI also accepts a local checkpoint path.

```sh
uv run python -m cir.relation_benchmark --download
work=data/local/relations/whatsup-replica
manifest=data/local/relations/manifest.jsonl
uv run python -m cir.relation_external owlv2 --manifest "$manifest" --work "$work" --device cuda
uv run python -m cir.relation_external siglip2 --manifest "$manifest" --work "$work" --device cuda --batch-size 8
uv run python -m cir.relation_external evaluate --manifest "$manifest" --work "$work"
uv run python -m cir.relation_moment --manifest "$manifest" --output "$work/moment" --device cuda
uv run python -m cir.relation_fusion --manifest "$manifest" --moment "$work/moment/scores.npz" \
  --grounded "$work/results/grounded-scores.npz" --output "$work/fusion.json"
```

The V-COCO action panel can also be replayed directly from the saved trial IDs, official COCO photos, detector output and pinned local checkpoints. See the [earlier study](retrieval-study.md) for the BLIP snapshot.

```sh
uv run python -m cir.action_trial score --plan reports/results/relations/action-panel.json \
  --images data/local/coco/val2017 --detections data/local/relations/detections.jsonl \
  --tinyclip data/local/tinyclip --blip data/local/blip-flickr --device cuda \
  --output data/local/relations/action-replica.json
```
