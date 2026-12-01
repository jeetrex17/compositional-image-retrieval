# Where does text-to-image retrieval break down?

**Local experiment, 1 December 2026.** Can a second model improve the first photo returned for a description? On 128 fixed queries against all 5,000 COCO validation photos, TinyCLIP ranked the source photo first 37 times. Rescoring its top ten candidates with BLIP raised that count to 59. A training-data audit found that 93 of the 128 target photos appear in BLIP’s published COCO training split. The results below distinguish those targets and show where the first stage limits retrieval.

## Does reranking help search a real gallery?

We sampled 128 distinct source photos uniformly without replacement (seed 2026), then sampled one caption per photo. We froze the caption IDs before scoring. For each description, TinyCLIP retrieved ten photos by exact cosine similarity from the full gallery. BLIP’s image–text matching head scored those ten photos and sorted them by match probability. Equal scores kept their first-stage order. All 128 queries count toward recall, including every first-stage miss.

| Source photo retrieved | TinyCLIP | TinyCLIP + BLIP | Paired change in percentage points (95% interval) |
| --- | ---: | ---: | ---: |
| Top 1 | 37/128 (28.91%) | 59/128 (46.09%) | +17.19 [+9.38, +25.00] |
| Top 5 | 59/128 (46.09%) | 76/128 (59.38%) | +13.28 [+7.81, +19.53] |
| Top 10 | 80/128 (62.50%) | 80/128 (62.50%) | Fixed by shortlist membership |

At rank one, BLIP corrected 25 misses and displaced three correct results. The first stage missed 48 targets entirely, so the best possible top‑1 recall for any reranker of these ten candidates was 62.50%. The intervals use 2,000 paired bootstrap resamples of the 128 queries. This run took 271 seconds to score 1,280 candidate pairs, including first-stage search and image loading, on the local Mac under concurrent load. An isolated serving-latency benchmark would answer a different question. [Summary](results/shortlist.json) · [Fixed protocol](results/shortlist-protocol.json) · [Per-query IDs, ranks and scores](results/shortlist-queries.jsonl)

## Standard caption retrieval and gallery size

The full COCO 2017 validation run used all 25,014 captions and all 5,000 photos. Exact cosine search returned the annotated source photo in the top 1, 5 and 10 for **22.50%, 45.85% and 58.21%** of captions respectively. Other photos might also satisfy a caption. This metric credits only the annotated source.

To isolate the cost of adding distractors, we sampled 1,000 target photos without replacement (seed 2026) and kept all 5,003 of their captions fixed. We ranked all 5,000 photos once per caption and filtered that ordering for the smaller gallery, keeping ties consistent. Each added distractor can only preserve or worsen the paired photo's rank. The table measures the size of that penalty.

| Metric | 1,000 photos | 5,000 photos, same captions | Change in percentage points (95% interval) |
| --- | ---: | ---: | ---: |
| Recall@1 | 41.26% | 23.35% | −17.91 [−19.27, −16.49] |
| Recall@5 | 71.88% | 46.11% | −25.76 [−27.39, −24.23] |
| Recall@10 | 84.15% | 58.52% | −25.62 [−27.21, −24.03] |

Intervals use 2,000 paired bootstrap draws over source photos, keeping their captions together. They describe uncertainty conditional on these galleries. The study uses one sampled gallery and exact FAISS search. It leaves production indexing costs, latency and approximate search for a separate systems experiment.

## Compositional matching on BiVLC

Each trial supplies two images and two captions. Text-to-image accuracy requires **both** captions to select their respective image. Image-to-text reverses the direction. Group accuracy requires all four decisions to be correct. A tied decision fails. We scored all 2,933 official test trials with frozen TinyCLIP. The 95% intervals resample the 1,161 unique source photos 2,000 times (seed 2026), keeping trials from the same photo together. [Official BiVLC dataset](https://huggingface.co/datasets/imirandam/BiVLC)

| Task | Correct trials | Accuracy | 95% interval |
| --- | ---: | ---: | ---: |
| Text to image | 1,316 / 2,933 | 44.87% | 42.72–46.94% |
| Image to text | 2,042 / 2,933 | 69.62% | 67.86–71.49% |
| Both directions | 1,211 / 2,933 | 41.29% | 39.18–43.39% |

On object replacements, TinyCLIP succeeded on 825/1,200 text-to-image trials (68.75%). It succeeded on 104/462 relation replacements (22.51%), 24/278 attribute swaps (8.63%) and 8/81 object swaps (9.88%). These are descriptive slices of different examples. BiVLC includes edited images. All 1,161 original source photos also occur in our COCO gallery, so the two benchmarks test different questions on overlapping imagery. We did not audit TinyCLIP’s pretraining corpus.

## Does a second model improve compositional matching?

Before scoring, we sampled 20 trials uniformly without replacement from each of the seven BiVLC edit categories (seed 2026). Frozen BLIP, an image–text matching model fine-tuned on Flickr30K, and TinyCLIP scored the same 140 trials from 135 source photos. Each edit category contributes equally here. The full benchmark above weights categories by their frequency. [BLIP checkpoint](https://huggingface.co/Salesforce/blip-itm-base-flickr)

| Strict accuracy on the balanced panel | TinyCLIP | BLIP | Difference in percentage points (paired 95% interval) |
| --- | ---: | ---: | ---: |
| Text to image (primary) | 27.14% | 50.71% | +23.57 [+15.00, +32.86] |
| Image to text | 53.57% | 63.57% | +10.00 [+1.41, +19.29] |
| Both directions | 25.71% | 43.57% | +17.86 [+9.29, +26.43] |

For text to image, BLIP corrected 43 TinyCLIP failures and lost 10 trials that TinyCLIP got right. Both succeeded on 28 and failed on 59. Paired bootstrap resampling within edit categories keeps the panel balanced. A sensitivity analysis clustering by source photo gives a primary interval of +14.21 to +32.80 points. These comparisons include differences in model architecture, training data and objectives. BLIP’s published pretraining configuration includes the COCO Karpathy training split. We checked its source image IDs against this study below. [BLIP training configuration](https://github.com/salesforce/BLIP/blob/main/configs/pretrain.yaml) · [Pretraining data, Table 15](https://arxiv.org/pdf/2201.12086)

Both candidate images are supplied in this panel. [Panel results](results/bivlc-panel.json) · [Frozen trial IDs](results/bivlc-panel-selection.json)

## How much of the evaluation overlaps BLIP’s training data?

We joined the numeric COCO image IDs against the 113,287 distinct photos in the authors’ Karpathy training manifest. It contains **3,799/5,000** gallery photos and **903/1,161** unique BiVLC source photos. The table counts correct queries or trials within each group. These exploratory splits were computed after the main experiments and have different mixes of captions and edit types. [BLIP training manifest source](https://github.com/salesforce/BLIP/blob/main/data/coco_karpathy_dataset.py)

| Outcome by target photo | In COCO training manifest | Absent from this manifest |
| --- | ---: | ---: |
| COCO first result correct, TinyCLIP → reranked | 21 → 35 of 93 queries | 16 → 24 of 35 queries |
| BiVLC both captions correct, TinyCLIP → BLIP | 33 → 55 of 108 trials | 5 → 16 of 32 trials |

Reranking helped in both observed COCO groups. Only 35 sampled target photos were absent from this manifest, and an absent target can still compete against listed candidates. Other pretraining sources could contain duplicates. These numbers cannot establish how well the method generalizes to entirely unseen photos.

## Can horizontal flipping help with left and right?

We selected pairs of real COCO photos in which the same two object categories appear in opposite horizontal orders. Each category had to occur once, be noncrowd, cover at least 1% of image area by its annotated mask, and have its bounding box fully inside the central square seen by the encoder. A gap of at least 2% of image width had to separate the boxes. Matching used seed 2026, disjoint photos and a cap of ten pairs per category combination. The filters were fixed before scoring. Of 5,000 photos, 95 had an eligible ordering. Only seven category combinations contained both orders, yielding eight pairs.

For each photo we averaged two cosine scores, one for the original photo and caption, and one for the mirrored photo and caption with the two nouns reversed. Both original and adjusted rankings matched both captions to their correct photos on **0/8** trials. In the reverse direction the original matched both photos to their captions on 3/8 trials, and the adjusted score on 1/8. With eight pairs the 95% Wilson interval for either primary accuracy spans 0–32.4%. This experiment provides no observed gain and leaves substantial uncertainty.

In all eight trials, both prompts picked the same photo. That gives 8/16 correct individual decisions and 0/8 correct pairs. For example, COCO photo 536073 has a bottle left of a cup. Photo 530146 has the reverse order. TinyCLIP preferred photo 536073 for both prompts. Reversing the nouns changed the original cosine scores for the first photo from 0.407 to 0.397 and for the second from 0.263 to 0.269. Those changes were too small to reverse the image ranking. The scenes differ in other ways, so this example cannot isolate what caused the preference.

## Reproduction

Run the TinyCLIP setup in the README from the project root. Use the same relative checkpoint path when building and querying its index. The run used Apple Silicon (MPS) for the encoder and CPU FAISS for exhaustive search. Re-encoding 32 randomly sampled photos gave a minimum cosine similarity of 0.99999988 to their saved vectors.

```sh
uv run python -m cir eval-coco --model data/local/tinyclip
uv run python -m cir.gallery_trial
uv run python -m cir.spatial_trial
```

Machine-readable results include [full COCO recall](results/coco-full.json), the [gallery comparison](results/gallery-size.json), [all seven BiVLC edit categories](results/bivlc.json) and the [spatial diagnostic](results/spatial.json).

For the full BiVLC trial-level predictions and source-cluster intervals, create a fresh output name under an existing directory. The analysis command fetches and verifies the two pinned data shards.

```sh
uv run python -m cir.bivlc_analysis score data/local/bivlc-predictions.jsonl --model-dir data/local/tinyclip
uv run python -m cir.bivlc_analysis summarize data/local/bivlc-predictions.jsonl
```

To reproduce the BLIP comparison, download the pinned checkpoint once. Run from the project root and choose a fresh panel output directory for each run.

```sh
uv run python - <<'MODEL'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Salesforce/blip-itm-base-flickr",
    revision="a492fd8ed0b301706ddd08a251a5574f959416ca",
    allow_patterns=["config.json", "preprocessor_config.json", "vocab.txt", "tokenizer.json",
                    "tokenizer_config.json", "special_tokens_map.json", "pytorch_model.bin"],
    local_dir="data/local/blip-flickr",
)
MODEL
uv run python -m cir.bivlc_panel --blip data/local/blip-flickr --output data/local/research/panel-reproduction
uv run python -m cir.shortlist_trial --reranker data/local/blip-flickr --output data/local/research/shortlist-reproduction
```

The split audit accepts outputs from those runs. The following command uses the COCO training manifest referenced by the BLIP authors. It prints the file digest and overlap counts. The reported run used digest `aa31ac474cf6250ebb81d18348a07ed8` (MD5). [Source-overlap audit](results/split-audit.json)

```sh
curl -fL https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_train.json \
  -o data/local/coco_karpathy_train.json --no-clobber
uv run python -m cir.split_audit \
  --train-manifest data/local/coco_karpathy_train.json \
  --gallery data/local/coco/annotations/captions_val2017.json \
  --bivlc data/local/bivlc-predictions.jsonl \
  --panel data/local/research/panel-reproduction/predictions.jsonl \
  --shortlist data/local/research/shortlist-reproduction/queries.jsonl
```

The gallery run writes image IDs, per-caption ranks and a summary to a fresh directory under `data/local/measurements`. The spatial run saves every pair of photo IDs, both prompts and all score matrices under `data/local/research`. The local study used TinyCLIP revision `a2a8c6eaa2549ad66eb7c31b85022bf58273a26c` and BiVLC revision `618ad54047c6bc3807226ce15de6b5ca027c4255`. TinyCLIP weights SHA-256 was `9339ee3d736344d0ddcaa6c03edc9f89688f08caaea5401220885233da726fcc`. [TinyCLIP model card](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M)

For an HPC rerun, stage the COCO archives, extracted validation data, checkpoint, and full index at the same relative paths. Prepare a Linux environment with the project dependencies and CUDA-enabled PyTorch. From the project root on the cluster, `sbatch scripts/hpc_research.sbatch` requests one RTX 6000 MIG slice and runs the two COCO comparisons offline. Supply the lab-assigned Slurm account via `sbatch --account=ACCOUNT scripts/hpc_research.sbatch` if required. Set `CIR_PYTHON` to use a prepared interpreter outside `.venv`. Each job creates a separate output directory. This template was syntax-checked locally. The reported experiments ran locally.
