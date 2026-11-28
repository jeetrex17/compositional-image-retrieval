# Building a State-of-the-Art, Constraint-Aware Image Retrieval System

**Research and engineering plan — 26 October 2026**  
**Status:** Proposed project; no new system or benchmark results are claimed here.  
**Primary task:** Text-to-image retrieval from a fixed gallery.  
**Secondary tasks:** Composed image retrieval (reference image + text), contextual illustration suggestion, and multimodal retrieval (optional extensions).

---

## Executive decision: which dataset and corpus should we use?

**Recommended starting combination:**

1. **MS COCO 2017** — build the first search engine and run standard image–text retrieval baselines on an established collection.
2. **Visual Genome** (and optionally **GQA**) — analyze and, using training-only examples, learn objects, attributes, relations, and multi-step visual structure.
3. **BiVLC** — hold out for a direct text-to-image *compositional* discrimination test; do not train on its test instances.
4. **TREC AToMiC** — add a genuine large-scale, long-context retrieval corpus and TREC judged topics after the local engine and evaluation are correct.
5. **PinPoint** — optional extension to **composed** image retrieval; not a substitute for text-only compositional evaluation.

**Additional diagnostics:** SugarCrepe (mainly image-to-text caption choice), MSCOCO-CCD/Flickr30k-CCD (fine-grained retrieval; verify public data/code availability before committing), MMEB-v2/v3 (generalization), and optionally Flickr30k/Flickr30k Entities (subject to access conditions).

> **Corpus vs. benchmark vs. training dataset are different things.** A *corpus* is the gallery being searched, a *training dataset* supplies supervision for model development, and a *benchmark* supplies test queries and ground-truth judgments. The same image source can be used in different roles only with clearly separated, leakage-free splits.

**If you have modest compute:** begin with ~5,000 COCO validation images for **evaluation only** and a separate training-only COCO subset for development. This proves ingestion, embeddings, indexing, metrics, and error analysis before costly million-image experiments. For training, use COCO train2017 and permissible Visual Genome/GQA training data, after checking image and near-duplicate overlap with held-out evaluation.

---

## 1. The actual research objective

Build and release an image search system that:

- Finds images satisfying a **full set of user constraints**, not merely containing similar nouns.
- Correctly handles **entity binding** (which object has which attribute), **spatial relations**, **actions**, **counts**, **conjunction**, **exclusion/negation**, and **paraphrase invariance**.
- Ranks the most useful relevant images **near the top of results**, including in large corpora with many confusable images.
- Preserves strong **general-purpose retrieval quality** and operates with practical **latency, memory, and indexing cost**.
- Is **reproducible** against contemporary public baselines on established benchmarks.

Illustrative query: *“A brown dog is behind a red bicycle; no people are present.”* A wrong image might contain a dog and a bicycle but have the dog in front, the bicycle blue, or a person visible. Simple semantic overlap cannot by itself prove correctness.

### Formal task definition

Given query \(q\), image collection \(D = \{i_1, \dots, i_N\}\), and a set of possibly interacting constraints \(C(q)\), return a ranked list of images that best satisfy the query. Some requests have **multiple valid answers**; others legitimately have **no fully satisfying answer**. A retrieval system must avoid presenting near-misses as correct.

For evaluation, distinguish:

- **Text-to-image retrieval (T2I):** text-only query \(q\) searches images.
- **Composed image retrieval (CIR):** a reference image + modification instruction searches images.
- **Contextual image suggestion:** a document section or surrounding article context searches useful illustrations (the AToMiC setting).

These tasks overlap in skill but have different input formats, relevance criteria, and benchmark protocols. **Do not pool their scores into a fictitious overall leaderboard.**

---

## 2. Why existing systems may fail

1. **Partial semantic match:** all mentioned objects appear but their relations are reversed.
2. **Attribute–entity mismatch:** a red shirt exists, but it belongs to the wrong person.
3. **Multi-constraint failure:** each individual condition looks likely, but not all are true simultaneously.
4. **Negation failure:** query says *without people*, but the returned image contains people.
5. **Hard-negative confusion:** a visually plausible near-match outranks a valid image.
6. **Paraphrase instability:** equivalent phrasings produce materially different rankings.
7. **Scale effects:** search over millions of images introduces many more near-misses.
8. **Retrieval-versus-reasoning gap:** a model may solve a visual question but produce embeddings that do not rank the correct images well.
9. **Evaluation shortcuts:** an apparent benchmark improvement may reflect dataset bias rather than compositional understanding.
10. **Incomplete relevance labels:** a retrieved image may be genuinely correct but not listed among annotated positives.

A successful paper would quantify which of these problems it improves, and where it still fails.

---

## 3. Recommended dataset and corpus matrix

Sizes are approximate or source-reported; **the actual indexed gallery varies by split and task**. Consult official dataset cards and terms before downloads or redistribution.

| Dataset / corpus | Approximate scope | Main role in this project | Query mode | Important caveat |
|---|---|---|---|---|
| **MS COCO 2017** | 118,287 train images; 5,000 validation images; multiple captions/image | Initial search engine, ordinary retrieval, training-only supervision | Text → image | Standard caption splits/protocols must be documented; image rights are not automatically unrestricted |
| **Visual Genome** | ~108k images with region descriptions, objects, attributes and relations | Compositional analysis/training supervision | Derived text → image or relation checks | Overlaps with COCO/Flickr; scene-graph annotations are imperfect |
| **GQA** | Structured scene graphs and millions of VQA questions | Optional source of multi-step compositional supervision | Requires transformation to valid retrieval examples | Native task is VQA, not retrieval; derived labels need validation |
| **BiVLC** | 2,933 matched 2-image / 2-caption instances | **Primary held-out compositional diagnostic** | Both text → image and image → text in pairwise comparisons | Tiny local candidate set; not proof of million-image search quality |
| **SugarCrepe** | ~7.5k image + positive-caption + negative-caption triples | Diagnostic for fine-grained text/image alignment | Primarily image → text | **Not directly a text-to-image retrieval benchmark** |
| **Flickr30k / Flickr30k Entities** | 31,783 images, 158,915 captions; entity bounding boxes | Independent caption retrieval / region evaluation | Text → image | Images require official access; use noncommercial research terms where applicable |
| **TREC AToMiC** | Million-scale images and text sections; image data ~180 GB, text data ~14 GB per repository | **Primary large-scale and contextual retrieval benchmark** | Document section → image | Use correct corpus version, official topics, graded TREC qrels, and TREC evaluation setup |
| **PinPoint (CVPR 2026)** | 7,635 queries; 109,599 gallery images; 329k judgments | Strong **secondary CIR** evaluation | Reference image + instruction → image | Different task; some queries contain *two* reference images; check image rights |
| **MSCOCO-CCD / Flickr30k-CCD (ACL 2026)** | Paper describes controlled contrastive examples | Fine-grained retrieval test if downloads are accessible | Image ↔ text as specified by release | The anthology abstract says data/code *will be released*; independently verify current availability |
| **MMEB-v2 / MMEB-v3** | 78 / 190 multimodal evaluation tasks in released suites | Measure broader embedding utility, choose relevant image tasks | Many task formats | Do not present the aggregated multimodal score as a text-to-image composition score |
| **Open Images V7** | ~9.18M total images with subsets of annotated images | Optional stress-test gallery, scale and diversity | Constructed text → image | Not a ready-made compositional qrel benchmark; image licenses/availability vary |

**Official starting points:** [COCO](https://cocodataset.org/#download) · [Visual Genome](https://visualgenome.org/api/v0/api_home) · [GQA](https://cs.stanford.edu/people/dorarad/gqa/download.html) · [BiVLC](https://imirandam.github.io/BiVLC_project_page/) · [SugarCrepe](https://github.com/RAIVNLab/sugar-crepe) · [Flickr30k Entities](https://github.com/BryanPlummer/flickr30k_entities) · [AToMiC](https://github.com/TREC-AToMiC/AToMiC) · [PinPoint](https://github.com/pinterest/pinpoint-dataset) · [CCD paper](https://aclanthology.org/2026.findings-acl.1525/) · [MMEB](https://github.com/TIGER-AI-Lab/VLM2Vec) · [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html).

### A critical correction about SugarCrepe

SugarCrepe is often described casually as a “compositional image retrieval benchmark.” Its **official task** is choosing the correct caption given an image, against a hard-negative caption. It is useful as an auxiliary diagnostic, but **cannot establish text-to-image retrieval superiority by itself**. BiVLC explicitly adds text-to-image hard-negative comparisons and is therefore a better fit for our core claim.

---

## 4. Exactly what to use for training, validation, and evaluation

### A. Training-only data

**First choice: COCO train2017**

- Images and natural-language captions for ordinary image–text alignment.
- Use train-only positives and carefully checked negatives for compositional learning.
- Avoid accidentally incorporating the same photos from benchmark validation or test through other datasets.

**Second choice: Visual Genome + GQA scene-graph supervision**

- Object/attribute/relation annotations can support examples such as `(person A, wearing, red shirt)` versus `(person B, wearing, red shirt)`.
- Generate **candidate training triples only from verified annotations**; missing annotations are not reliable proof that a constraint is false.
- Audit a sample of generated examples manually. Scene-graph relationships can be noisy or incomplete.

**Optional pretraining sources:** a legally usable image-caption corpus with clear provenance and permission (for example, audited subsets of Open Images with applicable license conditions). Do not assume that every “open” dataset permits commercial training or redistribution.

### B. Development/validation data

- A **training-disjoint validation set** constructed from COCO train2017 or an explicitly reserved non-overlapping subset. Tune architecture and hyperparameters here.
- A held-out, manually spot-checked sample of relation, count, negation, and attribute-binding challenges.
- If using official COCO val2017 for reporting, **do not use it for training or repeated model selection**. If it is used for preliminary engineering checks, label the experiment *development-only* and reserve a different untouched benchmark for final claims.

### C. Strictly held-out tests

1. **BiVLC** — direct compositional text-to-image correctness with hard negatives.
2. **COCO/Flickr30k official retrieval evaluation** — ordinary retrieval utility using the appropriate published split protocol (including Karpathy splits where comparing to older literature).
3. **AToMiC TREC 2023/2024 judged topics** — large-scale/contextual retrieval using the exact candidate collection and official qrels.
4. **PinPoint** — only if supporting reference-image-plus-instruction queries, as a **separate CIR evaluation**.
5. **CCD benchmarks** — if officially obtainable; run the authors’ prescribed metric, not an improvised surrogate.

**Important:** If we inspect a held-out set repeatedly and change the method in response, it effectively becomes development data. Reserve a final untouched test wherever possible and disclose all evaluation iterations.

### D. Overlap controls

COCO, Visual Genome, GQA, SugarCrepe, and BiVLC can share source images or closely related derivatives. That is **not automatically safe** just because their benchmark names differ. Keep:

- Original image IDs, source dataset, URLs, perceptual hashes and hashes of downloaded files.
- An image-level overlap map across sources, including near-duplicates/crops and generated variants.
- Query/caption overlap checks, not only pixel overlap.
- A documented exclusion list before training and final benchmark evaluation.

*Do not claim unseen-image generalization without proving the evaluation images and close variants were not used during training.*

---

## 5. Baselines we must compare against

Choose models available with usable inference and evaluation instructions at experiment time; pin exact checkpoint IDs, package versions, dimensions, prompts, and preprocessing.

| Tier | Baseline | Purpose |
|---|---|---|
| Historical | **OpenCLIP / CLIP** | Reproducible reference, not the 2026 bar |
| Strong lightweight | **SigLIP 2** | Modern reasonably efficient image/text encoder |
| Strong embedding | **Qwen3-VL-Embedding-2B** | Contemporary multimodal embedding baseline |
| Strong embedding | **WeMM-Embedding-2B / 4B** | Contemporary 2026 embedding competitor |
| Larger/costly | **Qwen3-VL-Reranker-2B** | Candidate reranking quality/cost comparison |
| Stronger cost ceiling | **Qwen3-VL-Reranker-8B**, as feasible | Upper-quality comparison, not a fair latency match to a smaller method |
| Literature-specific | **FiRE (SIGIR 2025)** and relevant task-specific baselines | Direct research comparison if published checkpoint/evaluation is replicable |

Links: [SigLIP 2](https://huggingface.co/docs/transformers/model_doc/siglip2) · [Qwen3-VL-Embedding/Reranker](https://github.com/QwenLM/Qwen3-VL-Embedding) · [WeMM-Embedding](https://github.com/Tencent/WeMM-Embedding) · [VLM2Vec/MMEB](https://github.com/TIGER-AI-Lab/VLM2Vec).

**Fair comparisons:**

- Equal **corpus**, **queries**, **qrels**, retrieval mode and scoring definitions.
- Equal or explicitly disclosed **candidate budgets**, preprocessing and indexing strategy.
- Distinguish **quality-matched** from **hardware/latency-matched** comparisons.
- Report if a model uses metadata, OCR, generated captions, external APIs, or more visual context than another.
- Avoid judging a large reranker’s entire pipeline against the first-stage vector-search latency of a lightweight model.

---

## 6. Proposed system blueprint (to implement, not claimed as novel)

**Do not assume this is the final research contribution.** Start with transparent modular components, then let observed failure cases motivate novelty.

```text
Query text
   |
   v
Query processing and standard embedding
   |
   v
FAISS / ANN candidate retrieval (top K)
   |                          
   +--> Optional image metadata/caption retrieval
   |
   v
Candidate scoring / optional fine-grained reranking
   |
   v
Calibrated ranked results (+ optional unsatisfied-constraint flags)
```

A retrieval API should return:

```json
{
  "query_id": "q001",
  "results": [
    {"image_id": "img123", "rank": 1, "score": 0.87},
    {"image_id": "img456", "rank": 2, "score": 0.73}
  ],
  "corpus_version": "example-v1",
  "model_version": "checkpoint-hash"
}
```

Scores are **illustrative** and must not be interpreted as calibrated probabilities unless calibration is explicitly measured.

### Engineering stack

- Python, PyTorch, Transformers, Pillow, Hugging Face Datasets/Parquet.
- [FAISS](https://github.com/facebookresearch/faiss) for exact search and ANN comparisons; CPU first, GPU if available.
- `pytrec_eval` / TREC evaluation tools for ranked retrieval metrics; standard benchmark scripts for task-specific metrics.
- Configuration files with immutable model/corpus/split hashes; MLflow, W&B, or equivalent local experiment logs.
- Optional FastAPI app and a minimal search UI **only after** offline evaluation is reliable.

### Suggested repository structure

```text
constraint-image-ir/
  README.md
  LICENSE
  CITATION.cff
  configs/
    datasets/
    models/
    experiments/
  data/
    manifests/            # Metadata, checksums, license provenance
    local/                # Git-ignored images and licensed datasets
  src/
    data/                 # Parse splits, normalize IDs, audit overlaps
    encoders/             # Baseline image/text embedding adapters
    indexes/              # FAISS index build/load/search
    retrieval/            # Top-K retrieval and ranking
    reranking/            # Optional candidate reordering
    metrics/              # Task-correct metrics and audit code
    serving/              # Optional API
  benchmarks/
    coco/
    bivlc/
    atomic/
    pinpoint/             # Only if supporting CIR
  scripts/
    download_metadata.py
    build_index.py
    eval_retrieval.py
    audit_overlap.py
  tests/
  reports/
  requirements.lock
```

---

## 7. Evaluation: what "beat the baseline" actually means

### Retrieval effectiveness

- **Recall@1, @5, @10, @100, @1000** (as relevant to task and qrels).
- **nDCG@10** when graded relevance exists; correctly handle unjudged documents in TREC-style setups.
- **mAP@10 / mAP** for multi-positive relevance where specified.
- **MRR** for a primarily single-relevant-result task, if protocol warrants it.
- **First-stage Recall@K versus final reranked nDCG/mAP** to locate whether failure happens in candidate generation or ordering.

### Compositional correctness

Report scores by error family, not just one mean:

- Object/attribute swap, relation reversal, subject–object binding.
- Negation and exclusion, counting, conjunction/disjunction.
- Number of constraints, query length, rare/unseen compositions.
- Hard-negative frequency in top K.
- Variation across meaning-preserving paraphrases.
- Multiple correct answers; ambiguous and no-valid-answer cases.

**Don't treat answer choice on a 2-image BiVLC pair as interchangeable with Recall@10 over 100,000 images.** Put each metric beside its task and candidate-gallery size.

### Real-world operational performance

- **p50 / p95 / p99 query latency**, split into query encoding, ANN search, image loading and reranking.
- Queries per second at documented concurrency; cold and warm runs.
- Image embedding/index build time, index byte size, resident memory and peak GPU memory.
- Recall loss from ANN indexing versus exact search using the **same embeddings**.
- Compute and monetary cost per 1,000 queries when applicable.
- Robustness to image corruption and missing captions/metadata.

### Reproducibility and statistics

- Run multiple seeds for trained methods (e.g., at least three when practicable).
- Use paired bootstrap confidence intervals over queries and significance checks for primary comparisons.
- Select a **primary metric and primary held-out benchmark before experimentation**; mark other tests secondary.
- Archive system outputs (`query_id image_id rank score`) and provide evaluation scripts.
- Compare against the latest feasible checkpoints, not cherry-picked or outdated baselines.

**Suggested success criterion (goal, not an expected result):** a statistically supported, practically meaningful compositional gain on a preregistered held-out measure, with competitive ordinary retrieval quality and explicitly measured speed/memory trade-offs. A target such as **+5 absolute percentage points** is a planning target only—not a promise of performance.

---

## 8. How we should design our *own* new benchmark

Creating a benchmark is only worthwhile if it evaluates a failure existing benchmarks do not cover well. Use it as a **second contribution**, after reproducing third-party tests.

### Dataset design

**Recommended initial scope:** 200–500 carefully reviewed text queries with a fixed gallery drawn from license-compatible images. Scale later if the labels prove reliable.

For each query, track:

- Query ID and exact query text.
- Formalized (human-reviewed) constraint categories, when possible.
- Candidate image IDs; relevance grades or binary decisions.
- **Several positives**, where more than one image meets all conditions.
- **Hard negatives** that deliberately fail exactly one or two conditions, plus unrelated distractors.
- Paraphrases and controlled minimal edits that change the correct answer.
- Explicit ambiguity flag, "no valid image" flag, and reason codes.
- Annotator agreement and adjudication records.

Example schema:

```json
{
  "query_id": "ex0042",
  "query": "Two cyclists are behind a yellow car; no dogs are visible.",
  "conditions": [
    {"type": "count", "target": "cyclist", "operator": "exactly", "value": 2},
    {"type": "spatial_relation", "subject": "cyclists", "relation": "behind", "object": "yellow car"},
    {"type": "attribute", "target": "car", "attribute": "yellow"},
    {"type": "negation", "target": "dog", "expected_present": false}
  ],
  "judgments": [
    {"image_id": "i101", "grade": 3, "reason": "all conditions met"},
    {"image_id": "i102", "grade": 0, "reason": "cyclists are in front of car"}
  ],
  "annotation_status": "human_verified"
}
```

### Annotation protocol

1. Write an unambiguous rubric; define whether "partially correct" can ever be graded relevant.
2. Sample candidates from **several independently different retrievers**, not just our method.
3. Blind annotators to which system produced a candidate.
4. Use two independent judgments on a sizeable subset; adjudicate disagreements.
5. Flag unjudgeable or ambiguous photos rather than forcing incorrect labels.
6. Audit demographic skew, geographic skew, provenance, and generative-image artifacts.
7. Reserve private evaluation queries if a public leaderboard will be maintained.

**Avoid:** treating automatically generated negatives as ground truth without human checks; rewarding one exact known image where many images would satisfy the query; evaluating only the candidates produced by our model.

### Research claim supported by the benchmark

A strong claim would be: **"Existing retrieval systems systematically fail on hard compositional conditions under larger, diverse candidate galleries, even when generic semantic relevance looks high."** The benchmark must contain the evidence for that claim, not just many cleverly written query strings.

---

## 9. Scale plan and storage / compute expectations

| Stage | Search gallery | Goal | Feasibility guidance |
|---|---|---|---|
| **Sanity stage** | 1k–5k images | Validate IDs, metrics, rank correctness | CPU + modest GPU can suffice |
| **Research prototype** | 30k–120k images | Standard retrieval + compositional failures | Precompute image embeddings and cache |
| **Medium-scale stress test** | ~1M images | ANN behavior, scalability | Requires deliberate SSD/RAM planning |
| **Large-scale proof** | AToMiC full candidate corpus (millions) | Long-query robustness, real TREC relevance | Larger storage, indexing, inference budget |

Illustrative **embedding-array memory** with 2,048-dimensional vectors:

- `float32`: 8,192 bytes/image, about **0.82 GB / 100k** images, **8.2 GB / 1M**, or **82 GB / 10M**, *before* index overhead and IDs.
- `float16`: roughly half those numbers for stored vectors, provided the chosen index supports the intended representation and preserves evaluation quality.
- Quantization and approximate indexes can reduce memory but must be evaluated against exact search.

Actual costs vary with model architecture, image dimensions, batch size, data format, hardware and the chosen index. **Do not budget for the entire AToMiC collection before the small evaluation pipeline is working.**

---

## 10. Implementation milestones (deliverables, not a time promise)

### Milestone A — Verified benchmark harness

- COCO data ingestion with frozen train/validation/test manifests.
- Correct text and image encoder interfaces.
- Deterministic exact-search baseline; FAISS index round-trip test.
- End-to-end ranked output generation with evaluation tests.
- BiVLC pairwise evaluation protocol implemented exactly.

**Exit condition:** reproducing baseline quality within reasonable tolerance of a matched reported/public evaluation, or documenting why preprocessing/split conventions differ.

### Milestone B — Baseline and error audit

- SigLIP 2 and Qwen3-VL-Embedding-2B first; WeMM-Embedding as strong current competitor.
- Side-by-side qualitative cases with controlled failure labels.
- Performance breakdown by relation/attribute/negation/number of constraints.
- Exact search vs ANN results separated.

**Exit condition:** clearly identified, quantified residual weaknesses in strong 2026 systems.

### Milestone C — Hypothesis-driven model/system change

- Select one failure family **from actual evidence**, not merely from intuition.
- Implement proposed change behind an independent module.
- Train with training-only examples and test for leakage.
- Ablate each change; report positive results *and* regressions.

**Exit condition:** improvement survives fair comparison on at least one independent held-out compositional benchmark.

### Milestone D — Large-scale robustness

- Run approved AToMiC subset/corpus experiments and official TREC qrels.
- Measure candidate recall and final ranking quality separately.
- Publish index size, throughput, latency and all corpus versions.

**Exit condition:** a reproducible scaling/quality-cost curve, even if the approach is not uniformly best.

### Milestone E — New benchmark and public release

- Freeze annotation rubric, split plan and license manifest.
- Independently judge samples of positives, negatives and unjudged retrievals.
- Release code, benchmark definitions, scripts, model card and failure-case gallery (only redistribute images where rights allow).

**Exit condition:** another lab can reproduce the main table without contacting us.

---

## 11. Baseline experiments to run in order

| Experiment | Question answered | Must hold constant |
|---|---|---|
| **E1: CLIP vs SigLIP2 vs Qwen3-VL vs WeMM** | What is the actual 2026 baseline? | Images, queries, task protocols |
| **E2: Text-only vs caption-assisted retrieval** | Does metadata improve ranking or hide visual reasoning failures? | Corpus, candidate counts, metric |
| **E3: BiVLC by negative type** | Which object/attribute/relation failures persist? | Same two-image choices and official labels |
| **E4: Top-K recall vs reranked result** | Are failures due to missing candidates or wrong order? | Frozen candidate pools |
| **E5: Query paraphrases and minimal edits** | Is the ranking sensitive to wording but not semantics? | Matched query families, same gallery |
| **E6: Small → medium → million-scale gallery** | Does compositional quality degrade with new distractors? | Same query labels; independently judge new candidate near-misses |
| **E7: AToMiC with vs without section context** | How much does document context change usefulness? | Official qrels, corpus, split, permitted inputs |
| **E8: Exact vs ANN indexing** | What quality is lost to approximate search? | Same embedding vectors and candidate corpus |

---

## 12. Publishing claims: what would be defensible?

**Defensible:**

> “On a named and frozen compositional text-to-image benchmark, our system improves the primary metric over the strongest reproducible contemporary baseline by X, while keeping p95 latency below Y on specified hardware; on TREC AToMiC, we report Z using official judged queries and qrels.”

**Not defensible:**

> “We solved compositional reasoning and beat all industry image search systems” based only on CLIP comparisons, cherry-picked examples, or a newly created benchmark scored by our own automated verifier.

Industrial systems are often proprietary and use undisclosed corpora or relevance data. We can establish **state-of-the-art on explicitly named public benchmarks** or **a Pareto improvement in quality versus cost under controlled conditions**, rather than asserting superiority to proprietary search engines we cannot inspect.

### Important risks

- **Weak labels:** incomplete positives or ambiguous negatives can reverse findings.
- **Data contamination:** source-image overlap invalidates purported generalization.
- **Benchmark mismatch:** CIR scores cannot be used as text-only retrieval scores.
- **Compute mismatch:** extra multi-pass reasoning may outperform at 100x cost.
- **Novelty overlap:** reranking with multimodal LLMs, structured constraints, and hard-negative training already have extensive prior work.
- **Rights/access:** code licenses, annotation licenses and **individual image licenses** may differ.
- **Benchmark gaming:** optimize on public test sets only and genuine generalization disappears.

---

## 13. Exact initial download / acquisition order

**Start with metadata and small images, not everything at once:**

1. Obtain **COCO val2017 images + caption annotations** for evaluation plumbing. Source: [COCO downloads](https://cocodataset.org/#download). The validation gallery has 5,000 images.
2. Obtain **COCO train2017** separately once your data pipeline is verified (118,287 images). Do not mix train and validation paths.
3. Download **BiVLC** official data and reproduce the two-image/two-caption scoring task from the authors’ repository/page: [BiVLC](https://imirandam.github.io/BiVLC_project_page/).
4. Obtain **Visual Genome** region descriptions and relation/attribute annotations, ideally initially without all image bytes; audit overlap and label quality: [VG](https://visualgenome.org/api/v0/api_home).
5. Download only the **AToMiC query/qrels metadata**, the official [2023 small text-to-image resource](https://huggingface.co/datasets/TREC-AToMiC/atomic2023-small_text2image), and then the required image index or collection after checking resources. Full [AToMiC Hub](https://huggingface.co/TREC-AToMiC) and [TREC qrels/topics](https://trec.nist.gov/data/atomic.html).
6. **Optionally** download [PinPoint](https://github.com/pinterest/pinpoint-dataset) once the engine handles reference-image-plus-text queries. Verify the source images’ rights rather than treating the dataset repository license as a blanket image license.
7. Use [MMEB evaluation code](https://github.com/TIGER-AI-Lab/VLM2Vec) for relevant image retrieval tasks and verify the 2026 CCD benchmark release independently.

### Recommended initial dataset configuration

```yaml
project: constraint-image-ir
primary_task: text_to_image
training:
  - coco2017_train
  - visual_genome_training_only_optional
validation:
  - heldout_nonoverlapping_development
primary_heldout_compositional_test:
  - bivlc_official
ordinary_retrieval_test:
  - coco_official_retrieval_protocol
large_scale_test:
  - trec_atomic_official_topics_qrels_and_gallery
secondary_optional:
  - pinpoint_cir
  - mscoco_ccd_if_available
  - flickr30k_ccd_if_available
  - mmeb_v2_v3_relevant_image_tasks
baseline_models:
  - siglip2
  - qwen3_vl_embedding_2b
  - wemm_embedding_2b
candidate_index: faiss_exact_first_then_ann
primary_reporting:
  - task_specific_accuracy_or_map
  - recall_at_k
  - ndcg_at_10_where_qrels_support_it
  - p95_latency
  - peak_memory
```

These are conceptual configuration keys, **not** commands accepted by any particular existing library.

---

## 14. Selected research and official references

1. **AToMiC**, SIGIR 2023 dataset paper — https://doi.org/10.1145/3539618.3591903
2. **AToMiC official code and data** — https://github.com/TREC-AToMiC/AToMiC
3. **TREC AToMiC official topics/qrels** — https://trec.nist.gov/data/atomic.html
4. **TREC 2024 guidelines** — https://trec-atomic.github.io/trec-2024-guidelines/
5. **COCO** — https://cocodataset.org/#download
6. **Visual Genome** — https://visualgenome.org/api/v0/api_home
7. **GQA** — https://cs.stanford.edu/people/dorarad/gqa/download.html
8. **BiVLC** (NeurIPS 2024) — https://imirandam.github.io/BiVLC_project_page/
9. **SugarCrepe** (NeurIPS 2023) — https://github.com/RAIVNLab/sugar-crepe
10. **PinPoint** (CVPR 2026) — https://github.com/pinterest/pinpoint-dataset
11. **Controlled Contrastive Differences / CCD** (ACL Findings 2026) — https://aclanthology.org/2026.findings-acl.1525/
12. **Flickr30k Entities** — https://github.com/BryanPlummer/flickr30k_entities
13. **MMEB-v2/v3** — https://github.com/TIGER-AI-Lab/VLM2Vec
14. **Qwen3-VL-Embedding and Reranker** — https://github.com/QwenLM/Qwen3-VL-Embedding
15. **WeMM-Embedding** — https://github.com/Tencent/WeMM-Embedding
16. **SigLIP 2** — https://huggingface.co/docs/transformers/model_doc/siglip2
17. **FAISS** — https://github.com/facebookresearch/faiss
18. **CIRCO**, optional CIR benchmark — https://circo.micc.unifi.it/
19. **Open Images V7** — https://storage.googleapis.com/openimages/web/download_v7.html

---

## One-sentence project mission

> **Build a reproducible, efficient image retrieval system that satisfies the complete visual meaning of complex text queries—and prove the improvement against strong 2026 baselines on held-out compositional tests and a realistic large-scale image corpus.**

**Scope note:** We have a concrete build and benchmark plan, **not yet a verified novel model, a trained checkpoint, or any measured improvement**. The first real research deliverable is a correctly reproduced baseline and a trustworthy failure analysis.
