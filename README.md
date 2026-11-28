# Compositional Image Retrieval

An Information Retrieval research project on ranking images that satisfy all the visual constraints in a text query. The primary task is text-to-image retrieval from a fixed gallery.

**Status** — Research and design stage. This repository contains the problem analysis and build plan. Implementation and experimental results are pending.

## Research question

Can an image search system improve ranking on queries with multiple visual constraints while preserving standard retrieval quality and practical search latency?

Consider the query “A brown dog is behind a red bicycle, with no people in view.” A photo of the dog in front of the bicycle is a hard negative. The system must check the attribute binding, spatial relationship, and exclusion together. The project also studies counts, actions, and whether paraphrases yield consistent rankings.

## Planned approach

1. Encode COCO images and text queries with baseline models such as OpenCLIP, SigLIP 2, and Qwen3-VL-Embedding.
2. Establish a reproducible top-k baseline with exact FAISS search, then measure the speed and recall trade-off of approximate search.
3. Test whether a reranker can promote images that satisfy the full query. Measure candidate recall and final ranking quality separately.

## Planned evaluation

| Dataset | Role |
| --- | --- |
| MS COCO 2017 | Initial image gallery and standard text-to-image retrieval evaluation |
| Visual Genome | Optional training supervision for entities, attributes, and relations |
| BiVLC | Held-out, pairwise test of compositional correctness |
| TREC AToMiC | Large-scale evaluation of image suggestions for article sections |
| PinPoint | Optional evaluation for queries that combine a reference image with a text instruction |

The plan tracks Recall@k, pairwise accuracy on BiVLC, nDCG where graded judgments are available, performance by constraint type, and p95 query latency. It calls for frozen evaluation splits and checks for duplicate and near-duplicate images across data sources.

## Project documents

- [Problem analysis](compositional_reasoning_image_retrieval_problem_2026.md) covers failure modes, benchmark limitations, and the connection to TREC AToMiC.
- [Research, build, and dataset plan](Compositional_Image_Retrieval_2026_Research_Build_and_Dataset_Plan.md) details the baselines, dataset roles, evaluation protocols, and implementation milestones.
