# Compositional Image Retrieval

Search photos by **which objects appear and how they are arranged**. Suppose you ask for “a dog to the left of a person, with a bicycle to the right of that same person.” A photo can contain all three things and still be the wrong answer.

```text
Left to right in a photo                     Does it match?
dog · person A · bicycle                     Yes. Both clues use person A.
person A · bicycle · dog · person B          No. Each clue needs a different person.
```

[Read the illustrated technical report (PDF)](reports/paper/information_retrieval_project_20230303017_and_202303049.pdf) · [Extended methods and ablations](reports/paper/technical-appendix.pdf) · [LaTeX source](reports/paper/main.tex) · [Reproducibility bundle](reports/paper/instance-binding-source.zip)

[Presentation (PowerPoint)](reports/slides/main.pptx) · [Presentation (PDF)](reports/slides/main.pdf)

## How the search works

| Demo tab | Try it with | What the engine checks |
| --- | --- | --- |
| By description | A rainy street at night | A vision-language model ranks photos by similarity to the text. |
| By relationship | A dog left of a person | The positions of two detected objects. |
| Whole scenes | A cup between two bottles | Three distinct detections must satisfy one layout. Here the two bottles must be on opposite sides of the cup. |

You can type a query in any tab. Relationship searches shortlist photos by full-query cosine similarity, rank matching photos by relation score, and break ties by cosine. Description search ranks by cosine.

- **Object names.** “Automobile” means car. For unfamiliar phrases, the app can look up noun categories in local WordNet or compare text embeddings with the 80 detector labels. It shows inferred labels and lets you retry with the original wording.
- **Holding an object.** With holding search enabled, “a person holding a pen” runs an open-vocabulary detector on up to 24 candidate photos. The gallery highlights the person, hand and pen, and marks the estimated wrist. [Setup and limits](reports/relationship-search.md#open-vocabulary-holding-search)
- **Arrangements.** “Two people on a bench” counts distinct person boxes whose positions fit the same bench. The boxes estimate support from the photo geometry. “Between two cars” requires two distinct car boxes. For queries such as “a human next to a potty box,” the optional open-vocabulary detector finds candidate objects in the photos and checks the gap between their boxes. [Supported layouts and limits](reports/relationship-search.md#open-vocabulary-layout-search)
- **Other details.** For “a man between two women,” boxes check the positions of three people. The full phrase selects the candidate photos. The boxes provide no evidence of gender. Open-ended descriptions use image–text similarity directly.

```mermaid
flowchart LR
    A[Photos] --> B[Detect objects once]
    B --> C[Store labels, boxes and confidence]
    Q[Whole-scene query] --> D[Find boxes satisfying every clue]
    C --> D
    D --> E[Rank photos and highlight the chosen boxes]
```

## Explain results with local RAG

The fork adds **Ask about these photos**: retrieve images with the existing engine,
then use a pretrained local vision model to explain the top one or three results.
Answers reference the retrieved photos and use their captions and detected boxes.
No training or API key is required. Install Ollama and run
`ollama pull qwen3-vl:2b-instruct`, then start the demo as below. Search for photos and select
**Explain results**. Small models can make mistakes; check the photos and boxes.

For a small first demo after installing the dependencies, run
`uv run python -m scripts.rag_quickstart`. It downloads only three sample photos
and a small retrieval checkpoint instead of the full gallery.

[Local RAG setup, architecture, API and limitations](reports/rag.md).

## What we found

On 24 queries over 5,000 COCO validation photos, requiring the same object for both clues raised the chance of ranking a valid photo above a disconnected match from **51.0% to 68.8%**. When we carried the queries over to PASCAL VOC, the gain was smaller and top-ten ranking quality fell.

Finding the right photo also leaves room to highlight the wrong objects. Across the two collections, **103 of 203** relevant top-ten results showed three boxes matching an annotated answer. A separate box selector trained on COCO raised that to **130 of 203**, keeping every photo and rank fixed.

Across two galleries of 128 photos each, SigLIP2 retrieved the source photo in the top five 105 times on RefCOCOg and 107 times on Open Images. It highlighted the intended object in 71 and 18 of those results, respectively. [Grounding experiments](reports/grounding-evaluation.md)

## Run the demo

From the repository root, use Python 3.11 and [uv](https://docs.astral.sh/uv/). These commands download the 5,000 validation photos, build the description index, and load the bundled whole-scene detections. The locked research dependencies have known advisories. Run the demo on localhost with the specified data and checkpoint.

```sh
uv sync --locked --python 3.11
uv run python -m cir download-coco
uv run python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M",
    revision="a2a8c6eaa2549ad66eb7c31b85022bf58273a26c",
    allow_patterns=["config.json", "preprocessor_config.json", "tokenizer.json", "model.safetensors"],
    local_dir="data/local/tinyclip")
PY
uv run python -m cir index --model data/local/tinyclip
unzip -jn reports/paper/instance-binding-source.zip predictions/coco/validation.npz -d data/local/demo-scenes
uv run python -m cir serve --model data/local/tinyclip --scene-index data/local/demo-scenes/validation.npz
```

To enable the optional WordNet lookup, run `uv run --locked --extra vocabulary python -m nltk.downloader wordnet` once and start the server with `uv run --locked --extra vocabulary python -m cir serve` using the same flags. Category embedding lookup uses the existing CLIP checkpoint.

Open [Whole scenes](http://127.0.0.1:8000/?mode=scenes&q=a+cup+between+two+bottles). For the other experiments, see the [two-object index setup](reports/relationship-search.md), [123,287-photo gallery setup](reports/whole-scene-search.md), and [caption retrieval benchmarks](reports/retrieval-study.md).
