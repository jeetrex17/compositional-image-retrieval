# Explain retrieved photos with local multimodal RAG

RAG means **retrieve evidence, give it to a model, generate an answer**. This feature
uses the existing photo search as the retriever. It sends the top one or three
photos, original captions, scores and any detected boxes to a pretrained vision
model. The model explains each result and marks it `match`, `partial` or `uncertain`.
No model training, caption index or additional vector database is required.
The explicit `2b-instruct` tag avoids the extra reasoning produced by the
short `2b` tag, which currently selects the thinking variant.

## Local setup (no API key)

1. Install [Ollama](https://ollama.com/download). Use Ollama 0.12.7 or later
   for [Qwen3-VL](https://ollama.com/library/qwen3-vl:2b-instruct).
2. Start Ollama with enough context for up to three photos (stop an existing
   Ollama service first if it is already using the port):

   ```sh
   OLLAMA_CONTEXT_LENGTH=8192 ollama serve
   ```

   In another terminal, download the model:

   ```sh
   ollama pull qwen3-vl:2b-instruct
   ```

   The model download is approximately 1.9 GB. It needs additional runtime memory;
   generation speed depends on available RAM, GPU support and CPU speed. Start
   with **Top photo** on smaller machines. The initial request loads the model.
3. For a quick first try with **three sample photos**, run:

   ```sh
   uv sync --locked --python 3.11
   uv run python -m scripts.rag_quickstart
   ```

   Open [the sample search](http://127.0.0.1:8000/?q=two+cats+on+a+couch).
   This downloads three verified COCO photos and the pinned TinyCLIP checkpoint,
   then uses the real embedding search and RAG interface. It avoids downloading
   the full dataset. This small gallery has no detector index, so it demonstrates
   explanations from the photos themselves, without highlighted boxes.

   For your full gallery and spatial evidence, follow the main README to download
   the gallery and build the retrieval index.
   Start the existing demo normally; RAG defaults to the local Ollama endpoint:

   ```sh
   uv run python -m cir serve --model data/local/tinyclip --scene-index data/local/demo-scenes/validation.npz
   ```

4. Search for photos. The **Ask about these photos** panel appears when there are
   results. Enter an optional question (for example, “Which details are uncertain?”),
   choose one or three photos and select **Explain results**. Select a photo
   reference in the generated answer to open the photo and its detection boxes.

On older GPUs with limited memory, the vision runtime can fail while allocating
image buffers even if the language model fits. If image requests crash or fail,
stop your existing Ollama server and run it in CPU mode instead:

```sh
CUDA_VISIBLE_DEVICES=-1 OLLAMA_VULKAN=0 OLLAMA_CONTEXT_LENGTH=8192 ollama serve
```

This changes only that process, not your system configuration. CPU generation is
slower: allow several minutes per photo on older laptops, and use **Top photo**.
Three-photo requests can take over ten minutes on an older CPU. The application
allows up to twenty minutes for a model response. GPU acceleration
can be re-enabled by restarting Ollama without those variables.

Ollama and the application must run on the same computer for the default endpoint.
Inference uses the local model; the app does not need a paid API or a training job.
The first setup downloads Ollama, model weights and the gallery from the internet.
An unavailable model or stopped Ollama server produces an error in the explanation
panel; it does not disable search. The application will not download model weights
automatically.

## How it works

```text
Query -> existing image/relationship/scene retrieval -> top 1-3 photos
      -> photos + captions + detector boxes + question
      -> local vision-language model -> validated explanations + photo references
```

The backend retrieves evidence itself for every request. Browser clients cannot
supply arbitrary image URLs, file paths, image IDs or detection evidence. Images
are resized to at most 768 × 768 pixels and encoded as JPEG. Boxes use normalized
`[left, top, right, bottom]` coordinates in the original image coordinate frame.
The prompt tells the model to distinguish detector predictions from visible facts,
maintain shared-object identity, and acknowledge insufficient evidence.

The model returns JSON. The backend requires one explanation per retrieved photo,
in retrieval order, with an allowed assessment and a nonempty bounded explanation.
Invented, duplicate or reordered photo references, malformed output and truncated
answers are rejected. Photo links are built from server retrieval results, never
from model-produced URLs. The browser renders model text as plain text.

These checks validate structure and references, **not factual accuracy**. Small
vision models can still misidentify objects, misunderstand left/right, or make
unsupported claims. Compare explanations with the actual photos and boxes. A
similarity score is not a probability or proof of a relationship. Detector boxes
also remain predictions. Asking about people, attributes or activities does not
make them verified facts.

Only one explanation request runs at a time per application process to avoid
exhausting local model memory. A concurrent request receives HTTP 429. Generation
has a 1200-second network timeout. Navigating to another search discards the old
answer; it may not stop inference that Ollama has already started.

## Configuration

Set environment variables **before** starting the server. `.env.example` documents
them; copying it to `.env` alone does not load it. For example:

```sh
CIR_RAG_MODEL=qwen3-vl:2b-instruct CIR_RAG_BASE_URL=http://localhost:11434/v1 \
  uv run python -m cir serve --model data/local/tinyclip
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `CIR_RAG_ENABLED` | `1` | Set to `0` to disable generation. |
| `CIR_RAG_MODEL` | `qwen3-vl:2b-instruct` | Installed vision model name. |
| `CIR_RAG_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible API base URL. |
| `CIR_RAG_API_KEY` | unset | Optional credential for a hosted endpoint. |
| `OPENAI_API_KEY` | unset | Credential fallback if `CIR_RAG_API_KEY` is unset. |

Other compatible vision models may work if they support image input and JSON
output. Hosted endpoints require HTTPS and a key; HTTP is accepted only for
loopback hosts. Requests are not redirected. With a hosted endpoint, retrieved
photos and their metadata leave your machine. Keep keys in server environment
variables; never put them in the browser, source code or a Git commit. For the
wire format see [Ollama's compatibility documentation](https://docs.ollama.com/api/openai-compatibility)
and the [Chat Completions reference](https://developers.openai.com/api/reference/resources/chat).

The existing demo is intended for localhost. This feature does not add public
hosting authentication, per-user quotas or a deployment security layer.

## API

`GET /api/rag` reports whether generation is enabled, its model, whether it uses a
local endpoint, and setup guidance. It reports configuration, not a model health check.

```sh
curl http://127.0.0.1:8000/api/rag/explain \
  -H 'Content-Type: application/json' \
  -d '{"query":"a dog left of a person","top_k":1,"question":"Explain the spatial evidence."}'
```

`POST /api/rag/explain` accepts `query` (1–300 characters), optional `question`
(1–600 characters), `top_k` (1–3, default 1), and `method` (`auto` or `similarity`).
An optional `relationship` object with `subject`, `relation` and `object` preserves
the relationship picker mode. It uses the same existing server retrieval routines.
The response includes `sources` (the retrieved photos and boxes), `explanations`
(photo ID, assessment, explanation), `query`, `question`, and `model`. An empty
retrieval returns empty sources and explanations without calling the model.

## Verification

Run deterministic tests without downloading a model:

```sh
uv run pytest tests/test_rag.py tests/test_rag_quickstart.py tests/test_web.py tests/test_scene_web.py
```

The tests use a local HTTP fixture to verify actual request payloads and image
bytes, spatial evidence, server-side retrieval, reference validation, errors and
search independence. They do not establish the quality of a real model's answers.
To test real generation, start Ollama and the demo, then use the UI or the curl
request above. Check photo IDs and whether each explanation is visually supported.
