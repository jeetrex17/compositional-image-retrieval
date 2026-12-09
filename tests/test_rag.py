"""Exercise retrieval -> real HTTP payload -> validated, photo-linked explanations."""

import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cir.coco import Caption
from cir.rag import RagError, RagGenerator, image_data_url
from cir.scene_index import SceneIndex
from cir.search import SearchIndex
from cir.web import create_app


@pytest.fixture
def provider():
    state = SimpleNamespace(requests=[], status=200, answer=None, finish="stop")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append((self.path, body))
            self.send_response(state.status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if state.status != 200:
                self.wfile.write(b'{"error":"SECRET provider credential details"}')
                return
            ids = [
                json.loads(x["text"])["image_id"]
                for x in body["messages"][1]["content"]
                if x["type"] == "text" and "image_id" in json.loads(x["text"])
            ]
            answer = (
                state.answer
                if state.answer is not None
                else {
                    "explanations": [
                        {
                            "image_id": i,
                            "assessment": "uncertain",
                            "explanation": "The supplied photo needs visual verification.",
                        }
                        for i in ids
                    ]
                }
            )
            self.wfile.write(
                json.dumps(
                    {
                        "choices": [
                            {
                                "finish_reason": state.finish,
                                "message": {"content": json.dumps(answer)},
                            }
                        ]
                    }
                ).encode()
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.generator = RagGenerator(
        "test-vision", f"http://127.0.0.1:{server.server_port}/v1"
    )
    yield state
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.fixture
def gallery(tmp_path):
    images = {}
    for i, color in [(1, "red"), (2, "blue"), (3, "green"), (4, "yellow")]:
        images[i] = tmp_path / f"{i:012}.jpg"
        Image.new("RGB", (1000, 500), color).save(images[i])
    collection = SimpleNamespace(images=images, captions=(Caption(2, "A blue cup."),))
    index = SearchIndex.build([1, 2, 3], [[1, 0], [0, 1], [0.5, 0.5]])
    encoder = SimpleNamespace(
        encode_texts=lambda texts: np.array([[0, 1]], dtype=np.float32)
    )
    scenes = SceneIndex.build(
        [
            {
                "image_id": images[i].name,
                "detections": [
                    {"label": "cup", "score": 1, "box": (0, 0, 0.2, 1)},
                    {"label": "bottle", "score": 1, "box": (0.7, 0, 1, 1)},
                ],
            }
            for i in (1, 2, 3)
        ]
    )
    return collection, index, encoder, scenes


def client_for(gallery, provider):
    collection, index, encoder, scenes = gallery
    return TestClient(
        create_app(
            collection, index, encoder, scenes=scenes, rag_generator=provider.generator
        )
    )


def test_explanation_retrieves_server_sources_and_sends_real_images(gallery, provider):
    with client_for(gallery, provider) as client:
        response = client.post(
            "/api/rag/explain",
            json={"query": "blue cup", "method": "similarity", "top_k": 3},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert [x["image_id"] for x in body["sources"]] == [2, 3, 1]
        assert [x["image_id"] for x in body["explanations"]] == [2, 3, 1]
        assert body["sources"][0]["image_url"] == "/images/2"
        assert body["sources"][0]["caption"] == "A blue cup."
        path, payload = provider.requests[0]
        assert path == "/v1/chat/completions"
        assert payload["model"] == "test-vision"
        assert payload["response_format"] == {"type": "json_object"}
        content = payload["messages"][1]["content"]
        photos = [x for x in content if x["type"] == "image_url"]
        assert len(photos) == 3
        data = base64.b64decode(photos[0]["image_url"]["url"].split(",")[1])
        with Image.open(BytesIO(data)) as image:
            assert image.size == (768, 384)
            assert (
                image.getpixel((10, 10))[2] > 200
            )  # Actually sent the retrieved blue photo.
        assert client.get("/api/rag").json()["local"] is True


def test_scene_and_picker_evidence_reaches_generator(gallery, provider):
    with client_for(gallery, provider) as client:
        for request in [
            {"query": "a cup left of a bottle"},
            {
                "query": "cup left of bottle",
                "relationship": {
                    "subject": "cup",
                    "relation": "left",
                    "object": "bottle",
                },
            },
        ]:
            response = client.post("/api/rag/explain", json=request)
            assert response.status_code == 200, response.text
            evidence = response.json()["sources"][0]["evidence"]
            assert {x["label"] for x in evidence.values()} == {"cup", "bottle"}
            content = provider.requests[-1][1]["messages"][1]["content"]
            assert "relationship" in json.loads(content[0]["text"])["retrieval_context"]
            assert json.loads(content[1]["text"])["evidence"] == evidence


@pytest.mark.parametrize(
    "extra",
    [
        {"image_ids": [4]},
        {"image_url": "http://example.com/private"},
        {"evidence": {}},
        {"top_k": 4},
        {"top_k": 0},
        {"query": " "},
        {"query": "a" * 301},
        {"question": " "},
        {"method": "unsafe"},
    ],
)
def test_clients_cannot_forge_evidence_or_exceed_limits(gallery, provider, extra):
    with client_for(gallery, provider) as client:
        assert (
            client.post("/api/rag/explain", json={"query": "cup", **extra}).status_code
            == 422
        )
    assert not provider.requests


@pytest.mark.parametrize(
    "answer",
    [
        {
            "explanations": [
                {
                    "image_id": 999,
                    "assessment": "match",
                    "explanation": "Invented photo",
                }
            ]
        },
        {"explanations": []},
        {"explanations": [{"image_id": 2, "assessment": "match", "explanation": ""}]},
        {
            "explanations": [
                {
                    "image_id": 2,
                    "assessment": "guaranteed",
                    "explanation": "False certainty",
                }
            ]
        },
        "not an answer",
    ],
)
def test_invalid_generation_is_rejected_and_search_still_works(
    gallery, provider, answer
):
    provider.answer = answer
    with client_for(gallery, provider) as client:
        response = client.post(
            "/api/rag/explain", json={"query": "cup", "method": "similarity"}
        )
        assert response.status_code == 502
        assert client.get("/api/search", params={"q": "cup"}).status_code == 200


@pytest.mark.parametrize(
    "status,expected",
    [(401, 503), (403, 503), (404, 503), (429, 503), (400, 502), (500, 503)],
)
def test_provider_failures_are_sanitized_and_slot_is_released(
    gallery, provider, status, expected
):
    provider.status = status
    with client_for(gallery, provider) as client:
        response = client.post("/api/rag/explain", json={"query": "cup"})
        assert response.status_code == expected
        assert "SECRET" not in response.text
        provider.status = 200
        assert client.post("/api/rag/explain", json={"query": "cup"}).status_code == 200


def test_no_matches_does_not_call_model(gallery, provider):
    with client_for(gallery, provider) as client:
        body = client.post(
            "/api/rag/explain", json={"query": "bottle left of cup"}
        ).json()
        assert body["sources"] == body["explanations"] == []
        assert "No photos" in body["message"]
    assert not provider.requests


def test_disabled_and_invalid_config_preserve_search(gallery, monkeypatch):
    collection, index, encoder, _ = gallery
    for settings in (
        {"CIR_RAG_ENABLED": "0"},
        {"CIR_RAG_BASE_URL": "http://remote.example/v1"},
    ):
        monkeypatch.delenv("CIR_RAG_ENABLED", raising=False)
        for key, value in settings.items():
            monkeypatch.setenv(key, value)
        with TestClient(create_app(collection, index, encoder)) as client:
            assert client.get("/api/rag").json()["available"] is False
            assert (
                client.post("/api/rag/explain", json={"query": "cup"}).status_code
                == 503
            )
            assert client.get("/api/search", params={"q": "cup"}).status_code == 200


def test_local_defaults_need_no_key(monkeypatch):
    for key in (
        "CIR_RAG_ENABLED",
        "CIR_RAG_MODEL",
        "CIR_RAG_BASE_URL",
        "CIR_RAG_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    generator = RagGenerator.from_env()
    assert generator.model == "qwen3-vl:2b-instruct"
    assert generator.base_url == "http://localhost:11434/v1"
    assert not generator.api_key


def test_image_failures_are_clear(tmp_path):
    for source in (None, b"not an image", tmp_path / "missing.jpg"):
        with pytest.raises(RagError, match="retrieved photo"):
            image_data_url(source)


def test_truncation_is_not_presented_as_an_answer(gallery, provider):
    provider.finish = "length"
    with client_for(gallery, provider) as client:
        assert client.post("/api/rag/explain", json={"query": "cup"}).status_code == 502


def test_concurrent_generation_is_bounded_and_recovers(gallery, provider):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    started, release = Event(), Event()
    original = provider.generator

    def slow_explain(*args):
        started.set()
        assert release.wait(5)
        return original.explain(*args)

    provider.generator = SimpleNamespace(
        model=original.model, base_url=original.base_url, explain=slow_explain
    )
    with (
        client_for(gallery, provider) as client,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        pending = pool.submit(client.post, "/api/rag/explain", json={"query": "cup"})
        assert started.wait(5)
        try:
            assert (
                client.post("/api/rag/explain", json={"query": "cup"}).status_code
                == 429
            )
            assert client.get("/api/search", params={"q": "cup"}).status_code == 200
        finally:
            release.set()
        assert pending.result(timeout=5).status_code == 200
        assert client.post("/api/rag/explain", json={"query": "cup"}).status_code == 200


def test_timeout_is_sanitized(gallery, provider, monkeypatch):
    import cir.rag

    def timed_out(*args, **kwargs):
        raise TimeoutError("SECRET")

    monkeypatch.setattr(
        cir.rag, "build_opener", lambda *args: SimpleNamespace(open=timed_out)
    )
    with client_for(gallery, provider) as client:
        response = client.post("/api/rag/explain", json={"query": "cup"})
        assert response.status_code == 504
        assert "SECRET" not in response.text


@pytest.mark.parametrize("ids", [[2, 2, 1], [1, 3, 2], [2], [2, 3, 999]])
def test_duplicate_reordered_missing_or_invented_references_are_rejected(
    gallery, provider, ids
):
    provider.answer = {
        "explanations": [
            {"image_id": i, "assessment": "match", "explanation": "Example"}
            for i in ids
        ]
    }
    with client_for(gallery, provider) as client:
        response = client.post(
            "/api/rag/explain",
            json={"query": "cup", "method": "similarity", "top_k": 3},
        )
        assert response.status_code == 502
