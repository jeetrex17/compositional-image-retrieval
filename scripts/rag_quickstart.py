"""Run the real retrieval + local RAG UI with just three COCO photos.

From the repository root: uv run python -m scripts.rag_quickstart
Start Ollama and pull qwen3-vl:2b-instruct first. This downloads photos and TinyCLIP,
not the full COCO gallery, and does not provide a detected-object index.
"""

import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from cir.coco import CocoCollection
from cir.models import CLIPEncoder
from cir.search import SearchIndex
from cir.web import create_app

PHOTOS = {
    139: "ffe0f0cec3b2e27aab1967229cdf0a0d7751dcdd5800322f0b8ac0dffb3b8a8d",
    285: "f3a2974ce3686332609124c70e3e6a2e3aca43fccf1cd1bd7c5c03820977f57d",
    39769: "dea9e7ef97386345f7cff32f9055da4982da5471c48d575146c796ab4563b04e",
}


def sample_photos(directory):
    directory.mkdir(parents=True, exist_ok=True)
    images = {}
    for image_id, digest in PHOTOS.items():
        path = directory / f"{image_id:012}.jpg"
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            url = f"https://s3.amazonaws.com/images.cocodataset.org/val2017/{path.name}"
            print(f"Downloading sample photo {image_id}…", flush=True)
            with urlopen(url, timeout=60) as response:
                content = response.read(4 * 1024 * 1024)
            if sha256(content).hexdigest() != digest:
                raise ValueError(
                    f"Sample photo {image_id} failed SHA-256 verification."
                )
            path.write_bytes(content)
        images[image_id] = path
    return images


def main():
    import torch
    import uvicorn
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/local/rag-demo"))
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    images = sample_photos(args.data_dir / "images")
    model_dir = args.data_dir / "tinyclip"
    model_files = [
        "config.json",
        "preprocessor_config.json",
        "tokenizer.json",
        "model.safetensors",
    ]
    if not all((model_dir / name).is_file() for name in model_files):
        snapshot_download(
            "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M",
            revision="a2a8c6eaa2549ad66eb7c31b85022bf58273a26c",
            allow_patterns=model_files,
            local_dir=model_dir,
        )
    # Keep retrieval off the GPU so the vision model has its memory available.
    torch.set_num_threads(2)
    encoder = CLIPEncoder(str(model_dir), device="cpu")
    vectors = []
    for path in images.values():
        with Image.open(path) as photo:
            vectors.append(encoder.encode_images([photo.convert("RGB")])[0])
    index = SearchIndex.build(list(images), vectors, model_id=encoder.model_id)
    print(f"Open http://127.0.0.1:{args.port}/?q=two+cats+on+a+couch", flush=True)
    uvicorn.run(
        create_app(CocoCollection(images, ()), index, encoder),
        host="127.0.0.1",
        port=args.port,
    )


if __name__ == "__main__":
    main()
