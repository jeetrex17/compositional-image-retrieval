"""Run the local search demo and its retrieval evaluations."""

import argparse
import json
import sys
from pathlib import Path

from .models import DEFAULT_BLIP_MODEL, DEFAULT_CLIP_MODEL

DEFAULT_DATA = Path("data/local/coco")
DEFAULT_INDEX = Path("data/local/index")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    data_options = argparse.ArgumentParser(add_help=False)
    data_options.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    model_options = argparse.ArgumentParser(add_help=False)
    model_options.add_argument("--model", default=DEFAULT_CLIP_MODEL)
    model_options.add_argument(
        "--device", default="auto", choices=("auto", "cpu", "mps", "cuda")
    )
    index_options = argparse.ArgumentParser(add_help=False)
    index_options.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    index_options.add_argument("--batch-size", type=positive_int, default=32)
    shared = [data_options, model_options, index_options]

    download = commands.add_parser(
        "download-coco",
        parents=[data_options],
        help="Download and verify COCO validation data",
    )
    download.set_defaults(run=prepare_coco)

    index = commands.add_parser(
        "index", parents=shared, help="Build the exact FAISS image index"
    )
    index.add_argument(
        "--limit-images",
        type=positive_int,
        help="Use the first N image IDs for a smoke run",
    )
    index.set_defaults(run=build_index)

    coco = commands.add_parser(
        "eval-coco",
        parents=shared,
        help="Measure caption-to-image Recall@1, @5 and @10",
    )
    coco.add_argument(
        "--limit-queries",
        type=positive_int,
        help="Use the first N captions for a smoke run",
    )
    coco.set_defaults(run=eval_coco)

    bivlc = commands.add_parser(
        "eval-bivlc", parents=[model_options], help="Run the BiVLC paired benchmark"
    )
    bivlc.add_argument(
        "--limit", type=positive_int, help="Use the first N trials for a smoke run"
    )
    bivlc.add_argument(
        "--viewer",
        action="store_true",
        help="Fetch a small smoke sample through the dataset viewer (requires --limit)",
    )
    bivlc.add_argument("--batch-size", type=positive_int, default=8)
    bivlc.add_argument(
        "--rerank",
        action="store_true",
        help="Compare the BLIP image–text matching model",
    )
    bivlc.add_argument(
        "--reranker-device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    bivlc.set_defaults(run=eval_bivlc)

    serve = commands.add_parser(
        "serve", parents=shared, help="Start the local browser demo"
    )
    serve.add_argument("--port", type=positive_int, default=8000)
    serve.add_argument(
        "--relation-index",
        type=Path,
        help="Optional packed object-pair index for grounded spatial search",
    )
    serve.add_argument(
        "--relation-method",
        choices=("regions", "pairs"),
        default="regions",
        help="Packed geometry used to build exact spatial postings and highlight objects",
    )
    serve.add_argument(
        "--scene-index", type=Path, help="Whole-scene index of predicted object boxes"
    )
    serve.add_argument(
        "--scene-images",
        type=Path,
        help="Indexed training photos as a COCO ZIP or flat JPEG directory",
    )
    serve.add_argument(
        "--layout-model",
        type=Path,
        help="OWLv2 checkpoint for spatial layouts; uses --holding-model if supplied",
    )
    serve.add_argument(
        "--layout-crop-model",
        type=Path,
        help="Local SigLIP2 checkpoint for checking layout detector proposals against their object phrases",
    )
    serve.add_argument(
        "--holding-model",
        type=Path,
        help="Local open-vocabulary detector checkpoint for holding searches",
    )
    serve.add_argument(
        "--holding-pose",
        type=Path,
        help="Local TorchVision Keypoint R-CNN weights; defaults to the checkpoint beside --holding-model",
    )
    serve.add_argument(
        "--holding-captions",
        type=Path,
        help="COCO archive for gallery captions when holding search is enabled",
    )
    serve.set_defaults(run=serve_demo)
    return parser


def prepare_coco(args):
    from .download import download_coco

    download_coco(args.data_dir)
    print(f"COCO validation data is ready in {args.data_dir}")


def image_batch(paths):
    from PIL import Image

    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return images


def build_index(args):
    import numpy as np

    from .coco import load_coco
    from .models import CLIPEncoder
    from .search import SearchIndex

    collection = load_coco(args.data_dir, args.limit_images)
    encoder = CLIPEncoder(args.model, args.device)
    ids = tuple(collection.images)
    vectors = []
    for offset in range(0, len(ids), args.batch_size):
        batch = ids[offset : offset + args.batch_size]
        vectors.append(
            encoder.encode_images(
                image_batch(collection.images[image_id] for image_id in batch)
            )
        )
        completed = offset + len(batch)
        if offset == 0 or completed == len(ids) or completed // 500 > offset // 500:
            print(f"Encoded {completed}/{len(ids)} images", file=sys.stderr)
    index = SearchIndex.build(ids, np.concatenate(vectors), model_id=args.model)
    index.save(args.index_dir)
    print(f"Indexed {len(ids)} images in {args.index_dir}")


def open_gallery(args):
    from .coco import load_coco
    from .models import CLIPEncoder
    from .search import SearchIndex

    index = SearchIndex.load(args.index_dir)
    if index.model_id != args.model:
        raise ValueError(
            f"Index was built with {index.model_id!r}. Use that model or rebuild the index."
        )
    collection = load_coco(args.data_dir, limit=len(index.image_ids))
    dense_ids = set(index.image_ids)
    validation_ids = set(collection.images)
    # create_app resolves and validates the extra IDs against the scene previews.
    expanded = getattr(args, "scene_images", None) and getattr(
        args, "scene_index", None
    )
    if dense_ids != validation_ids and not (expanded and validation_ids < dense_ids):
        raise ValueError(
            "The COCO image IDs differ from the index. Rebuild the index for this gallery."
        )
    return collection, index, CLIPEncoder(args.model, args.device)


def eval_coco(args):
    import numpy as np

    from .search import recall_at_k

    collection, index, encoder = open_gallery(args)
    captions = collection.captions[: args.limit_queries]
    ranked_ids = []
    for offset in range(0, len(captions), args.batch_size):
        batch = captions[offset : offset + args.batch_size]
        vectors = encoder.encode_texts([caption.text for caption in batch])
        ids, _ = index.search(vectors, top_k=10)
        ranked_ids.append(ids)
        completed = offset + len(batch)
        if completed // 5_000 > offset // 5_000:
            print(f"Evaluated {completed}/{len(captions)} captions", file=sys.stderr)
    report = {
        "model": args.model,
        "images": len(index.image_ids),
        "queries": len(captions),
        **recall_at_k(
            np.concatenate(ranked_ids), [caption.image_id for caption in captions]
        ),
    }
    print(json.dumps(report, indent=2))


def eval_bivlc(args):
    from .bivlc import evaluate_bivlc
    from .models import BLIPReranker, CLIPEncoder

    encoder = CLIPEncoder(args.model, args.device)
    reranker = (
        BLIPReranker(DEFAULT_BLIP_MODEL, args.reranker_device) if args.rerank else None
    )
    report = evaluate_bivlc(
        encoder, reranker, args.limit, args.batch_size, viewer=args.viewer
    )
    report["model"] = args.model
    if args.rerank:
        report["reranker_model"] = DEFAULT_BLIP_MODEL
    print(json.dumps(report, indent=2))


def serve_demo(args):
    import uvicorn

    from .web import create_app

    collection, index, encoder = open_gallery(args)
    path = args.relation_index
    if (
        path is None
        and args.index_dir == DEFAULT_INDEX
        and args.data_dir == DEFAULT_DATA
    ):
        default_path = Path("data/local/relations/coco-spatial.npz")
        path = default_path if default_path.is_file() else None
    relations = None
    if path is not None:
        from .relation_index import RelationIndex

        relations = RelationIndex.load(path)
    from .scene_index import SceneIndex

    scenes = (
        SceneIndex.load(args.scene_index)
        if args.scene_index is not None
        else SceneIndex.from_relation_index(relations)
        if relations is not None
        else None
    )
    holding_detector_factory = None
    if args.holding_model is not None:
        from .holding_detector import HoldingDetector, DEFAULT_POSE_PATH

        pose_path = (
            args.holding_pose or args.holding_model.parent / DEFAULT_POSE_PATH.name
        )
        if not args.holding_model.is_dir():
            raise ValueError("Holding detector checkpoint directory is missing.")
        if not pose_path.is_file():
            raise ValueError(
                f"Holding search requires wrist pose weights at {pose_path}. "
                "Use --holding-pose to select the local Keypoint R-CNN checkpoint."
            )
        if args.holding_captions is not None and not args.holding_captions.is_file():
            raise ValueError("COCO caption archive is missing.")

        def holding_detector_factory():
            return HoldingDetector(
                model_dir=args.holding_model, device=encoder.device, pose_path=pose_path
            )
    elif args.holding_captions is not None or args.holding_pose is not None:
        raise ValueError("Holding captions and pose options require --holding-model.")

    layout_detector_factory = None
    if args.layout_model is not None and args.layout_model != args.holding_model:
        from .holding_detector import HoldingDetector

        if not args.layout_model.is_dir():
            raise ValueError("Layout detector checkpoint directory is missing.")

        def layout_detector_factory():
            return HoldingDetector(model_dir=args.layout_model, device=encoder.device)

    layout_crop_factory = None
    if args.layout_crop_model is not None:
        from .layout_crops import load_crop_verifier

        if args.layout_model is None and args.holding_model is None:
            raise ValueError(
                "Layout crop verification requires a layout or holding detector."
            )
        if not args.layout_crop_model.is_dir():
            raise ValueError("Layout crop model checkpoint directory is missing.")

        def layout_crop_factory():
            return load_crop_verifier(args.layout_crop_model, encoder.device)

    caption_archive = args.holding_captions or (
        args.data_dir / "downloads" / "annotations_trainval2017.zip"
    )
    uvicorn.run(
        create_app(
            collection,
            index,
            encoder,
            relations,
            args.relation_method,
            scenes=scenes,
            scene_images=args.scene_images,
            holding_detector_factory=holding_detector_factory,
            holding_caption_archive=args.holding_captions,
            layout_detector_factory=layout_detector_factory,
            layout_crop_factory=layout_crop_factory,
            gallery_caption_archive=caption_archive if caption_archive.is_file() else None,
        ),
        host="127.0.0.1",
        port=args.port,
    )


def main(argv=None):
    args = make_parser().parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
