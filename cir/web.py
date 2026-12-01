"""Local browser demo for a built COCO retrieval index."""

from contextlib import asynccontextmanager
from pathlib import Path
import re
from threading import Lock
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from fastapi.staticfiles import StaticFiles

from cir.coco import CocoCollection
from cir.search import SearchIndex
from cir.scene_web import SceneImages, parse_scene_query


STATIC_DIR = Path(__file__).with_name("static")
PAGE_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; base-uri 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
}


_SPATIAL_QUERY = re.compile(
    r"(?:a |an |the )?(.+?) (?:is )?((?:to the )?(?:left|right) of|above|below) "
    r"(?:a |an |the )?(.+)"
)


def parse_relation_query(query, labels):
    """Recognize a complete spatial statement with exactly two indexed noun phrases."""
    text = " ".join(query.lower().removesuffix(".").split())
    match = _SPATIAL_QUERY.fullmatch(text)
    if not match:
        return None
    subject, position, target = match.groups()
    if subject not in labels or target not in labels:
        return None
    return subject, position.removeprefix("to the ").removesuffix(" of"), target


class SceneRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    objects: dict[str, str] = Field(min_length=2, max_length=4)
    relations: list[list[str]] = Field(min_length=1, max_length=3)


def create_app(
    collection: CocoCollection,
    index: SearchIndex,
    encoder,
    relations=None,
    relation_method="regions",
    scenes=None,
    scene_images=None,
) -> FastAPI:
    image_ids = tuple(map(int, index.image_ids))
    images = {image_id: collection.images[image_id] for image_id in image_ids}
    captions = {
        caption.image_id: caption.text for caption in reversed(collection.captions)
    }
    relation_ids = {}
    spatial_postings = None
    if relations is not None:
        gallery_names = {path.name: image_id for image_id, path in images.items()}
        for name in relations.image_ids:
            if name not in gallery_names:
                raise ValueError(
                    "Relationship index contains files outside the served gallery."
                )
            relation_ids[name] = gallery_names[name]

        from .relation_postings import SpatialPostings

        spatial_postings = SpatialPostings.build(relations, relation_method)

    encode_lock = Lock()
    scene_photos = SceneImages(
        scenes.image_ids if scenes is not None else (), images, scene_images
    )

    @asynccontextmanager
    async def lifespan(_app):
        with scene_photos:
            yield

    app = FastAPI(title="Compositional Image Retrieval", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def result(image_id: int, score: float | None = None) -> dict:
        photo = {
            "image_id": image_id,
            "image_url": f"/images/{image_id}",
            "caption": captions.get(image_id),
            "score": score,
        }
        if image_id in scene_photos.extra:
            original = f"https://s3.amazonaws.com/images.cocodataset.org/train2017/{image_id:012}.jpg"
            return {**photo, "original_url": original}
        return photo

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(
            STATIC_DIR / "index.html", media_type="text/html", headers=PAGE_HEADERS
        )

    @app.get("/health")
    def health():
        return {"status": "ready", "image_count": len(images)}

    @app.get("/api/gallery")
    def gallery():
        return {
            "image_count": len(images),
            "results": [result(image_id) for image_id in image_ids[:8]],
        }

    @app.get("/api/search")
    def search(
        q: Annotated[str, Query(min_length=1, max_length=300)],
        k: Annotated[int, Query(ge=1, le=24)] = 12,
    ):
        query = q.strip()
        if not query:
            raise HTTPException(
                status_code=422, detail="Enter a description to search."
            )

        if scenes is not None and (spec := parse_scene_query(query, scenes.labels)):
            return {"query": query, **scene_results(spec, k)}

        if relations is not None and (
            terms := parse_relation_query(query, relations.labels)
        ):
            subject, position, target = terms
            return {
                "query": query,
                "relationship": {
                    "subject": subject,
                    "relation": position,
                    "object": target,
                },
                "results": grounded_results(subject, position, target, k),
            }

        with encode_lock:
            vectors = encoder.encode_texts([query])
        ids, scores = index.search(vectors, k)
        return {
            "query": query,
            "results": [
                result(int(image_id), float(score))
                for image_id, score in zip(ids[0], scores[0], strict=True)
            ],
        }

    @app.get("/api/scenes")
    def scene_metadata():
        return {
            "available": scenes is not None,
            "image_count": len(scenes.image_ids) if scenes is not None else 0,
            "labels": list(scenes.labels) if scenes is not None else [],
        }

    def scene_results(spec, k):
        if scenes is None:
            raise HTTPException(503, "Scene search requires a detected-object index.")
        from .scene_index import SceneQuery

        try:
            program = SceneQuery.from_dict(spec)
        except (ValueError, TypeError, KeyError) as error:
            raise HTTPException(422, str(error)) from error
        labels = dict(program.objects)
        if not set(labels.values()).issubset(scenes.labels):
            raise HTTPException(422, "Choose objects from the scene index.")
        hits = scenes.search(program, limit=k, method="bound")
        return {
            "scene": spec,
            "image_count": len(scenes.image_ids),
            "results": [
                {
                    **result(int(Path(hit.image_id).stem), float(hit.score)),
                    "evidence": {
                        var: {"label": labels[var], "box": list(map(float, box))}
                        for var, box in hit.boxes.items()
                    },
                }
                for hit in hits
            ],
        }

    @app.post("/api/scenes/search")
    def structured_scene_search(
        spec: SceneRequest, k: Annotated[int, Query(ge=1, le=24)] = 12
    ):
        return scene_results(spec.model_dump(), k)

    @app.get("/api/scenes/search")
    def natural_scene_search(
        q: Annotated[str, Query(min_length=1, max_length=300)],
        k: Annotated[int, Query(ge=1, le=24)] = 12,
    ):
        if scenes is None:
            raise HTTPException(503, "Scene search requires a detected-object index.")
        spec = parse_scene_query(q, scenes.labels)
        if spec is None:
            raise HTTPException(
                422,
                "Use a complete same-object or between query with indexed categories.",
            )
        return {"query": q, **scene_results(spec, k)}

    @app.get("/api/relations")
    def relation_metadata():
        return {
            "available": relations is not None,
            "labels": list(relations.labels) if relations is not None else [],
            "image_count": len(relation_ids),
        }

    @app.get("/api/relations/search")
    def search_relations(
        subject: Annotated[str, Query(min_length=1, max_length=80)],
        relation: Literal["left", "right", "above", "below"],
        target: Annotated[str, Query(alias="object", min_length=1, max_length=80)],
        k: Annotated[int, Query(ge=1, le=24)] = 12,
    ):
        if relations is None:
            raise HTTPException(503, "The gallery has no relationship index loaded.")
        subject, target = subject.strip().lower(), target.strip().lower()
        if subject not in relations.labels or target not in relations.labels:
            raise HTTPException(422, "Choose two indexed object categories.")
        return {"results": grounded_results(subject, relation, target, k)}

    def grounded_results(subject, relation, target, k):
        rows, _ = spatial_postings.top(subject, relation, target, limit=k)
        hits = relations.evidence_for(rows, subject, relation, target, relation_method)
        return [
            {
                **result(relation_ids[hit.image_id], float(hit.score)),
                "evidence": {
                    "subject": {
                        "label": subject,
                        "box": list(map(float, hit.subject_box)),
                    },
                    "object": {
                        "label": target,
                        "box": list(map(float, hit.object_box)),
                    },
                },
            }
            for hit in hits
            if hit.score > 0
            and hit.subject_box is not None
            and hit.object_box is not None
        ]

    def image_media_type(header: bytes):
        # COCO includes PNG payloads under canonical .jpg member names.
        return "image/png" if header.startswith(b"\x89PNG\r\n\x1a\n") else "image/jpeg"

    @app.get("/images/{image_id}")
    def image(image_id: int):
        path = images.get(image_id)
        if path is None:
            path = scene_photos.read(image_id)
        if isinstance(path, bytes):
            return Response(
                path,
                media_type=image_media_type(path[:8]),
                headers={"X-Content-Type-Options": "nosniff"},
            )
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="Image unavailable.")
        with path.open("rb") as file:
            media_type = image_media_type(file.read(8))
        return FileResponse(
            path, media_type=media_type, headers={"X-Content-Type-Options": "nosniff"}
        )

    return app
