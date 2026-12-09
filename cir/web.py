"""Local browser demo for a built COCO retrieval index."""

from contextlib import asynccontextmanager
from hashlib import sha256
from itertools import product
import logging
from math import prod
from pathlib import Path
from threading import Lock, BoundedSemaphore
from typing import Annotated, Literal
from urllib.parse import urlsplit

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from fastapi.staticfiles import StaticFiles

from cir.coco import CocoCollection, iter_archive_captions
from cir.counted_support import match_counted_support, parse_counted_support
from cir.ranking import relation_rank_key
from cir.search import SearchIndex
from cir.scene_web import (
    SceneImages,
    canonical_noun,
    natural_query_kind,
    needs_semantic_ranking,
    option_labels,
    wording_note,
    parse_object_query,
    parse_relation_query,
    parse_scene_query,
)


STATIC_DIR = Path(__file__).with_name("static")
PAGE_HEADERS = {
    "Cache-Control": "no-cache",
    "Content-Security-Policy": "default-src 'self'; base-uri 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
}


class SceneRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    objects: dict[str, str] = Field(min_length=2, max_length=4)
    relations: list[list[str]] = Field(min_length=1, max_length=3)


class RelationshipRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subject: str = Field(min_length=1, max_length=80)
    relation: Literal["left", "right", "above", "below"]
    object: str = Field(min_length=1, max_length=80)


class RagRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=300)
    question: str = Field(default="Explain why these photos match the search, and identify any unsupported details.", min_length=1, max_length=600)
    method: Literal["auto", "similarity"] = "auto"
    top_k: int = Field(default=1, ge=1, le=3)
    relationship: RelationshipRequest | None = None


def create_app(
    collection: CocoCollection,
    index: SearchIndex,
    encoder,
    relations=None,
    relation_method="regions",
    scenes=None,
    scene_images=None,
    semantic_vocabulary=None,
    holding_detector_factory=None,
    holding_caption_archive=None,
    layout_detector_factory=None,
    layout_crop_factory=None,
    gallery_caption_archive=None,
    rag_generator=None,
) -> FastAPI:
    from .rag import RagGenerator, RagError

    rag_configuration_error = False
    if rag_generator is None:
        try:
            rag_generator = RagGenerator.from_env()
        except ValueError:
            rag_configuration_error = True
    rag_slot = BoundedSemaphore(1)
    image_ids = tuple(map(int, index.image_ids))
    dense_ids = frozenset(image_ids)
    images = {i: collection.images[i] for i in image_ids if i in collection.images}
    scene_names = scenes.image_ids if scenes is not None else ()
    scene_rows = {
        int(Path(name).stem): row
        for row, name in enumerate(scene_names)
        if Path(name).stem.isdecimal()
    }
    scene_ids = scene_rows.keys()
    if set(image_ids).difference(images, scene_ids):
        raise ValueError(
            "The dense index contains images outside the served photo sources."
        )
    captions = {
        caption.image_id: caption.text for caption in reversed(collection.captions)
    }
    relation_ids = {}
    pair_rows = {}
    spatial_postings = None
    if relations is not None:
        gallery_names = {path.name: image_id for image_id, path in images.items()}
        gallery_names.update(
            {
                name: int(Path(name).stem)
                for name in scene_names
                if Path(name).stem.isdecimal()
            }
        )
        for row, name in enumerate(relations.image_ids):
            if name not in gallery_names:
                raise ValueError(
                    "Relationship index contains files outside the served gallery."
                )
            relation_ids[name] = gallery_names[name]
            pair_rows[gallery_names[name]] = row

        if encoder is None:
            from .relation_postings import SpatialPostings

            spatial_postings = SpatialPostings.build(relations, relation_method)

    # The packed-pairs scorer is available only in the relationship index.
    pair_scenes = scenes if relations is None or relation_method == "regions" else None
    pair_labels = sorted(
        set(getattr(pair_scenes, "labels", ())) | set(getattr(relations, "labels", ()))
    )
    pair_count = len(
        set(relation_ids.values()).union(scene_ids if pair_scenes is not None else ())
    )
    encode_lock = Lock()
    if semantic_vocabulary is None:
        from .models import CLIPEncoder

        if isinstance(encoder, CLIPEncoder):
            from .semantic_vocabulary import SemanticVocabulary

            def encode_terms(texts):
                with encode_lock:
                    return encoder.encode_texts(texts)

            semantic_vocabulary = SemanticVocabulary(encode_terms)

    scene_photos = SceneImages(
        scenes.image_ids if scenes is not None else (), images, scene_images
    )

    gallery_caption_archive = gallery_caption_archive or holding_caption_archive
    if gallery_caption_archive is not None and scene_photos.extra:
        for image_id, text in iter_archive_captions(gallery_caption_archive, ("train",)):
            if image_id in scene_photos.extra and text.strip():
                captions.setdefault(image_id, text.strip())

    def read_candidate(image_id):
        path = images.get(image_id)
        return path if path is not None else scene_photos.read(image_id)

    def scene_detections(image_id):
        row = scene_rows.get(image_id)
        return scenes.detections_for_row(row) if row is not None else ()

    holding_search = None
    if holding_detector_factory is not None:
        from .holding import parse_holding
        from .holding_search import HoldingSearch

        holding_search = HoldingSearch(
            holding_detector_factory,
            read_candidate,
            scene_detections=scene_detections if scenes is not None else None,
            labels=scenes.labels if scenes is not None else (),
            resolver=semantic_vocabulary,
        )

    layout_search = None
    if holding_search is not None or layout_detector_factory is not None:
        from .open_layout import parse_layout
        from .open_layout_search import OpenLayoutSearch

        layout_search = OpenLayoutSearch(
            layout_detector_factory or (lambda: holding_search.detector),
            read_candidate,
            layout_crop_factory,
            scene_detections if scenes is not None else None,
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
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        for asset in ("style.css", "app.js"):
            version = sha256((STATIC_DIR / asset).read_bytes()).hexdigest()[:16]
            html = html.replace(f'"/static/{asset}"', f'"/static/{asset}?v={version}"')
        return Response(html, media_type="text/html", headers=PAGE_HEADERS)

    @app.get("/health")
    def health():
        return {"status": "ready", "image_count": len(image_ids)}

    @app.get("/api/gallery")
    def gallery():
        return {
            "image_count": len(image_ids),
            "results": [result(image_id) for image_id in image_ids[:8]],
        }

    @app.get("/api/rag")
    def rag_metadata():
        local = rag_generator is not None and urlsplit(rag_generator.base_url).hostname in (
            "localhost", "127.0.0.1", "::1"
        )
        return {
            "available": rag_generator is not None,
            "model": rag_generator.model if rag_generator is not None else None,
            "local": local,
            "message": (
                "RAG configuration is invalid. Check the server environment settings."
                if rag_configuration_error else
                "Start Ollama and pull the vision model to generate explanations on this computer."
                if local else
                "Selected photos and detection evidence will be sent to the configured vision API."
                if rag_generator is not None else "RAG is disabled on this server."
            ),
        }

    @app.post("/api/rag/explain")
    def explain_results(request: RagRequest):
        if rag_generator is None:
            raise HTTPException(503, rag_metadata()["message"])
        if not rag_slot.acquire(blocking=False):
            raise HTTPException(429, "An explanation is already running. Please wait and try again.")
        try:
            # Retrieve afresh on the server. Never accept client-supplied photos,
            # captions, boxes, image IDs, URLs or prompts masquerading as evidence.
            if request.relationship is not None:
                pair = request.relationship
                retrieval = search_relations(pair.subject, pair.relation, pair.object, request.top_k)
            else:
                retrieval = search(request.query, request.top_k, request.method)
            rows = retrieval["results"]
            if not rows:
                return {"query": request.query, "question": request.question,
                        "model": rag_generator.model, "explanations": [], "sources": [],
                        "message": "No photos matched this search. Try a different description."}
            explanations = rag_generator.explain(
                request.query, request.question, retrieval, read_candidate
            )
            return {"query": request.query, "question": request.question,
                    "model": rag_generator.model, "explanations": explanations,
                    "retrieval": {k: v for k, v in retrieval.items() if k != "results"},
                    "sources": rows}
        except RagError as error:
            raise HTTPException(error.status, str(error)) from None
        except OSError:
            raise HTTPException(503, "A retrieved photo could not be read. Run the search again.") from None
        finally:
            rag_slot.release()

    def with_similarity(rows, query, vector=None):
        """Attach full-query cosine for covered images while preserving result order."""
        covered = [row["image_id"] for row in rows if row["image_id"] in dense_ids]
        if encoder is None or not covered:
            return rows
        if vector is None:
            with encode_lock:
                vector = encoder.encode_texts([query])
        scores = dict(zip(covered, map(float, index.score_images(vector, covered)), strict=True))
        return [
            {**row, "similarity_score": scores[row["image_id"]]}
            if row["image_id"] in scores else row
            for row in rows
        ]

    def pixel_shortlist(query):
        with encode_lock:
            vector = encoder.encode_texts([query])
        ids, scores = index.search(vector, 24)
        return dict(zip(map(int, ids[0]), map(float, scores[0]), strict=True))

    def requires_layout_detector(query, spec):
        # Retain full-gallery search for completely supported, indexed layouts.
        if len(spec["objects"]) == 2:
            terms = parse_relation_query(query, pair_labels)
            if terms is None:
                return True
            nouns = (terms[0], terms[2])
            return not any(
                source is not None
                and all(option_labels(noun, source.labels) for noun in nouns)
                for source in (pair_scenes, relations)
            )
        return scenes is None or parse_scene_query(query, scenes.labels) is None

    def counted_support_results(query, spec, k):
        if encoder is None:
            raise HTTPException(503, "Counted layout search requires a text encoder.")
        with encode_lock:
            vector = encoder.encode_texts([query])
        ids, similarities = index.search(vector, 256)
        rows = []
        inspected = 0
        for image_id, similarity in zip(ids[0], similarities[0], strict=True):
            if image_id not in scene_rows:
                continue
            inspected += 1
            hit = match_counted_support(spec, scene_detections(image_id))
            if hit is not None:
                rows.append({
                    **result(int(image_id)), **hit, "similarity_score": float(similarity)
                })
        rows.sort(key=relation_rank_key)
        count, subject, support = spec
        return {
            "query": query,
            "open_layout": {"count": count, "subject": subject, "support": support},
            "candidate_count": inspected,
            "image_count": len(image_ids),
            "interpretation": (
                f"Looked for {count} distinct “{subject}” boxes on the same “{support}”. "
                "Box positions estimate contact. Relation score ranks the matches, with cosine similarity breaking ties."
            ),
            "results": rows[:k],
        }

    @app.get("/api/scenes/search")
    @app.get("/api/search")
    def search(
        q: Annotated[str, Query(min_length=1, max_length=300)],
        k: Annotated[int, Query(ge=1, le=24)] = 12,
        method: Literal["auto", "similarity"] = "auto",
    ):
        query = q.strip()
        if not query:
            raise HTTPException(
                status_code=422, detail="Enter a description to search."
            )

        if method == "auto" and scenes is not None:
            counted = parse_counted_support(query, scenes.labels)
            if counted is not None:
                return counted_support_results(query, counted, k)

        fallback = {}
        if (
            method == "auto"
            and holding_search is not None
            and (term := parse_holding(query)) is not None
        ):
            if encoder is None:
                raise HTTPException(503, "Holding search requires a text encoder.")
            try:
                candidates = pixel_shortlist(query)
                matches, conflicts = holding_search.search(term, candidates)
            except ImportError as error:
                logging.getLogger(__name__).exception(
                    "Holding model dependency is unavailable"
                )
                raise HTTPException(
                    503,
                    "Holding search requires the object detector and TorchVision pose runtime.",
                ) from error
            except (OSError, ValueError, RuntimeError) as error:
                logging.getLogger(__name__).exception("Holding search failed")
                raise HTTPException(
                    503, "Holding search could not inspect the candidate photos."
                ) from error
            rows = []
            for image_id, match in matches:
                evidence = match["evidence"]
                rows.append(
                    {
                        **result(int(image_id)),
                        **match,
                        "similarity_score": candidates[image_id],
                        "evidence": {
                            **evidence,
                            "object": {**evidence["object"], "label": term},
                        },
                    }
                )
            note = "The detector looks for a hand touching the object and a wrist on the same person's pose near that hand. The link estimates a possible hold in a single photo."
            if conflicts:
                note += (
                    f" In {conflicts} of the inspected photos, the object detectors disagreed. "
                    "Conflicting boxes were excluded."
                )
            return {
                "query": query,
                "conflict_image_count": conflicts,
                "holding": {"object": term},
                "candidate_count": len(candidates),
                "image_count": len(image_ids),
                "interpretation": note,
                "results": sorted(rows, key=relation_rank_key)[:k],
            }

        if method == "auto" and layout_search is not None:
            spec = parse_layout(query)
            if spec is not None and requires_layout_detector(query, spec):
                if encoder is None:
                    raise HTTPException(503, "Layout search requires a text encoder.")
                try:
                    candidates = pixel_shortlist(query)
                    matches = layout_search.search(spec, candidates, pair_labels)
                except (OSError, ValueError, RuntimeError, ImportError) as error:
                    logging.getLogger(__name__).exception(
                        "Open-vocabulary layout search failed"
                    )
                    raise HTTPException(
                        503, "Layout search could not inspect the candidate photos."
                    ) from error
                return {
                    "query": query,
                    "open_layout": spec,
                    "image_count": len(image_ids),
                    "candidate_count": len(candidates),
                    "interpretation": (
                        "Boxes show the detector's object predictions. "
                        + ("A second model compares each cropped region with its object phrase. " if layout_crop_factory is not None else "")
                        + "The layout is checked using their positions in the photo."
                    ),
                    "results": sorted(
                        (
                            {**result(i), **hit, "similarity_score": candidates[i]}
                            for i, hit in matches
                        ),
                        key=relation_rank_key,
                    )[:k],
                }

        if method == "auto":
            inferred = {}
            unresolved = []

            def resolve(phrase, labels):
                known = canonical_noun(phrase, labels)
                if known is not None or semantic_vocabulary is None:
                    return known
                label = semantic_vocabulary.resolve(phrase, labels)
                if label in labels:
                    inferred[phrase] = label
                    return label
                unresolved.append(phrase)
                return None

            matched = None
            kind = natural_query_kind(query)
            if kind == "scene" and scenes is not None:
                spec = parse_scene_query(query, scenes.labels, resolve)
                if spec is not None:
                    matched = natural_spatial_results(
                        query, k, spec=spec
                    )
            elif kind == "relationship":
                terms = parse_relation_query(query, pair_labels, resolve)
                if terms is not None:
                    matched = natural_spatial_results(
                        query, k, terms=terms
                    )
            elif kind == "object" and scenes is not None:
                noun = parse_object_query(query, scenes.labels, resolve)
                if noun is not None:
                    matched = object_results(query, noun, k, learned=bool(inferred))
            if matched is not None:
                if "results" in matched:
                    if inferred:
                        mapping = ", ".join(
                            f"“{phrase}” as {label}"
                            for phrase, label in inferred.items()
                        )
                        note = f"Interpreted {mapping} for box matching."
                        matched = {
                            **matched,
                            "inferred_categories": inferred,
                            "interpretation": (
                                note + " " + matched.get("interpretation", "")
                            ).strip(),
                        }
                    return {"query": query, **matched}
                fallback = matched
            elif unresolved and kind in {"relationship", "scene"}:
                phrases = ", ".join(f"“{word}”" for word in dict.fromkeys(unresolved))
                fallback = {
                    "interpretation": f"No confident box category for {phrases}. Searching by the full description."
                }

        if encoder is None:
            raise HTTPException(503, "Description search requires a text encoder.")
        with encode_lock:
            vectors = encoder.encode_texts([query])
        ids, scores = index.search(vectors, k)
        return {
            "query": query,
            **fallback,
            "image_count": len(image_ids),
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
            "results": [boxed_result(hit, labels) for hit in hits],
        }

    def boxed_result(hit, labels):
        return {
            **result(int(Path(hit.image_id).stem), float(hit.score)),
            "evidence": {
                var: {"label": labels[var], "box": list(map(float, box))}
                for var, box in hit.boxes.items()
            },
        }

    @app.post("/api/scenes/search")
    def structured_scene_search(
        spec: SceneRequest, k: Annotated[int, Query(ge=1, le=24)] = 12
    ):
        return scene_results(spec.model_dump(), k)

    @app.get("/api/relations")
    def relation_metadata():
        return {
            "available": scenes is not None or relations is not None,
            "labels": pair_labels,
            "image_count": pair_count,
        }

    @app.get("/api/relations/search")
    def search_relations(
        subject: Annotated[str, Query(min_length=1, max_length=80)],
        relation: Literal["left", "right", "above", "below"],
        target: Annotated[str, Query(alias="object", min_length=1, max_length=80)],
        k: Annotated[int, Query(ge=1, le=24)] = 12,
    ):
        if relations is None and scenes is None:
            raise HTTPException(503, "The gallery has no relationship index loaded.")
        subject = canonical_noun(subject.strip().lower(), pair_labels)
        target = canonical_noun(target.strip().lower(), pair_labels)
        if subject is None or target is None:
            raise HTTPException(422, "Choose two indexed object categories.")
        position = {"left": "left of", "right": "right of"}.get(relation, relation)
        query = f"{subject} {position} {target}"
        matched = natural_spatial_results(query, k, terms=(subject, relation, target))
        if matched is None:
            raise HTTPException(
                422, "Choose two categories available in the same relationship index."
            )
        if "results" not in matched:
            raise HTTPException(422, matched["interpretation"])
        return matched

    def natural_spatial_results(query, k, *, spec=None, terms=None):
        if spec is not None:
            descriptor = {"scene": spec}
            scene_source = scenes
        else:
            subject, relation, target = terms
            roles = {"subject": subject, "object": target}
            spec = {"objects": roles, "relations": [["subject", relation, "object"]]}
            descriptor = {"relationship": {**roles, "relation": relation}}
            scene_source = pair_scenes
        roles = spec["objects"]
        scene_options = (
            {
                role: option_labels(noun, scene_source.labels)
                for role, noun in roles.items()
            }
            if scene_source is not None
            else {}
        )
        pair_options = (
            [option_labels(noun, relations.labels) for noun in roles.values()]
            if terms is not None and relations is not None
            else []
        )
        if pair_options and prod(map(len, pair_options)) > 128:
            return {
                "interpretation": "This layout exceeds the combination limit of the pair index. The full description was used for image similarity."
            }
        use_scene = bool(scene_options) and all(scene_options.values())
        use_pairs = bool(pair_options) and all(pair_options)
        if not (use_scene or use_pairs):
            return None

        cosine = None
        if encoder is not None:
            with encode_lock:
                vector = encoder.encode_texts([query])
            ids, scores = index.search(vector, 256)
            cosine = {
                int(i): float(score)
                for i, score in zip(ids[0], scores[0], strict=True)
                if (use_scene and i in scene_rows) or (use_pairs and i in pair_rows)
            }

        rows = []
        if use_scene:
            from .scene_index import SceneQuery

            candidates = (
                [scene_rows[i] for i in cosine if i in scene_rows]
                if cosine is not None
                else None
            )
            hits = scene_source.search_groups(
                SceneQuery.from_dict(spec),
                scene_options,
                None if candidates is not None else k,
                candidate_rows=candidates,
            )
            rows.extend(boxed_result(hit, labels) for hit, labels in hits)
        if use_pairs:
            candidates = (
                [pair_rows[i] for i in cosine if i in pair_rows]
                if cosine is not None
                else None
            )
            for subject, target in product(*pair_options):
                rows.extend(grounded_results(subject, relation, target, k, candidates))

        unique = {}
        for hit in sorted(rows, key=lambda hit: -hit["score"]):
            unique.setdefault(hit["image_id"], hit)
        ranked = list(unique.values())
        count = (
            pair_count
            if use_scene and use_pairs
            else len(scene_ids)
            if use_scene
            else len(pair_rows)
        )
        response = {**descriptor, "image_count": count}
        if cosine is not None:
            response["candidate_count"] = len(cosine)
            ranked = [
                {**hit, "similarity_score": cosine[hit["image_id"]]} for hit in ranked
            ]
        response["results"] = sorted(ranked, key=relation_rank_key)[:k]
        notes = dict.fromkeys(
            note for noun in roles.values() if (note := wording_note(noun))
        )
        if notes:
            response["interpretation"] = " ".join(notes)
        return response

    def object_results(query, noun, k, *, learned=False):
        labels = option_labels(noun, scenes.labels)
        notes = [note] if (note := wording_note(noun)) else []
        preferred = cosine = None
        if (learned or needs_semantic_ranking(noun)) and encoder is not None:
            with encode_lock:
                vector = encoder.encode_texts([query])
            ids, scores = index.search(vector, len(image_ids))
            ordered_rows = np.fromiter(
                (scene_rows.get(i, -1) for i in ids[0]), dtype=np.intp
            )
            available = ordered_rows >= 0
            preferred = ordered_rows[available]
            cosine = np.full(len(scene_names), np.nan, dtype=np.float32)
            cosine[preferred] = scores[0][available]
            notes.append(
                "All photos with a matching detection and an embedding are ranked by similarity to your wording."
            )
        hits = scenes.search_objects(labels, limit=k, preferred_rows=preferred)
        rows = []
        for hit, label in hits:
            row = boxed_result(hit, {"subject": label})
            if cosine is not None:
                score = cosine[scene_rows[row["image_id"]]]
                if np.isfinite(score):
                    row["similarity_score"] = float(score)
            rows.append(row)
        response = {
            "object_query": noun,
            "image_count": len(scene_ids),
            "results": with_similarity(rows, query) if cosine is None else rows,
        }
        if notes:
            response["interpretation"] = " ".join(notes)
        return response

    def grounded_results(subject, relation, target, k, rows=None):
        if rows is None:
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
