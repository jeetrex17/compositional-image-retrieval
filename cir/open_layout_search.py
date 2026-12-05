"""Shortlist images, ground noun phrases in pixels, then evaluate their layout."""

from functools import cached_property, lru_cache
from io import BytesIO
from threading import Lock

from PIL import Image

from .open_layout import match_layout
from .scene_vocabulary import detector_prompt


class OpenLayoutSearch:
    def __init__(
        self, detector_factory, read_image, crop_factory=None, scene_detections=None
    ):
        self._factory = detector_factory
        self._crop_factory = crop_factory
        self._scene_detections = scene_detections
        self._read = read_image
        self._lock = Lock()
        self._cached = lru_cache(maxsize=512)(self._detect)

    @cached_property
    def detector(self):
        return self._factory()

    @cached_property
    def crop_verifier(self):
        return self._crop_factory()

    def _detect(self, image_id, prompts):
        source = self._read(image_id)
        if source is None:
            raise ValueError("Candidate image is missing")
        with Image.open(
            BytesIO(source) if isinstance(source, bytes) else source
        ) as image:
            with image.convert("RGB") as rgb:
                (detections,) = self.detector.detect_objects([rgb], prompts)
                if self._crop_factory is not None:
                    indexed = (
                        self._scene_detections(image_id)
                        if self._scene_detections
                        else ()
                    )
                    detections = self.crop_verifier.verify(
                        rgb, detections, prompts, indexed
                    )
                return rgb.size, detections

    def search(self, spec, ids, labels):
        objects = {
            role: detector_prompt(term, labels)
            for role, term in spec["objects"].items()
        }
        prompts = tuple(sorted(set(objects.values())))
        program = {**spec, "objects": objects}
        rows = []
        with self._lock:
            for image_id in ids:
                size, detections = self._cached(image_id, prompts)
                hit = match_layout(program, detections, size)
                if hit is not None:
                    rows.append((image_id, hit))
        return rows
