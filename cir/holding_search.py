"""On-demand pixel inspection of candidate photographs for a holding query."""

from functools import cached_property, lru_cache
from io import BytesIO
from threading import Lock

from PIL import Image

from .holding import bind_holding
from .scene_vocabulary import option_labels
from .witness_audit import iou


_MODIFIERS = frozenset(
    "small large tiny big red orange yellow green blue purple pink white black brown gray grey silver gold golden".split()
)


def compatible_categories(term, labels, resolver):
    """Resolve compatibility only for the independent scene detector cross-check."""
    words = term.replace("-", " ").split()
    while len(words) > 1 and words[0] in _MODIFIERS:
        words = words[1:]
    noun = " ".join(words)
    categories = set(option_labels(noun, labels))
    # A broad head noun such as "phone" covers the concrete class "cell phone".
    categories.update(label for label in labels if label.endswith(" " + noun))
    if not categories and resolver is not None:
        learned = resolver.resolve(noun, labels)
        if learned in labels:
            categories.add(learned)
    return frozenset(categories)


def check_scene_labels(detections, scene_rows, compatible):
    """Withhold disputed object proposals, preserving other objects in the photo."""
    strong = [row for row in scene_rows if row["score"] >= 0.85]
    if not strong:
        return detections, False
    retained = []
    disputed = False
    for detection in detections:
        if detection["label"] == "object":
            competing = {
                row["label"]
                for row in strong
                if iou(detection["box"], row["box"]) >= 0.75
            }
            if competing and competing.isdisjoint(compatible):
                disputed = True
                continue
        retained.append(detection)
    return retained, disputed


class HoldingSearch:
    def __init__(
        self,
        detector_factory,
        read_image,
        scene_detections=None,
        labels=(),
        resolver=None,
    ):
        self._detector_factory = detector_factory
        self._read_image = read_image
        self._scene_detections = scene_detections
        self._labels = labels
        self._resolver = resolver
        self._compatible = lru_cache(maxsize=256)(
            lambda term: compatible_categories(term, self._labels, self._resolver)
        )
        self._lock = Lock()
        self._check = lru_cache(maxsize=1024)(self._inspect)

    @cached_property
    def detector(self):
        return self._detector_factory()

    def _inspect(self, image_id, term):
        source = self._read_image(image_id)
        if source is None:
            raise ValueError("Candidate image is missing")
        with Image.open(
            BytesIO(source) if isinstance(source, bytes) else source
        ) as photo:
            with photo.convert("RGB") as rgb:
                (detections,) = self.detector.detect([rgb], term)
        disputed = False
        if self._scene_detections is not None:
            scene_rows = self._scene_detections(image_id)
            if scene_rows:
                detections, disputed = check_scene_labels(
                    detections, scene_rows, self._compatible(term)
                )
        return bind_holding(detections), disputed

    def search(self, term, candidates):
        # Include the object term in the cache key, including for negative results.
        # Serializing cache misses also prevents concurrent duplicate model loads.
        with self._lock:
            matches = []
            conflict_image_count = 0
            for image_id in candidates:
                match, disputed = self._check(image_id, term)
                conflict_image_count += disputed
                if match is not None:
                    matches.append((image_id, match))
        return matches, conflict_image_count
