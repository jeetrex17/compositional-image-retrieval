"""Scene query grammar and bounded JPEG access for the browser demo."""

from pathlib import Path
import re
from zipfile import ZipFile

from .scene_vocabulary import canonical_noun, shared_noun
from .scene_vocabulary import needs_semantic_ranking as needs_semantic_ranking
from .scene_vocabulary import option_labels as option_labels
from .scene_vocabulary import wording_note as wording_note


_REQUEST_PREFIX = re.compile(
    r"^(?:is there |(?:please )?(?:show me|find) "
    r"(?:(?:an? )?(?:photos?|pictures?|images?) of )?)"
)
_DIRECTION = (
    r"(?:(?:(?:to|on) the )?(?:left|right)(?: side)? of|above|below|underneath|under)"
)
_PHRASE = r"(?:a |an |the )?(.+?)"
_PAIR = re.compile(rf"{_PHRASE} (?:(?:is|are) )?({_DIRECTION}) {_PHRASE}")
_CHAIN = re.compile(
    rf"{_PHRASE} (?:(?:is|are) )?({_DIRECTION}) {_PHRASE},? (?:with|and) {_PHRASE} "
    rf"(?:(?:is|are) )?({_DIRECTION}|on the other side of) (?:that same|the same|that) (.+)"
)
_OPPOSITE = re.compile(
    rf"{_PHRASE} and {_PHRASE} (?:are )?on opposite sides of (?:the same |the |a |an )?(.+)"
)
_BETWEEN = re.compile(rf"{_PHRASE} (?:(?:is|are) )?(?:horizontally )?between (.+)")
_COCO_JPEG = re.compile(r"(?:(?:val|train)2017/)?([0-9]{12})\.jpg")
_MAX_JPEG_BYTES = 32 * 1024 * 1024


def _spatial_text(query):
    text = " ".join(query.lower().split()).rstrip(".!?").rstrip()
    return _REQUEST_PREFIX.sub("", text, count=1)


def _direction(phrase):
    if phrase in {"under", "underneath"}:
        return "below"
    for token in phrase.split():
        if token in {"left", "right", "above", "below"}:
            return token
    raise ValueError("Invalid spatial direction.")


def natural_query_kind(query):
    """Select one grammar so an unresolved layout cannot become a bare object."""
    text = _spatial_text(query)
    if any(pattern.fullmatch(text) for pattern in (_BETWEEN, _CHAIN, _OPPOSITE)):
        return "scene"
    if _PAIR.fullmatch(text):
        return "relationship"
    return "object"


def parse_object_query(query, labels, resolve=canonical_noun):
    """Match a complete object name with optional article and retrieval wrapper."""
    match = re.fullmatch(_PHRASE, _spatial_text(query))
    return resolve(match[1], labels) if match else None


def parse_relation_query(query, labels, resolve=canonical_noun):
    """Recognize a complete spatial statement with exactly two indexed noun phrases."""
    text = _spatial_text(query)
    match = _PAIR.fullmatch(text)
    if not match:
        return None
    subject, direction, target = match.groups()
    subject, target = resolve(subject, labels), resolve(target, labels)
    if subject is None or target is None:
        return None
    return subject, _direction(direction), target


def _between_roles(text):
    if match := re.fullmatch(r"(?:two|2) (.+)", text):
        return match[1], match[1]
    parts = re.fullmatch(rf"{_PHRASE} and {_PHRASE}", text)
    return parts.groups() if parts else (None, None)


def parse_scene_query(query, labels, resolve=canonical_noun):
    """Only route complete supported expressions with indexed nouns to grounded search."""
    text = _spatial_text(query)
    if match := _BETWEEN.fullmatch(text):
        first, remaining = match.groups()
        anchor, last = _between_roles(remaining)
        clauses = [["first", "between", "anchor", "last"]]
    elif match := _OPPOSITE.fullmatch(text):
        anchor, last, first = match.groups()
        clauses = [["first", "between", "anchor", "last"]]
    elif match := _CHAIN.fullmatch(text):
        first, d1, anchor, last, d2, repeated = match.groups()
        # Preserve a shared instance while resolving its two noun phrases.
        # Distinct model-inferred subclasses may map to the same coarse label.
        if (
            anchor != repeated
            and canonical_noun(anchor, labels) is None
            and canonical_noun(repeated, labels) is None
        ):
            return None
        anchor = shared_noun(resolve(anchor, labels), resolve(repeated, labels), labels)
        if anchor is None:
            return None
        d1 = _direction(d1)
        if d2 == "on the other side of":
            d2 = {"left": "right", "right": "left", "above": "below", "below": "above"}[
                d1
            ]
        else:
            d2 = _direction(d2)
        clauses = [["first", d1, "anchor"], ["last", d2, "anchor"]]
    else:
        return None
    first, anchor, last = (
        resolve(noun, labels) if noun else None for noun in (first, anchor, last)
    )
    if None in (first, anchor, last):
        return None
    return {
        "objects": {"first": first, "anchor": anchor, "last": last},
        "relations": clauses,
    }


class SceneImages:
    """Resolve only indexed COCO JPEG IDs, keeping one ZIP central directory in memory."""

    def __init__(self, names, val_paths, source=None):
        self.archive = None
        self.extra = {}
        ids = set()
        for name in names:
            match = _COCO_JPEG.fullmatch(name)
            if not match or int(match[1]) in ids:
                raise ValueError(f"Invalid or duplicate scene image ID: {name}")
            ids.add(int(match[1]))
        extras = ids.difference(val_paths)
        if extras:
            if source is None:
                raise ValueError("Expanded scene photos require --scene-images.")
            self._load(extras, Path(source))

    def _load(self, extras, source):
        if source.is_dir():
            root = source.resolve()
            for i in extras:
                path = root / f"{i:012}.jpg"
                if path.is_symlink() or not path.is_file():
                    raise ValueError(
                        f"Missing or invalid scene photograph: {path.name}"
                    )
                self.extra[i] = path
            return
        archive = ZipFile(source)
        try:
            for info in archive.infolist():
                match = _COCO_JPEG.fullmatch(info.filename)
                if not match:
                    continue
                i = int(match[1])
                if i not in extras:
                    continue
                if i in self.extra or not 0 < info.file_size <= _MAX_JPEG_BYTES:
                    raise ValueError(
                        f"Invalid JPEG entry in the scene archive: {info.filename}"
                    )
                self.extra[i] = info
            if self.extra.keys() != extras:
                raise ValueError("Scene photo archive is missing indexed images.")
        except BaseException:
            archive.close()
            raise
        self.archive = archive

    def read(self, image_id):
        entry = self.extra.get(image_id)
        if entry is not None and self.archive is not None:
            return self.archive.read(entry)
        return entry

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.archive is not None:
            self.archive.close()
