"""Scene query grammar and bounded JPEG access for the browser demo."""

from pathlib import Path
import re
from zipfile import ZipFile


_DIRECTION = r"(?:(?:to the )?(?:left|right) of|above|below)"
_PHRASE = r"(?:a |an |the )?(.+?)"
_CHAIN = re.compile(
    rf"{_PHRASE} (?:is )?({_DIRECTION}) {_PHRASE},? (?:with|and) {_PHRASE} "
    rf"(?:is )?({_DIRECTION}|on the other side of) (?:that same|the same) (.+)"
)
_BETWEEN = re.compile(rf"{_PHRASE} (?:is )?(?:horizontally )?between (.+)")
_COCO_JPEG = re.compile(r"(?:(?:val|train)2017/)?([0-9]{12})\.jpg")
_MAX_JPEG_BYTES = 32 * 1024 * 1024


def _plural(noun):
    irregular = {
        "person": "people",
        "knife": "knives",
        "mouse": "mice",
        "sheep": "sheep",
        "skis": "skis",
        "scissors": "scissors",
    }
    if noun in irregular:
        return irregular[noun]
    if noun.endswith(("s", "sh", "ch", "x", "z")):
        return noun + "es"
    if noun.endswith("y") and len(noun) > 1 and noun[-2] not in "aeiou":
        return noun[:-1] + "ies"
    return noun + "s"


def _between_roles(text, labels):
    if text.startswith("two "):
        noun = next((n for n in labels if _plural(n) == text[4:]), None)
        return noun, noun
    parts = re.fullmatch(rf"{_PHRASE} and {_PHRASE}", text)
    return parts.groups() if parts else (None, None)


def parse_scene_query(query, labels):
    """Only route complete supported expressions with indexed nouns to grounded search."""
    text = " ".join(query.strip().lower().removesuffix(".").split())
    if match := _BETWEEN.fullmatch(text):
        first, remaining = match.groups()
        anchor, last = _between_roles(remaining, labels)
        clauses = [["first", "between", "anchor", "last"]]
    elif match := _CHAIN.fullmatch(text):
        first, d1, anchor, last, d2, repeated = match.groups()
        if anchor != repeated:
            return None
        d1 = d1.removeprefix("to the ").removesuffix(" of")
        if d2 == "on the other side of":
            d2 = {"left": "right", "right": "left", "above": "below", "below": "above"}[
                d1
            ]
        else:
            d2 = d2.removeprefix("to the ").removesuffix(" of")
        clauses = [["first", d1, "anchor"], ["last", d2, "anchor"]]
    else:
        return None
    if any(noun not in labels for noun in (first, anchor, last)):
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
