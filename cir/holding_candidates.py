"""Retrieve candidates for pixel-level holding verification from COCO captions and vectors."""

from collections import defaultdict
import re

from .coco import iter_archive_captions


_WORDS = re.compile(r"[a-z0-9]+")
_PERSON = re.compile(
    r"\b(?:person|people|man|men|woman|women|lady|boy|girl|child|children|"
    r"gentleman|kid|he|she|his|her|someone|player)\b"
)
_HELD_BEFORE = re.compile(r"\b(?:hold|holds|holding|held)\s+(?:[a-z]+\s+){0,2}$")
_WRITING = re.compile(r"\b(?:write|writes|writing|drawing|draws)\b")
_HAND = re.compile(r"\s+(?:is )?in (?:his |her |their |one |a |the )?hands?\b")


class HoldingCandidates:
    """Caption text proposes photos for inspection. Only detector output can verify one."""

    def __init__(self, captions, allowed_ids):
        self._allowed = frozenset(map(int, allowed_ids))
        grouped = defaultdict(list)
        for image_id, text in captions:
            if image_id in self._allowed:
                grouped[image_id].append(text.casefold())
        self._documents = tuple((i, "\n".join(texts)) for i, texts in grouped.items())

    @classmethod
    def from_archive(cls, path, allowed_ids):
        return cls(iter_archive_captions(path), allowed_ids)

    def _caption_order(self, term, semantic_rank):
        words = _WORDS.findall(term.casefold())
        if not words:
            return []
        # Match whole adjacent tokens, optionally in their common plural form.
        phrase = r"[\s-]+".join(words)
        mention = re.compile(rf"\b{phrase}(?:s|es)?\b")
        scores = []
        for image_id, document in self._documents:
            if words[0] not in document:
                continue
            interaction = person = mentions = 0
            for text in document.splitlines():
                match = mention.search(text)
                if match is None:
                    continue
                mentions += 1
                human = bool(_PERSON.search(text))
                person += human
                interaction += human and bool(
                    _HELD_BEFORE.search(text[: match.start()])
                    or _HAND.match(text[match.end() :])
                    or _WRITING.search(text)
                )
            if mentions:
                scores.append(
                    (
                        -interaction,
                        -person,
                        -mentions,
                        semantic_rank.get(image_id, len(semantic_rank)),
                        image_id,
                    )
                )
        return [row[-1] for row in sorted(scores)]

    def select(self, object_term, semantic_ids, limit=24):
        """Interleave three caption-ranked candidates with one semantic candidate."""
        if type(limit) is not int or limit < 0:
            raise ValueError("Candidate limit must be a nonnegative integer")
        if not limit:
            return ()
        dense = dict.fromkeys(int(i) for i in semantic_ids if i in self._allowed)
        rank = {i: at for at, i in enumerate(dense)}
        caption = iter(self._caption_order(object_term, rank))
        semantic = iter(dense)
        chosen = {}
        while len(chosen) < limit:
            previous = len(chosen)
            for source in (caption, caption, caption, semantic):
                candidate = next((i for i in source if i not in chosen), None)
                if candidate is not None:
                    chosen[candidate] = None
                if len(chosen) == limit:
                    break
            if len(chosen) == previous:
                break
        return tuple(chosen)
