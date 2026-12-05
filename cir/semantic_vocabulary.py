"""Resolve unfamiliar object names against the categories available in a gallery."""

from functools import lru_cache
import re
from threading import RLock

import numpy as np


# Keep modifiers, counts, negation and scene clauses for whole-query retrieval.
# These words block approximations; they never assign an object category.
_CONSTRAINTS = frozenset(
    """
    a an the and or but no not never neither nor without except only all every some
    while when where before after beside alongside opposite among around across toward
    one two three four five six seven eight nine ten many several both pair
    left right above below behind beside between under over near inside outside
    in on off onto out with to from at by than is are was were has have
    who whose which that it his her their its my your
    red orange yellow green blue purple pink white black brown gray grey silver
    golden multicolored striped spotted wooden metal plastic broken open closed
    big small large little tiny tall short young old empty full
""".split()
)
# Definitional phrases may describe uses. Explicit scene clauses still go to
# description search, where all their words participate in retrieval.
_DEFINITION = re.compile(
    r"(?:a |an )?(?:device|machine|tool|appliance|instrument|place|piece of furniture) (?:for|to) ([a-z ]+)"
)
_WORDS = re.compile(r"[a-z]+(?: [a-z]+){0,7}")


def _eligible(text):
    words = text.split()
    if match := _DEFINITION.fullmatch(text):
        # The infinitive/gerund can describe a function. A second preposition,
        # quantifier, adjective filter or relative clause describes another scene.
        return not (_CONSTRAINTS & set(match[1].split()))
    # Unknown word sequences ending in an inflected verb are easily mistaken
    # for their subject ("puppy plays"). Exact lexical compounds ran first.
    if len(words) > 1 and words[-1].endswith(("s", "ed")):
        return False
    return len(words) <= 4 and not any(
        word in _CONSTRAINTS or word.endswith("ing") for word in words
    )


def _unit_rows(embeddings, count):
    rows = np.asarray(embeddings, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[0] != count or rows.shape[1] == 0:
        raise ValueError("The encoder must return one embedding per phrase")
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("The encoder must return finite nonzero embeddings")
    return rows / norms


class SemanticVocabulary:
    """Prefer lexical evidence; otherwise require agreement across two CLIP prompts."""

    def __init__(self, encode_texts, *, lexical=None):
        if lexical is None:
            from .lexical_vocabulary import LexicalVocabulary

            lexical = LexicalVocabulary()
        self._lexical = lexical
        self._encode = encode_texts
        self._lock = RLock()
        self._prototypes = lru_cache(maxsize=4)(self._encode_forms)
        self._cached = lru_cache(maxsize=512)(self._resolve)

    def resolve(self, phrase, labels):
        if not phrase:
            return None
        text = " ".join(phrase.lower().replace("-", " ").split())
        labels = tuple(sorted(set(labels)))
        if set(text.split()) & {
            "zero",
            "none",
            "neither",
            "non",
            "no",
            "without",
            "not",
            "free",
        }:
            return None
        if not labels or not _WORDS.fullmatch(text):
            return None
        with self._lock:
            return self._cached(text, labels)

    def _encode_forms(self, terms):
        prompts = [*terms, *(f"a photo of a {term}" for term in terms)]
        return _unit_rows(self._encode(prompts), len(prompts)).reshape(
            2, len(terms), -1
        )

    def _resolve(self, text, labels):
        label, known = self._lexical.assess(text, labels)
        if known:
            return label
        if len(labels) < 2 or len(text) < 4 or not _eligible(text):
            return None
        prototypes = self._prototypes(labels)
        query = self._encode_forms((text,))
        scores = (prototypes * query).sum(axis=2)
        best = scores.argmax(axis=1)
        if best[0] != best[1]:
            return None
        winner = best[0]
        runner_up = np.partition(scores, -2, axis=1)[:, -2]
        # Empirical cosine/margin gates for the demo's TinyCLIP text tower.
        # These are similarity measurements, not calibrated probabilities.
        if scores[1, winner] < 0.93 or (scores[:, winner] - runner_up).mean() < 0.03:
            return None
        label = labels[winner]
        # A leading class name may modify an entirely different object ("dog toy").
        if text.startswith(label + " "):
            return None
        return label
