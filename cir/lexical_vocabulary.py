"""Match whole English noun phrases to indexed object classes using local WordNet."""

from functools import lru_cache
import re
from threading import Lock


# Detector class meanings where WordNet's first sense is unrelated or the
# category has a different compound spelling. Query synonyms come from WordNet.
_CLASS_SENSES = {
    "banana": "banana.n.02",
    "book": "book.n.02",
    "broccoli": "broccoli.n.02",
    "cake": "cake.n.03",
    "cell phone": "cellular_telephone.n.01",
    "hot dog": "hotdog.n.02",
    "keyboard": "computer_keyboard.n.01",
    "kite": "kite.n.03",
    "microwave": "microwave.n.02",
    "mouse": "mouse.n.04",
    "sports ball": "ball.n.01",
    "toaster": "toaster.n.02",
    "toilet": "toilet.n.02",
    "tv": "television_receiver.n.01",
    "wine glass": "wineglass.n.01",
}


def _local_wordnet():
    from nltk.corpus import wordnet

    wordnet.ensure_loaded()
    return wordnet


def _closest_label(sense, anchors):
    distances = [
        (distance, anchors[ancestor])
        for ancestor, distance in sense.hypernym_distances()
        if ancestor in anchors
    ]
    if not distances:
        return None
    nearest = min(distance for distance, _ in distances)
    labels = {label for distance, label in distances if distance == nearest}
    return next(iter(labels)) if len(labels) == 1 else None


def _sense_label(corpus, sense, anchors):
    label = _closest_label(sense, anchors)
    if label or sense.lexname() != "noun.animal":
        return label
    # Some young animals inherit only from "young mammal". Their WordNet
    # definitions still give the species as a complete noun phrase.
    match = re.fullmatch(
        r"(?:a |an )?(?:young|juvenile|adult) ([a-z ]+)", sense.definition()
    )
    if not match:
        return None
    species = corpus.synsets(match[1].replace(" ", "_"), pos="n")
    if species and species[0].lexname() == sense.lexname():
        return _closest_label(species[0], anchors)
    return None


def _frequency(sense, lemma):
    return sum(item.count() for item in sense.lemmas() if item.name().lower() == lemma)


class LexicalVocabulary:
    def __init__(self, loader=_local_wordnet):
        self._loader = loader
        self._lock = Lock()
        self._corpus = lru_cache(maxsize=1)(self._load)
        self._anchors = lru_cache(maxsize=8)(self._class_senses)
        self._assess = lru_cache(maxsize=1024)(self._lookup)

    def _load(self):
        try:
            return self._loader()
        except (ImportError, LookupError):
            return None

    def _class_senses(self, labels):
        corpus = self._corpus()
        anchors = {}
        for label in labels:
            if label in _CLASS_SENSES:
                anchors[corpus.synset(_CLASS_SENSES[label])] = label
            else:
                senses = corpus.synsets(label.replace(" ", "_"), pos="n")
                if senses:
                    anchors[senses[0]] = label
        return anchors

    def _lookup(self, key, labels):
        corpus = self._corpus()
        if corpus is None:
            return None, False
        senses = corpus.synsets(key, pos="n")
        if not senses:
            return None, False
        anchors = self._anchors(labels)
        matches = [_sense_label(corpus, sense, anchors) for sense in senses]
        first = matches[0]
        if first is None or all(match == first for match in matches):
            return first, True
        # In an ambiguous noun, require evidence for the dominant noun sense.
        lemma = corpus.morphy(key, "n") or key
        alternative = sum(
            _frequency(sense, lemma)
            for sense, match in zip(senses, matches, strict=True)
            if match != first
        )
        if _frequency(senses[0], lemma) >= 2 * (1 + alternative):
            return first, True
        return None, True

    def assess(self, phrase, labels):
        """Return (detector label, known noun); a known ambiguous noun abstains."""
        if not re.fullmatch(r"[a-zA-Z]+(?:[ -][a-zA-Z]+){0,4}", phrase):
            return None, False
        key = phrase.lower().replace(" ", "_")
        # The NLTK corpus reader seeks on shared file handles, including on cache misses.
        with self._lock:
            return self._assess(key, tuple(sorted(labels)))

    def resolve(self, phrase, labels):
        return self.assess(phrase, labels)[0]
