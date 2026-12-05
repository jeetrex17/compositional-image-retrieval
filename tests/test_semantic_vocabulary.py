import numpy as np

from cir.semantic_vocabulary import SemanticVocabulary


class NoLexicon:
    def assess(self, phrase, labels):
        return None, False


class TextEncoder:
    def __init__(self):
        self.calls = []

    def __call__(self, texts):
        self.calls.append(tuple(texts))
        features = {
            "dog": [1, 0, 0],
            "canine": [0.99, 0.02, 0],
            "cat": [0, 1, 0],
            "ambiguous": [1, 1, 0],
            "unrelated": [0, 0, 1],
            "companion": [0.99, 0.02, 0],
            "dog toy": [0.99, 0.02, 0],
        }
        return np.array([features[t.removeprefix("a photo of a ")] for t in texts])


def test_generalizes_using_encoder_and_reuses_prototypes_and_query():
    encoder = TextEncoder()
    linker = SemanticVocabulary(encoder, lexical=NoLexicon())
    assert linker.resolve("canine", ["dog", "cat"]) == "dog"
    count = len(encoder.calls)
    assert linker.resolve(" Canine ", ["cat", "dog"]) == "dog"
    assert len(encoder.calls) == count
    assert linker.resolve("companion", ["cat", "dog"]) == "dog"
    assert len(encoder.calls) == count + 1


def test_abstains_on_ambiguous_unrelated_and_misleading_compounds():
    linker = SemanticVocabulary(TextEncoder(), lexical=NoLexicon())
    for phrase in ["ambiguous", "unrelated", "dog toy"]:
        assert linker.resolve(phrase, ("cat", "dog")) is None
    assert linker.resolve("canine", ("cat",)) is None


def test_rejects_constraints_and_truncated_words_before_inference():
    encoder = TextEncoder()
    linker = SemanticVocabulary(encoder, lexical=NoLexicon())
    for phrase in [
        "hum",
        "two canines",
        "dog wearing a coat",
        "dog without a tail",
        "red dog",
        "no canines",
        "spotted dog",
        "dog left of cat",
        "dog?!",
    ]:
        assert linker.resolve(phrase, ("cat", "dog")) is None
    assert not encoder.calls


def test_lexicon_can_match_or_abstain_without_calling_the_encoder():
    class Lexicon:
        def assess(self, phrase, labels):
            return ("dog" if phrase == "hound" else None), True

    encoder = TextEncoder()
    linker = SemanticVocabulary(encoder, lexical=Lexicon())
    assert linker.resolve("hound", ["dog", "cat"]) == "dog"
    assert linker.resolve("violin", ["dog", "cat"]) is None
    assert not encoder.calls


def test_views_must_agree_and_have_a_clear_lead():
    def encode(texts):
        values = {
            "companion": [1, 0.1],
            "a photo of a companion": [1, -0.1],
            "friend": [1, 0],
            "a photo of a friend": [1, 0],
            "dog": [1, 0.1],
            "cat": [1, -0.1],
            "a photo of a dog": [1, 0.1],
            "a photo of a cat": [1, -0.1],
        }
        return [values[t] for t in texts]

    linker = SemanticVocabulary(encode, lexical=NoLexicon())
    assert linker.resolve("companion", ["dog", "cat"]) is None
    assert linker.resolve("friend", ["dog", "cat"]) is None


def test_functional_description_can_use_both_text_views():
    def encode(texts):
        return [[1, 0] if "chair" not in t else [0, 1] for t in texts]

    linker = SemanticVocabulary(encode, lexical=NoLexicon())
    assert linker.resolve("place to sleep", ["bed", "chair"]) == "bed"


def test_negations_quantities_and_nested_scene_clauses_abstain():
    encoder = TextEncoder()
    linker = SemanticVocabulary(encoder, lexical=NoLexicon())
    for phrase in (
        "zero dogs",
        "none of the dogs",
        "neither dog",
        "dog-free",
        "non-smoking",
        "device for taking photos behind a car",
        "tool for cutting next to a bike",
        "device for taking photos while driving",
        "puppy plays",
    ):
        assert linker.resolve(phrase, ["cat", "dog"]) is None
    assert not encoder.calls
