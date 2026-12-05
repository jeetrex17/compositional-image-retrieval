import pytest

from cir.lexical_vocabulary import LexicalVocabulary


def test_missing_optional_resource_can_defer_to_embeddings():
    def unavailable():
        raise LookupError("No local corpus")

    linker = LexicalVocabulary(unavailable)
    assert linker.assess("kitten", ["cat"]) == (None, False)
    assert linker.resolve("kitten", ["cat"]) is None


@pytest.fixture(scope="module")
def dictionary():
    pytest.importorskip("nltk")
    from nltk.corpus import wordnet

    try:
        wordnet.ensure_loaded()
    except LookupError:
        pytest.skip("local optional WordNet corpus unavailable")
    return LexicalVocabulary(lambda: wordnet)


@pytest.mark.parametrize(
    "word,target",
    [
        ("tabbies", "cat"),
        ("school bus", "bus"),
        ("kitten", "cat"),
        ("foal", "horse"),
        ("cub", None),
        ("kit", None),
        ("border collie", "dog"),
        ("speedboat", "boat"),
        ("fire engine", "truck"),
        ("unicorn", None),
        ("hum", None),
        ("tender", None),
        ("flying saucer", None),
    ],
)
def test_unlisted_noun_senses(dictionary, word, target):
    labels = ("cat", "dog", "bus", "boat", "person", "truck", "bear", "horse")
    assert dictionary.assess(word, labels) == (target, True)


def test_complete_phrases_and_available_labels(dictionary):
    assert dictionary.assess("border collie", ["cat"]) == (None, True)
    assert dictionary.assess("the green border collie", ["dog"]) == (None, False)
    assert dictionary.assess("dogs that are running", ["dog"]) == (None, False)
