"""Natural-language object names and the COCO labels that can support them."""

# Each alias names the same search category. Narrower descriptions belong in
# _PERSON_TERMS so that the UI can disclose what the detector actually sees.
_ALIASES = {
    "human": "person",
    "human being": "person",
    "individual": "person",
    "lady": "woman",
    "gentleman": "man",
    "guy": "man",
    "kid": "child",
    "automobile": "car",
    "motor car": "car",
    "motorcar": "car",
    "bike": "bicycle",
    "motorbike": "motorcycle",
    "aeroplane": "airplane",
    "lorry": "truck",
    "sofa": "couch",
    "mobile phone": "cell phone",
    "cellphone": "cell phone",
    "television": "tv",
    "television set": "tv",
    "notebook computer": "laptop",
    "laptop computer": "laptop",
    "fridge": "refrigerator",
    "hair dryer": "hair drier",
    "blow dryer": "hair drier",
    "settee": "couch",
    "doughnut": "donut",
    "rucksack": "backpack",
    "knapsack": "backpack",
    "traffic signal": "traffic light",
    "fireplug": "fire hydrant",
    "remote control": "remote",
    "tennis racquet": "tennis racket",
    "teddy": "teddy bear",
    "baseball mitt": "baseball glove",
}

_PERSON_TERMS = frozenset(("man", "woman", "boy", "girl", "child", "adult", "baby"))
_GROUPS = {
    "vehicle": (
        "car",
        "truck",
        "bus",
        "motorcycle",
        "bicycle",
        "train",
        "boat",
        "airplane",
    ),
    "road vehicle": ("car", "truck", "bus", "motorcycle", "bicycle"),
    "motor vehicle": ("car", "truck", "bus", "motorcycle"),
    "animal": (
        "bird",
        "cat",
        "dog",
        "horse",
        "sheep",
        "cow",
        "elephant",
        "bear",
        "zebra",
        "giraffe",
    ),
    "furniture": ("bed", "chair", "couch", "dining table", "bench"),
}
_IRREGULAR = {
    "person": "people",
    "man": "men",
    "woman": "women",
    "child": "children",
    "gentleman": "gentlemen",
    "knife": "knives",
    "mouse": "mice",
    "sheep": "sheep",
    "skis": "skis",
    "scissors": "scissors",
    "furniture": "furniture",
}


def _plural(noun):
    if noun in _IRREGULAR:
        return _IRREGULAR[noun]
    if noun.endswith(("s", "sh", "ch", "x", "z")):
        return noun + "es"
    if noun.endswith("y") and len(noun) > 1 and noun[-2] not in "aeiou":
        return noun[:-1] + "ies"
    return noun + "s"


def _forms():
    names = {name: name for name in (*_PERSON_TERMS, *_GROUPS)}
    names.update(_ALIASES)
    return {
        form: token for name, token in names.items() for form in (name, _plural(name))
    }


_NOUN_FORMS = _forms()


def _options(token, labels):
    if token in labels:
        return (token,)
    options = ("person",) if token in _PERSON_TERMS else _GROUPS.get(token, ())
    return tuple(label for label in options if label in labels)


def canonical_noun(noun, labels):
    """Return a search term, retaining any detail beyond a single detector label."""
    if not noun:
        return None
    noun = " ".join(noun.lower().replace("-", " ").split())
    if noun in labels:
        return noun
    token = _NOUN_FORMS.get(noun)
    if token and _options(token, labels):
        return token
    return next((label for label in labels if noun == _plural(label)), None)


def option_labels(noun, labels):
    """Return the available detector categories for a natural-language term."""
    return _options(canonical_noun(noun, labels), labels)


def needs_semantic_ranking(noun):
    return noun in _PERSON_TERMS


def wording_note(noun):
    """Describe a proxy or broad category used in the spatial interpretation."""
    if noun in _PERSON_TERMS:
        return "Person boxes establish position. Age and gender are unverified."
    if noun in _GROUPS:
        return f"{noun.capitalize()} includes " + ", ".join(_GROUPS[noun]) + "."
    return None


def shared_noun(first, repeated, labels):
    """Keep a specific referent when a later phrase refers to it more broadly."""
    a, b = canonical_noun(first, labels), canonical_noun(repeated, labels)
    if a == b:
        return a
    for specific, general in ((a, b), (b, a)):
        if specific in _PERSON_TERMS and general == "person":
            return specific
        if specific in _GROUPS.get(general, ()):
            return specific
    return None


def detector_prompt(term, labels):
    """Normalize known noun forms without broadening an unfamiliar detector prompt."""
    return canonical_noun(term, labels) or _NOUN_FORMS.get(term, term)
