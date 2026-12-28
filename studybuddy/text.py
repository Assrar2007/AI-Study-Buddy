"""Small, dependency-free English text helpers shared by the other modules."""

import re

STOPWORDS = frozenset(
    """a about above after again against all almost also although always am among an and any are aren't as at
    be became because become becomes been before being below between both but by came can cannot could did do does
    doing done down due during each either else even ever every few first for from further gave get gets give given
    gives go goes had has have having he her here hers him his how however i if in into is isn't it its itself just
    keep kept known largely later least less let like made mainly make makes many may me might more most much must my
    near nearly neither no nor not now of off often on once one only or other others our out over own part per perhaps
    quite rather same second several she should since so some still such take taken takes than that the their them then
    there therefore these they third this those though through thus to together too toward two under until up upon us
    use used uses using usually very via was we well were what when where whether which while who whom whose why will
    with within without would yet you your called named e.g i.e etc""".split()
)

_ABBREVIATIONS = re.compile(
    r"(?:\b(?:Dr|Mr|Mrs|Ms|Prof|St|vs|etc|Fig|Figs|Eq|No|Vol|Ch|pp|al|approx|ca|cf|Inc|Ltd|Jr|Sr)|\be\.g|\bi\.e|\b[A-Z])\.$"
)
_WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")


def words(text: str) -> list[str]:
    return _WORD.findall(text)


def stem(word: str) -> str:
    """Fold simple inflections together, enough to match 'plants' with 'plant'."""
    word = word.lower().replace("’", "'").removesuffix("'s")
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            word = word[: -len(suffix)]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def content_stems(text: str) -> list[str]:
    return [stem(w) for w in words(text) if w.lower() not in STOPWORDS]


def normalise(text: str) -> str:
    return " ".join(w.lower() for w in words(text) if w.lower() not in {"a", "an", "the"})


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences. Blank lines and list items always end one."""
    sentences: list[str] = []
    for block in re.split(r"\n\s*\n|\n(?=\s*(?:[-*•‣▪]|\d{1,2}[.)])\s)", text):
        block = re.sub(r"\s+", " ", re.sub(r"^\s*[-*•‣▪]\s+", "", block)).strip()
        start = 0
        for match in re.finditer(r"[.!?。！？]+[\"'”’)\]]*\s+(?=[\"'“‘(\[]?[^\Wa-z_])", block):
            piece = block[start : match.end()].strip()
            if _ABBREVIATIONS.search(piece):
                continue
            sentences.append(piece)
            start = match.end()
        if block[start:].strip():
            sentences.append(block[start:].strip())
    return sentences


def looks_non_english(text: str) -> bool:
    """True when the text is unlikely to work with the English-centred pipeline."""
    tokens = [w.lower() for w in words(text)[:2000]]
    if len(tokens) < 40:
        return False
    return sum(t in STOPWORDS for t in tokens) / len(tokens) < 0.15
