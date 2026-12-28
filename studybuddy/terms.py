"""Find words in the source worth asking about, without a second model download."""

import re
from collections import Counter
from dataclasses import dataclass

from .chunking import Chunk, Sentence
from .text import STOPWORDS, normalise, stem, words

_NUMBER = re.compile(
    r"(?<![\w.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s?%|\s?°\s?[CF]|\s(?:percent|million|billion|trillion|thousand|years?|days?|hours?"
    r"|minutes?|seconds?|metres?|meters?|kilometres?|kilometers?|km|cm|mm|kg|grams?|degrees|volts?|joules?|chromosomes|bones))?(?!\w)"
)
_RUN = re.compile(r"[^\W\d_][\w’'\-]*(?: [^\W\d_][\w’'\-]*)*")
# "Committee of Public Safety", "Declaration of the Rights of Man"
_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_LINKED_NAME = re.compile(r"[A-Z][\w’'-]+(?: [A-Z][\w’'-]+)*(?: of(?: the)? [A-Z][\w’'-]+(?: [A-Z][\w’'-]+)*)+")
_OBJECT_STARTS = frozenset("it the a an them its their his her this these that".split())
_WEAK_ENDINGS = ("ly", "ed", "ing", "ous", "ive", "ful", "able", "ible", "less")
_WEAK_WORDS = frozenset(
    """important different various common large small high low great main major new old good example examples way ways
    thing things number numbers kind type types form forms process processes amount result results general certain
    helps help include includes including produce produces contains contain occurs occur becomes means allows depends
    requires provides creates moves lies acts enters leaves begins ends breaks carries consists refers appears remains
    increases decreases lead leads cause causes run runs called long short time times people place places year years""".split()
)


@dataclass(frozen=True)
class Term:
    text: str
    kind: str  # "year", "number", "name" or "term"
    sentence: Sentence
    chunk: int
    score: float


def _trim(tokens: list[str]) -> list[str]:
    # Lower-case comparison on purpose: "General" in "Estates General" is part of a name.
    while tokens and (tokens[0] in _WEAK_WORDS or tokens[0].lower().endswith("ly")):
        tokens = tokens[1:]
    if len(tokens) > 1 and tokens[-1].lower().endswith("ly"):  # "pumps roughly"
        tokens = tokens[:-2]
    while tokens and (tokens[-1] in _WEAK_WORDS or tokens[-1].endswith(_WEAK_ENDINGS)):
        tokens = tokens[:-1]
    return tokens


def _phrases(sentence: str) -> list[str]:
    phrases = []
    for run in _RUN.findall(sentence):
        current: list[str] = []
        tokens = run.split(" ")
        for position, token in enumerate([*tokens, "the"]):
            if token.lower() in STOPWORDS:
                # "pumps it", "stores the": a lower-case word just before an object is a verb.
                if current and token.lower() in _OBJECT_STARTS and position < len(tokens) and current[-1].islower():
                    current = current[:-1]
                kept = _trim(current)
                if 1 <= len(kept) <= 3:
                    phrases.append(" ".join(kept))
                current = []
            else:
                current.append(token)
    return phrases


def find_terms(chunks: list[Chunk]) -> list[Term]:
    """Return one entry per distinct term, best first, each tied to its most telling sentence."""
    frequency = Counter(stem(w) for chunk in chunks for w in words(chunk.text) if w.lower() not in STOPWORDS)
    mid_sentence_capitals = {
        w for chunk in chunks for s in chunk.sentences for w in words(s.text)[1:] if w[0].isupper()
    }
    best: dict[str, Term] = {}
    for chunk in chunks:
        for sentence in chunk.sentences:
            if not 6 <= len(words(sentence.text)) <= 60 or sentence.text.endswith("?"):
                continue
            found: list[tuple[str, str, float]] = []
            for match in _NUMBER.finditer(sentence.text):
                value = match.group().strip()
                year = bool(re.fullmatch(r"1[0-9]{3}|20[0-9]{2}", value))
                # The day in "14 July" or "July 14" makes a poor question on its own.
                before, after = sentence.text[: match.start()], sentence.text[match.end() :]
                day = not year and (re.match(rf"(?:st|nd|rd|th)?\s{_MONTH}\b", after) or re.search(rf"\b{_MONTH}\s$", before))
                if (year or len(value) > 1) and not day:
                    found.append((value, "year" if year else "number", 3.0))
            linked = [m.group() for m in _LINKED_NAME.finditer(sentence.text)]
            found += [(name, "name", 4.0) for name in linked if len(name.split()) <= 7]
            for phrase in _phrases(sentence.text):
                tokens = phrase.split()
                if any(phrase in name for name in linked):
                    continue
                capital = next((i for i, t in enumerate(tokens) if any(c.isupper() for c in t)), 0)
                if capital:  # "enzyme RuBisCO" -> "RuBisCO"
                    tokens = tokens[capital:]
                    phrase = " ".join(tokens)
                if len(phrase) < 3 or (len(tokens) == 1 and len(phrase) < 5 and not phrase.isupper()):
                    continue
                is_name = any(any(c.isupper() for c in t[1:]) for t in tokens) or all(
                    t[0].isupper() and t in mid_sentence_capitals for t in tokens
                )
                score = sum(frequency[stem(t)] for t in tokens) / len(tokens) ** 0.5 + (1.5 if is_name else 0)
                position = sentence.text.find(phrase)
                before, after = sentence.text[:position], sentence.text[position + len(phrase) :]
                if re.match(r"(?:\s\([^)]*\))?\s(?:is|are|was|were|refers to|means)\s(?:an?|the)\b", after) and len(before) < 6:
                    score += 4
                if re.search(r"\b(?:called|named|known as|termed)\s(?:the\s|an?\s)?$", before):
                    score += 4
                found.append((phrase, "name" if is_name else "term", score))
            for text, kind, score in found:
                key = normalise(text)
                if key and (key not in best or score > best[key].score):
                    best[key] = Term(text, kind, sentence, chunk.index, score)
    return sorted(best.values(), key=lambda t: -t.score)


_NAME = r"(?P<term>[^\W\d_][\w’'\-]*(?: [^\W\d_][\w’'\-]*){0,3})"
_DEFINITIONS = [
    # "Osmosis is the movement of water...", "The sinoatrial node, ..., acts as the pacemaker"
    re.compile(rf"^(?:The |An? )?{_NAME}(?: \([^)]*\)|,[^,]+,)? (?:is|are|was|were|means|refers to|(?:acts?|serves?) as) (?P<meaning>(?:an?|the) .+?)[.!]?$"),
    # "a green pigment called chlorophyll"
    re.compile(rf"\b(?P<meaning>an? (?:[\w\-]+ ){{1,5}}?)(?:called|known as|named) (?:the |an? )?{_NAME}(?=[,.;)]|$)"),
    # "the Bastille, a royal fortress and prison in Paris."
    re.compile(rf"\b(?:[Tt]he |^){_NAME}, (?P<meaning>an? [^,;.]+)(?=[,;.]|$)(?!, (?:and|or)\b)"),
]


def find_definitions(chunk: Chunk) -> list[dict]:
    """Definitions the source states outright. The model isn't asked: it guesses from nearby words."""
    found: dict[str, dict] = {}
    for sentence in chunk.sentences:
        for pattern in _DEFINITIONS:
            for match in pattern.finditer(sentence.text):
                term, meaning = match["term"].strip(), match["meaning"].strip()
                tokens = words(term)
                if tokens[0].lower() in STOPWORDS or tokens[-1].lower() in STOPWORDS or len(words(meaning)) < 2:
                    continue
                found.setdefault(
                    normalise(term), {"term": term, "meaning": meaning, "quote": sentence.text, "section": sentence.section}
                )
    return list(found.values())


def spread_over_chunks(terms: list[Term], wanted: int) -> list[Term]:
    """Take terms from every chunk in turn, so questions cover the whole source."""
    queues: dict[int, list[Term]] = {}
    for term in terms:
        queues.setdefault(term.chunk, []).append(term)
    picked: list[Term] = []
    while len(picked) < wanted and any(queues.values()):
        for index in sorted(queues):
            if queues[index]:
                picked.append(queues[index].pop(0))
    return picked[:wanted]
