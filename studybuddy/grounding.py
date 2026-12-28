"""Checks that generated text is supported by the source, plus passage search."""

import math
import re
from collections import Counter

from .chunking import Chunk, Sentence
from .text import content_stems, normalise

_UNANSWERABLE = re.compile(
    r"^(?:un-?answerable|unanswered|unknown|none|n/?a|no answer|not (?:mentioned|stated|given|enough information).*|"
    r"(?:the question )?cannot be answered.*|i don'?t know)[.!]?$",
    re.IGNORECASE,
)


def parse_answer(raw: str) -> str | None:
    """Clean a model answer. Returns None when the model declined or gave nothing usable."""
    text = re.sub(r"^\s*(?:answer|a)\s*[:\-]\s*", "", raw, flags=re.IGNORECASE).strip().strip("\"“”")
    text = re.sub(r"^\([a-dA-D]\)\s*", "", text).strip()
    if not normalise(text) or _UNANSWERABLE.match(text):
        return None
    return text


def parse_question(raw: str) -> str | None:
    """Accept only a single, complete-looking question."""
    text = re.sub(r"^\s*(?:question|q)\s*\d*\s*[:.\-]\s*", "", raw, flags=re.IGNORECASE).strip()
    text = re.sub(r"\s+", " ", text)
    if not text.endswith("?") or text.count("?") > 1 or not 4 <= len(text.split()) <= 35:
        return None
    return text[0].upper() + text[1:]


def support(text: str, source: str) -> float:
    """Share of the content words in `text` that occur in `source`; 0 if any number is new."""
    numbers = set(re.findall(r"\d+(?:[.,]\d+)*", text))
    if numbers - set(re.findall(r"\d+(?:[.,]\d+)*", source)):
        return 0.0
    stems = content_stems(text)
    if not stems:
        return 0.0
    available = set(content_stems(source))
    return sum(s in available for s in stems) / len(stems)


def same_answer(a: str, b: str) -> bool:
    """Whether two short answers agree, tolerating extra words such as an article or unit."""
    left, right = Counter(content_stems(a)), Counter(content_stems(b))
    if not left or not right:
        return normalise(a) == normalise(b) != ""
    shared = sum((left & right).values())
    return 2 * shared / (sum(left.values()) + sum(right.values())) >= 0.66


def best_sentence(chunk: Chunk, answer: str, question: str) -> Sentence:
    """The sentence that best shows where an answer came from."""
    wanted, asked = set(content_stems(answer)), set(content_stems(question))

    def score(sentence: Sentence) -> float:
        stems = set(content_stems(sentence.text))
        return 2 * len(wanted & stems) / max(len(wanted), 1) + len(asked & stems) / max(len(asked), 1)

    return max(chunk.sentences, key=score)


def search(chunks: list[Chunk], query: str, limit: int = 3) -> list[tuple[Chunk, float]]:
    """Rank chunks with BM25. The number is the share of query words the chunk contains."""
    documents = [Counter(content_stems(c.text)) for c in chunks]
    terms = set(content_stems(query))
    if not documents or not terms:
        return []
    average = sum(sum(d.values()) for d in documents) / len(documents) or 1
    ranked = []
    for chunk, document in zip(chunks, documents):
        total = 0.0
        for term in terms & document.keys():
            containing = sum(term in d for d in documents)
            weight = math.log(1 + (len(documents) - containing + 0.5) / (containing + 0.5))
            count = document[term]
            total += weight * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * sum(document.values()) / average))
        if total:
            ranked.append((total, chunk, len(terms & document.keys()) / len(terms)))
    ranked.sort(key=lambda item: -item[0])
    return [(chunk, share) for _, chunk, share in ranked[:limit]]


def rank_sentences(chunks: list[Chunk]) -> list[tuple[float, Chunk, Sentence]]:
    """Score sentences by how much of the document's recurring vocabulary they carry."""
    frequency = Counter(s for c in chunks for s in content_stems(c.text))
    ranked = []
    for chunk in chunks:
        for position, sentence in enumerate(chunk.sentences):
            stems = content_stems(sentence.text)
            if len(stems) < 4 or len(stems) > 45 or sentence.text.endswith("?"):
                continue
            score = sum(math.log1p(frequency[s]) for s in set(stems)) / len(stems) ** 0.6
            if position == 0:
                score *= 1.15
            if re.match(r"(?:It|They|This|These|He|She|However|But|And)\b", sentence.text):
                score *= 0.8  # reads badly when lifted out of context
            ranked.append((score, chunk, sentence))
    return sorted(ranked, key=lambda item: -item[0])
