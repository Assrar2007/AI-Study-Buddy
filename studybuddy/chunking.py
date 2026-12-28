"""Turn editable source text into sections, sentences and model-sized chunks.

A line starting with "# " begins a section. PDF pages and audio time ranges are written
that way at import, so every sentence keeps a readable location even after editing.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from .text import split_sentences

_HEADING = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t]*$", re.MULTILINE)


@dataclass(frozen=True)
class Section:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Sentence:
    text: str
    section: str


@dataclass(frozen=True)
class Chunk:
    index: int
    sentences: tuple[Sentence, ...]

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences)

    def around(self, sentence: Sentence, reach: int = 2) -> str:
        """The sentence with its neighbours: enough context to check a fact cheaply."""
        i = self.sentences.index(sentence)
        return " ".join(s.text for s in self.sentences[max(0, i - reach) : i + reach + 1])

    @property
    def sections(self) -> list[str]:
        return list(dict.fromkeys(s.section for s in self.sentences))

    @property
    def label(self) -> str:
        names = self.sections
        return names[0] if len(names) == 1 else f"{names[0]} to {names[-1]}"


def split_sections(source: str) -> list[Section]:
    parts: list[tuple[str, str]] = []
    matches = list(_HEADING.finditer(source))
    lead = source[: matches[0].start()] if matches else source
    if lead.strip():
        parts.append(("Introduction" if matches else "Notes", lead.strip()))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(source)
        body = source[match.end() : end].strip()
        if body:
            parts.append((match.group(1), body))
    sections, seen = [], {}
    for title, body in parts:
        seen[title] = seen.get(title, 0) + 1
        name = title if seen[title] == 1 else f"{title} ({seen[title]})"
        sections.append(Section(id=name, title=name, text=body))
    return sections


def _split_long(text: str, limit: int, count: Callable[[str], int]) -> list[str]:
    """Break one over-long sentence at word boundaries; nothing is dropped."""
    if count(text) <= limit:
        return [text]
    tokens = text.split()
    if len(tokens) == 1:
        middle = len(text) // 2
        halves = [text[:middle], text[middle:]]
    else:
        middle = len(tokens) // 2
        halves = [" ".join(tokens[:middle]), " ".join(tokens[middle:])]
    return [piece for half in halves for piece in _split_long(half, limit, count)]


def build_chunks(sections: list[Section], limit: int, count: Callable[[str], int]) -> list[Chunk]:
    """Pack whole sentences into chunks of at most `limit` tokens, in source order.

    Only short neighbouring sections share a chunk, because the model summarises mixed topics
    badly. Every sentence lands in exactly one chunk.
    """
    chunks: list[Chunk] = []
    current: list[Sentence] = []
    used = 0
    for section in sections:
        if current and used > limit // 8:
            chunks.append(Chunk(len(chunks), tuple(current)))
            current, used = [], 0
        for sentence in split_sentences(section.text):
            for piece in _split_long(sentence, limit, count):
                size = count(piece)
                if current and used + size > limit:
                    chunks.append(Chunk(len(chunks), tuple(current)))
                    current, used = [], 0
                current.append(Sentence(piece, section.title))
                used += size
    if current:
        chunks.append(Chunk(len(chunks), tuple(current)))
    return chunks
