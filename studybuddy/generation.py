"""Build study material from chunks.

FLAN-T5-base can't write a whole quiz or a set of flashcards in one go, but it is reliable at
two narrow jobs: writing a question for a known answer, and answering a question from a
passage. So answers always come from the source, the model writes the question, and the model
must then find the same answer again before a question is kept.
"""

import random
import re
from collections.abc import Callable

from .chunking import Chunk
from .errors import StudyBuddyError
from .grounding import (
    best_sentence, parse_answer, parse_question, rank_sentences, same_answer, search, support,
)
from .terms import Term, find_definitions, find_terms, spread_over_chunks
from .text import content_stems, normalise, split_sentences, words

Progress = Callable[[float, str], None]

MIN_WORDS = 25
_QA = (
    "Read the passage and answer the question. If the question cannot be answered from the passage, "
    'say "unanswerable".\n\nPassage: {passage}\n\nQuestion: {question}\nAnswer:'
)
_QUESTION = 'Generate a question about the text whose answer is "{answer}".\n\nText: {text}\n\nQuestion:'
_SUMMARY = "Article: {text}\n\nWhat are the highlights of this article?"
_EXPLAIN = "Explain this passage to a beginner in plain language.\n\n{text}\n\nExplanation:"


def _silent(fraction: float, message: str) -> None:
    pass


def require_material(chunks: list[Chunk]) -> None:
    count = sum(len(words(c.text)) for c in chunks)
    if count < MIN_WORDS:
        raise StudyBuddyError(
            f"There are only {count} words to work with. Add at least {MIN_WORDS} words of source material, or include more sections."
        )


def _checked_prose(raw: str, chunk: Chunk) -> str | None:
    """Keep model prose only if it is substantial and its words and numbers come from the chunk."""
    text = raw.strip()
    if text and text[-1] not in ".!?":  # ran out of room mid-sentence
        text = text[: max(text.rfind(m) for m in ".!?") + 1]
    text = " ".join(dict.fromkeys(split_sentences(text)))  # the model sometimes repeats itself
    if len(words(text)) < 8 or support(text, chunk.text) < 0.8:
        return None
    return text


def _condense(chunks: list[Chunk], prompt: str, model, progress: Progress, verb: str) -> list[str | None]:
    results = []
    for start in range(0, len(chunks), 4):
        batch = chunks[start : start + 4]
        progress(start / len(chunks), f"{verb} {batch[0].label} (part {start + 1} of {len(chunks)})")
        replies = model.generate([prompt.format(text=c.text) for c in batch], max_new_tokens=130)
        results += [_checked_prose(raw, chunk) for raw, chunk in zip(replies, batch)]
    return results


def make_summary(chunks: list[Chunk], model, progress: Progress = _silent) -> dict:
    require_material(chunks)
    ranked = rank_sentences(chunks)
    order = {id(s): (c.index, i) for c in chunks for i, s in enumerate(c.sentences)}
    # With many parts, open with the best sentence from up to six of them.
    best = {c.index: s for _, c, s in reversed(ranked)}
    strongest = list(dict.fromkeys(c.index for _, c, _ in ranked))[:6] if len(chunks) > 3 else []
    top = [best[i] for i in sorted(strongest)]
    condensed = _condense(chunks, _SUMMARY, model, progress, "Summarising")
    parts = []
    for chunk, text in zip(chunks, condensed):
        mine = [s for _, c, s in ranked if c is chunk and s not in top and not (text and support(s.text, text) > 0.8)]
        points = sorted(mine[: max(2, len(chunk.sentences) // 4)], key=lambda s: order[id(s)])
        if text or points:
            parts.append(
                {"title": chunk.label, "summary": text, "points": [{"text": s.text, "section": s.section} for s in points]}
            )
    if not parts:
        raise StudyBuddyError("This material has no complete sentences to summarise. Add some full sentences and try again.")
    return {"overview": [{"text": s.text, "section": s.section} for s in top], "parts": parts}


_REASONS = re.compile(
    r"\b(?:because|therefore|thus|hence|so that|as a result|due to|causes?d?|leads? to|led to|results? in|in order to"
    r"|which (?:is why|means|allows|ended|caused|makes)|when|prevents?|affect(?:s|ed)?|by [a-z]+ing)\b"
)


def make_explanation(chunks: list[Chunk], model, progress: Progress = _silent) -> dict:
    """Main idea (model), stated definitions and how/why sentences (both quoted from the source)."""
    require_material(chunks)
    prose = _condense(chunks, _EXPLAIN, model, progress, "Explaining")
    ranked = rank_sentences(chunks)
    parts = []
    for chunk, text in zip(chunks, prose):
        terms = find_definitions(chunk)[:6]
        shown = {t["quote"] for t in terms}
        mine = [s for _, c, s in ranked if c is chunk and s.text not in shown]
        reasons = [s for s in mine if _REASONS.search(s.text)][:3]
        if not (text or terms or reasons):
            reasons = mine[:1]
        reasons.sort(key=chunk.sentences.index)
        if text or terms or reasons:
            quotes = [{"text": s.text, "section": s.section} for s in reasons]
            parts.append({"title": chunk.label, "explanation": text, "terms": terms, "reasons": quotes})
    if not parts:
        raise StudyBuddyError("This material has no complete sentences to explain. Add some full sentences and try again.")
    return {"parts": parts}


def _cloze(term: Term) -> str | None:
    blanked, count = re.subn(rf"(?<!\w){re.escape(term.text)}(?!\w)", "_____", term.sentence.text, flags=re.IGNORECASE)
    return f"Fill in the blank: {blanked}" if count == 1 else None


def make_questions(
    chunks: list[Chunk], model, wanted: int, progress: Progress = _silent, usable: Callable[[Term], bool] = lambda t: True
) -> list[dict]:
    """Question/answer pairs whose answers appear word for word in the source."""
    require_material(chunks)
    pool = spread_over_chunks([t for t in find_terms(chunks) if usable(t)], wanted * 3)
    kept: list[tuple[Term, str, bool]] = []
    spare: list[Term] = []
    step = 8
    for start in range(0, len(pool), step):
        if len(kept) >= wanted:
            break
        progress(min(len(kept) / wanted, 0.95), f"Writing and checking questions ({len(kept)} of {wanted} ready)")
        batch = pool[start : start + step]
        raw = model.generate([_QUESTION.format(answer=t.text, text=t.sentence.text) for t in batch], 40, beams=2)
        drafts = []
        for term, text in zip(batch, raw):
            question = parse_question(text)
            leaked = question and set(content_stems(term.text)) & set(content_stems(question))
            if question and not leaked and support(question, chunks[term.chunk].text) >= 0.6:
                drafts.append((term, question))
            else:
                spare.append(term)
        checks = [_QA.format(passage=chunks[t.chunk].around(t.sentence), question=q) for t, q in drafts]
        for (term, question), text in zip(drafts, model.generate(checks, 40) if checks else []):
            answer = parse_answer(text)
            if answer and same_answer(answer, term.text):
                kept.append((term, question, True))
            else:
                spare.append(term)
    # A blanked-out source sentence is always answerable, so it fills any remaining places.
    for term in spare + pool:
        if len(kept) >= wanted:
            break
        blank = _cloze(term)
        if blank and all(term is not k[0] for k in kept):
            kept.append((term, blank, False))
    seen, items = set(), []
    for term, question, written in sorted(kept, key=lambda k: k[0].chunk):
        if normalise(question) in seen or len(items) >= wanted:
            continue
        seen.add(normalise(question))
        items.append(
            {
                "question": question, "answer": term.text, "kind": term.kind, "written_by_model": written,
                "quote": term.sentence.text, "section": term.sentence.section,
            }
        )
    if not items:
        raise StudyBuddyError("No clear facts or terms were found to ask about. Try material with more complete sentences.")
    return items


def make_flashcards(chunks: list[Chunk], model, wanted: int, progress: Progress = _silent) -> dict:
    return {"cards": make_questions(chunks, model, wanted, progress)}


def _number_options(answer: str, rng: random.Random) -> list[str]:
    match = re.match(r"([\d,]+)(\.\d+)?(.*)", answer, re.DOTALL)
    whole, decimals, unit = match.group(1), match.group(2) or "", match.group(3)
    value = int(whole.replace(",", ""))
    is_year = not unit and not decimals and 1000 <= value <= 2099 and "," not in whole
    shifts = [-25, -10, -4, 6, 12, 30] if is_year else [max(1, round(value * f)) * s for f in (0.2, 0.4, 0.75) for s in (-1, 1)]
    options = {max(0, value + s) for s in shifts} - {value}
    ceiling = 100 if "%" in unit or "percent" in unit else None
    options = [o for o in options if not (ceiling and value <= ceiling < o)]
    return [(f"{o:,}" if "," in whole else str(o)) + decimals + unit for o in rng.sample(sorted(options), min(3, len(options)))]


def make_distractors(term: Term, terms: list[Term], rng: random.Random) -> list[str]:
    """Wrong options of the same kind as the answer, avoiding any that share its sentence."""
    if term.kind in ("number", "year"):
        return _number_options(term.text, rng)
    answer = set(content_stems(term.text))
    sentence = normalise(term.sentence.text)
    options: list[str] = []
    same_kind = [t for t in terms if t.kind == term.kind]
    others = [t for t in terms if t.kind in ("term", "name") and t.kind != term.kind]
    for other in same_kind[:40] + others[:20]:
        stems = set(content_stems(other.text))
        if stems & answer or normalise(other.text) in sentence:
            continue
        if any(stems & set(content_stems(o)) for o in options):
            continue
        options.append(other.text)
        if len(options) == 8:
            break
    options.sort(key=lambda o: (o.isupper() != term.text.isupper(), abs(len(o.split()) - len(term.text.split()))))
    return options[:3]


def make_quiz(chunks: list[Chunk], model, wanted: int, seed: int = 0, progress: Progress = _silent) -> dict:
    require_material(chunks)
    terms = find_terms(chunks)
    by_key = {normalise(t.text): t for t in terms}

    def options_for(term: Term) -> list[str]:
        return make_distractors(term, terms, random.Random(f"{seed}{term.text}"))

    items = make_questions(chunks, model, wanted, progress, usable=lambda t: len(options_for(t)) >= 2)
    for item in items:
        options = [item["answer"], *options_for(by_key[normalise(item["answer"])])]
        random.Random(f"{seed}{item['question']}").shuffle(options)
        item["options"] = options
        item["correct"] = options.index(item["answer"])
    return {"questions": items}


def answer_question(chunks: list[Chunk], question: str, model) -> dict:
    """Answer from the source, or say that the source doesn't support an answer."""
    unsupported = {"answer": None, "sources": []}
    if not question.strip():
        raise StudyBuddyError("Type a question first.")
    if model.count_tokens(question) > 80:
        raise StudyBuddyError("That question is too long for the model. Ask it in one or two short sentences.")
    found = [(c, share) for c, share in search(chunks, question) if share >= 0.5]
    if not found:
        close = search(chunks, question, limit=1)
        if close:
            nearest = best_sentence(close[0][0], "", question)
            unsupported["sources"] = [{"text": nearest.text, "section": nearest.section}]
        return unsupported
    replies = model.generate([_QA.format(passage=c.text, question=question.strip()) for c, _ in found], max_new_tokens=80)
    for (chunk, _), raw in zip(found, replies):
        answer = parse_answer(raw)
        if answer and support(answer, chunk.text) >= 0.9 and not same_answer(answer, question):
            quote = best_sentence(chunk, answer, question)
            return {"answer": answer, "sources": [{"text": quote.text, "section": quote.section}]}
    nearest = best_sentence(found[0][0], "", question)
    unsupported["sources"] = [{"text": nearest.text, "section": nearest.section}]
    return unsupported
