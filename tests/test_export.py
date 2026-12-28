import pymupdf
import pytest

from studybuddy import generation
from studybuddy.export_pdf import available_parts, build_pdf, missing_characters
from studybuddy.session import StudySession


def read(data):
    with pymupdf.open(stream=data, filetype="pdf") as document:
        return [page.get_text() for page in document], [
            (page.rect, [b[:4] for b in page.get_text("blocks")]) for page in document
        ]


@pytest.fixture
def session(notes, chunks, fake):
    s = StudySession(name="Ünï <b>notes</b> & more")
    s.add_source(notes, "notes.pdf", [])
    s.store("summary", generation.make_summary(chunks, fake), s.fingerprint("summary"), ["Photosynthesis"])
    s.store("quiz", generation.make_quiz(chunks, fake, 4), s.fingerprint("quiz"), ["Photosynthesis"])
    return s


def test_long_source_paginates_without_losing_text(session):
    session.source = "\n\n".join(f"Paragraph {i} " + "study words " * 60 + f"end{i}." for i in range(80))
    pages, layout = read(build_pdf(session, ["source"]))
    text = " ".join(" ".join(pages).split())
    assert len(pages) > 10
    assert all(f"Paragraph {i} " in text and f"end{i}." in text for i in range(80))
    for rect, blocks in layout:
        assert all(rect.x0 <= b[0] and b[2] <= rect.x1 and rect.y0 <= b[1] and b[3] <= rect.y1 for b in blocks)
    assert f"Page {len(pages)}" in pages[-1]


def test_single_giant_paragraph_and_word(session):
    session.source = "word " * 6000 + "x" * 3000 + " finish."
    pages, _ = read(build_pdf(session, ["source"]))
    assert len(pages) > 3 and "finish." in pages[-1]


def test_unicode_markup_and_context(session):
    session.source = "Ελληνικά, Русский, naïve café, ∑ ≤ π → ∞ and <i>x < y & z</i>."
    pages, _ = read(build_pdf(session, ["source"]))
    text = " ".join(" ".join(pages).split())
    assert "Ελληνικά, Русский, naïve café, ∑ ≤ π → ∞ and <i>x < y & z</i>." in text
    assert "Ünï <b>notes</b> & more" in text and "Source: notes.pdf" in text and "may contain mistakes" in text


def test_quiz_answers_are_on_a_later_page(session):
    pages, _ = read(build_pdf(session, ["quiz"]))
    first_question = next(i for i, p in enumerate(pages) if "1. " in p)
    assert next(i for i, p in enumerate(pages) if "Quiz answers" in p) > first_question


def test_stale_results_are_left_out(session):
    assert available_parts(session) == ["summary", "quiz"]
    session.source += " Changed."
    assert available_parts(session) == []
    pages, _ = read(build_pdf(session, ["summary", "source"]))
    assert "Contents: Source text" in pages[0]


def test_missing_characters():
    assert missing_characters("café Ω 漢字") == {"漢", "字"}
