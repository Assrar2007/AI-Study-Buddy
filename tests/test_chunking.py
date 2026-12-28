from studybuddy.chunking import build_chunks, split_sections
from studybuddy.text import split_sentences


def count(text):
    return len(text.split())


def test_sentences_respect_abbreviations_decimals_and_lists():
    text = "Dr. Smith measured 3.14 units, e.g. In vitro. It worked!\n- First item\n- Second item"
    assert split_sentences(text) == ["Dr. Smith measured 3.14 units, e.g. In vitro.", "It worked!", "First item", "Second item"]


def test_sections_from_headings():
    sections = split_sections("Lead text.\n# A\nOne.\n# A\nTwo.\n# Empty\n")
    assert [(s.title, s.text) for s in sections] == [("Introduction", "Lead text."), ("A", "One."), ("A (2)", "Two.")]
    assert split_sections("  \n") == []


def test_no_text_is_lost_and_limits_hold():
    source = "\n".join(f"# S{i}\n" + " ".join(f"Word{i}x{j} is here." for j in range(i * 7 + 1)) for i in range(9))
    sections = split_sections(source)
    chunks = build_chunks(sections, 50, count)
    assert all(count(c.text) <= 50 for c in chunks)
    assert " ".join(c.text for c in chunks).split() == " ".join(s.text for s in sections).split()


def test_overlong_sentence_is_split_not_truncated():
    text = " ".join(f"w{i}" for i in range(230))
    chunks = build_chunks(split_sections(text), 50, count)
    assert " ".join(c.text for c in chunks) == text and len(chunks) >= 5


def test_unspaced_text_is_split_not_truncated():
    chunks = build_chunks(split_sections("x" * 1000), 100, len)
    assert "".join(s.text for c in chunks for s in c.sentences) == "x" * 1000


def test_substantial_sections_stay_apart_and_tiny_ones_share():
    chunks = build_chunks(split_sections("# A\nTiny one.\n# B\n" + "Word here now. " * 30 + "\n# C\nLast bit."), 200, count)
    assert [c.label for c in chunks] == ["A to B", "C"]
    assert chunks[0].sentences[0].section == "A"
