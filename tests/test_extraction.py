import glob
import io
import os
import shutil
import subprocess
import tempfile
import wave

import pymupdf
import pytest

from studybuddy import config, extraction
from studybuddy.errors import StudyBuddyError


def make_pdf(pages, **save):
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text)
    return document.tobytes(**save)


def make_wav(seconds):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setparams((1, 2, 8000, 0, "NONE", ""))
        w.writeframes(b"\0\0" * int(8000 * seconds))
    return buffer.getvalue()


def leftovers():
    return set(glob.glob(os.path.join(tempfile.gettempdir(), "studybuddy-*")))


def test_pdf_pages_become_sections():
    result = extraction.extract_pdf(make_pdf(["Cells are alive and small.", "Atoms are smaller than cells."]))
    assert result.text == "# Page 1\n\nCells are alive and small.\n\n# Page 2\n\nAtoms are smaller than cells."
    assert result.notes == []


def test_pdf_reports_pages_without_text():
    result = extraction.extract_pdf(make_pdf(["Cells are alive and small.", None]))
    assert "1 of 2 pages (2)" in result.notes[0]


def test_pdf_removes_running_headers_and_says_so():
    pages = [f"Biology 101\nFact {w} is explained on this page.\nPage {i}" for i, w in enumerate("abcde")]
    result = extraction.extract_pdf(make_pdf(pages))
    assert "Biology 101" not in result.text and "Fact c is explained" in result.text
    assert "Biology 101" in result.notes[0]


def test_wrapped_lines_are_joined_but_structure_is_kept():
    wrapped = "Cell biology\nThe cell is the basic unit of life and every living\nthing is made of cells.\n- Nucleus\n- Membrane"
    assert extraction._unwrap(wrapped).split("\n\n") == [
        "Cell biology", "The cell is the basic unit of life and every living thing is made of cells.", "- Nucleus", "- Membrane"
    ]


def test_sentence_across_pages_is_rejoined():
    assert extraction._join_split_sentences(["The heart pumps", "blood to the lungs. It rests."]) == [
        "The heart pumps blood to the lungs.", "It rests."
    ]


@pytest.mark.parametrize(
    "data, message",
    [
        (b"", "empty"),
        (b"hello, not a pdf", "isn't a PDF"),
        (b"%PDF-1.7 broken", "damaged"),
        (make_pdf([None, None]), "scanned"),
        (make_pdf(["Secret text here."], encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y"), "password"),
    ],
)
def test_bad_pdfs_are_explained(data, message):
    with pytest.raises(StudyBuddyError, match=message):
        extraction.extract_pdf(data)


def test_pdf_limits(monkeypatch):
    data = make_pdf(["One page of text.", "Another page of text."])
    monkeypatch.setattr(config, "MAX_PDF_PAGES", 1)
    with pytest.raises(StudyBuddyError, match="2 pages"):
        extraction.extract_pdf(data)
    monkeypatch.setattr(config, "MAX_PDF_MB", 0)
    with pytest.raises(StudyBuddyError, match="limit is 0 MB"):
        extraction.extract_pdf(data)


def test_import_text_cleans_and_rejects_empty():
    assert extraction.import_text("a\x00b\r\n\r\n\r\n\r\nc ").text == "ab\n\nc"
    with pytest.raises(StudyBuddyError):
        extraction.import_text("  \n ")


needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


@needs_ffmpeg
def test_audio_decodes_and_removes_temporary_file():
    before = leftovers()
    assert len(extraction.decode_audio(make_wav(1), "wav")) == pytest.approx(16000, abs=50)
    assert leftovers() == before


@needs_ffmpeg
def test_damaged_audio_removes_temporary_file():
    before = leftovers()
    with pytest.raises(StudyBuddyError, match="damaged"):
        extraction.decode_audio(b"ID3" + b"\x01" * 500, "mp3")
    assert leftovers() == before


def test_temporary_file_removed_when_ffmpeg_crashes(monkeypatch):
    before = leftovers()
    monkeypatch.setattr(extraction.shutil, "which", lambda _: "ffmpeg")

    def stuck(*_, **__):
        raise subprocess.TimeoutExpired("ffmpeg", 1)

    monkeypatch.setattr(extraction.subprocess, "run", stuck)
    with pytest.raises(StudyBuddyError, match="too long"):
        extraction.decode_audio(make_wav(1), "wav")
    assert leftovers() == before


def test_audio_validation(monkeypatch):
    with pytest.raises(StudyBuddyError, match="aren't supported"):
        extraction.decode_audio(make_wav(1), "exe")
    with pytest.raises(StudyBuddyError, match="supported format"):
        extraction.decode_audio(b"plain text pretending", "mp3")
    monkeypatch.setattr(extraction.shutil, "which", lambda _: None)
    with pytest.raises(StudyBuddyError, match="ffmpeg"):
        extraction.decode_audio(make_wav(1), "wav")


@needs_ffmpeg
def test_long_audio_is_refused(monkeypatch):
    monkeypatch.setattr(config, "MAX_AUDIO_MINUTES", 0.02)
    with pytest.raises(StudyBuddyError, match="longer than"):
        extraction.decode_audio(make_wav(5), "wav")


def test_transcript_sections_and_silence():
    segments = [
        {"start": 0, "end": 70, "text": " First part."},
        {"start": 70, "end": 125, "text": " Second part"},
        {"start": 125, "end": 130, "text": " ends here."},
        {"start": 130, "end": 140, "text": " New block."},
    ]
    text = extraction.format_transcript(segments)
    assert text == "# 0:00–2:10\n\nFirst part. Second part ends here.\n\n# 2:10–2:20\n\nNew block."

    class Silent:
        def transcribe(self, _):
            return []

    with pytest.raises(StudyBuddyError, match="No speech"):
        extraction.transcribe(None, Silent())
