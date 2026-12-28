"""Read PDFs and audio into editable source text. Everything runs on this machine."""

import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass, field

from . import config
from .errors import StudyBuddyError


@dataclass
class Extracted:
    text: str
    notes: list[str] = field(default_factory=list)


def _check_size(data: bytes, limit_mb: int, what: str) -> None:
    if not data:
        raise StudyBuddyError(f"This {what} is empty (0 bytes). Choose another file.")
    if len(data) > limit_mb * 1024 * 1024:
        raise StudyBuddyError(
            f"This {what} is {len(data) / 1024 / 1024:.0f} MB. The limit is {limit_mb} MB, so split it into smaller files."
        )


def clean_text(text: str) -> str:
    """Normalise line endings and remove control characters, keeping paragraphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ").replace("\u00ad", "")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f\ud800-\udfff]", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _tidy_page(text: str) -> str:
    text = clean_text(text)
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)  # words hyphenated across lines
    return re.sub(r"^#+(?=\s)", "", text, flags=re.MULTILINE)  # literal '#' is not a section


def _unwrap(text: str) -> str:
    """Undo a PDF's fixed line breaks, keeping paragraphs, headings and list items apart."""
    lines = [line.strip() for line in text.split("\n")]
    full = 0.7 * max(map(len, lines), default=0)
    joined = ""
    for line, following in zip(lines, [*lines[1:], ""]):
        list_item = re.match(r"(?:[-*•‣▪]|\d{1,2}[.)])\s", following)
        runs_on = len(line) >= max(full, 40) and following and not list_item
        joined += line + (" " if runs_on or (following[:1].islower() and line[-1:] not in ".!?:") else "\n\n" if line else "")
    return joined.strip()


def _remove_running_lines(pages: list[str]) -> tuple[list[str], list[str]]:
    """Drop headers, footers and page numbers that repeat at the edge of most pages."""

    def key(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip())

    split = [p.split("\n") for p in pages]
    if len(pages) < 4:
        return pages, []
    counts = Counter(k for lines in split for k in {key(l) for l in (lines[0], lines[-1])} if k)
    repeated = {k for k, n in counts.items() if n >= 0.6 * len(pages) and len(k) < 100}
    removed: dict[str, str] = {}
    for lines in split:
        for edge in (0, -1):
            if lines and key(lines[edge]) in repeated:
                removed.setdefault(key(lines[edge]), lines[edge].strip())
                lines.pop(edge)
    return ["\n".join(lines).strip() for lines in split], list(removed.values())


def _join_split_sentences(pages: list[str]) -> list[str]:
    """Move the tail of a sentence that runs over a page break back to where it began."""
    pages = list(pages)
    for i in range(len(pages) - 1):
        here, following = pages[i], pages[i + 1]
        if here and following and here[-1] not in ".!?:;\"”)" and following[0].islower():
            end = re.search(r"[.!?](?=\s|$)", following)
            if end and end.end() <= 600:
                pages[i] = f"{here} {following[: end.end()]}"
                pages[i + 1] = following[end.end() :].strip()
    return pages


def extract_pdf(data: bytes) -> Extracted:
    _check_size(data, config.MAX_PDF_MB, "PDF")
    if b"%PDF-" not in data[:1024]:
        raise StudyBuddyError("This file isn't a PDF, even though its name says so. Export it as a PDF and try again.")
    import pymupdf

    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as error:
        raise StudyBuddyError("This PDF is damaged and can't be opened. Try saving or exporting it again.") from error
    with document:
        if document.needs_pass:
            raise StudyBuddyError("This PDF is password-protected. Save an unlocked copy and upload that.")
        if document.page_count > config.MAX_PDF_PAGES:
            raise StudyBuddyError(
                f"This PDF has {document.page_count} pages. The limit is {config.MAX_PDF_PAGES}, so upload the chapters you need."
            )
        try:
            pages = [_tidy_page(page.get_text(sort=True)) for page in document]
        except Exception as error:
            raise StudyBuddyError("Some pages of this PDF are damaged and can't be read. Try exporting it again.") from error

    unreadable = [i + 1 for i, text in enumerate(pages) if sum(c.isalnum() for c in text) < 10]
    if len(unreadable) == len(pages):
        raise StudyBuddyError(
            "No text found. This looks like a scanned or image-only PDF, and this app doesn't read text from images. "
            "Run it through an OCR tool first, or paste the text instead."
        )
    notes = []
    if unreadable:
        listed = ", ".join(map(str, unreadable[:12])) + (" and more" if len(unreadable) > 12 else "")
        notes.append(f"No readable text on {len(unreadable)} of {len(pages)} pages ({listed}). They may be scans or images.")
    pages, removed = _remove_running_lines(pages)
    if removed:
        notes.append("Removed repeated headers or footers: " + "; ".join(f"“{r}”" for r in removed[:4]) + ".")
    pages = _join_split_sentences([_unwrap(p) for p in pages])
    text = "\n\n".join(f"# Page {i + 1}\n\n{p}" for i, p in enumerate(pages) if p and i + 1 not in unreadable)
    return Extracted(_check_length(text), notes)


def _check_length(text: str) -> str:
    if len(text) > config.MAX_SOURCE_CHARS:
        raise StudyBuddyError(
            f"That is {len(text):,} characters. A study session holds up to {config.MAX_SOURCE_CHARS:,}, so import it in parts."
        )
    return text


def import_text(text: str) -> Extracted:
    text = clean_text(text)
    if not text:
        raise StudyBuddyError("There is no text to import yet. Paste some notes first.")
    return Extracted(_check_length(text))


def _is_audio(data: bytes) -> bool:
    return (
        (data[:4] in (b"RIFF", b"RF64") and data[8:12] == b"WAVE")
        or data[:3] == b"ID3"
        or (data[0] == 0xFF and data[1:2] and data[1] & 0xE0 == 0xE0)
        or data[4:8] == b"ftyp"
        or data[:4] in (b"OggS", b"fLaC")
    )


def decode_audio(data: bytes, extension: str):
    """Decode to 16 kHz mono samples with ffmpeg. The temporary file is always removed."""
    import numpy as np

    _check_size(data, config.MAX_AUDIO_MB, "audio file")
    if extension.lower() not in config.AUDIO_TYPES:
        raise StudyBuddyError(f"“.{extension}” files aren't supported. Use {', '.join(config.AUDIO_TYPES)}.")
    if not _is_audio(data):
        raise StudyBuddyError("This file doesn't contain audio in a supported format. Convert it to MP3 or WAV and try again.")
    if not shutil.which("ffmpeg"):
        raise StudyBuddyError("Audio needs ffmpeg, which isn't installed on this server. The README explains how to add it.")

    handle, path = tempfile.mkstemp(suffix=f".{extension.lower()}", prefix="studybuddy-")
    try:
        with os.fdopen(handle, "wb") as temporary:
            temporary.write(data)
        seconds = config.MAX_AUDIO_MINUTES * 60
        command = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-t", str(seconds + 1), "-vn"]
        command += ["-f", "s16le", "-ac", "1", "-ar", "16000", "-"]
        result = subprocess.run(command, capture_output=True, timeout=300)
    except subprocess.TimeoutExpired as error:
        raise StudyBuddyError("Reading this audio took too long. Try a shorter recording.") from error
    finally:
        os.unlink(path)
    if result.returncode != 0 or len(result.stdout) < 2:
        raise StudyBuddyError("This audio file is damaged or has no sound track. Try converting it to MP3 or WAV.")
    samples = np.frombuffer(result.stdout, np.int16).astype(np.float32) / 32768.0
    if len(samples) > seconds * 16000:
        raise StudyBuddyError(f"This recording is longer than {config.MAX_AUDIO_MINUTES} minutes. Split it and import each part.")
    return samples


def _clock(seconds: float) -> str:
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes}:{rest:02d}"


def format_transcript(segments: list[dict], block_seconds: int = 120) -> str:
    """Group Whisper segments into sections named by time, closing each at a sentence end."""
    blocks: list[list[dict]] = []
    for segment in segments:
        text = segment["text"].strip()
        if not text:
            continue
        previous = blocks[-1] if blocks else None
        full = previous and previous[-1]["end"] - previous[0]["start"] >= block_seconds
        if not previous or (full and previous[-1]["text"].strip()[-1:] in ".!?"):
            blocks.append([segment])
        else:
            previous.append(segment)
    return "\n\n".join(
        f"# {_clock(b[0]['start'])}–{_clock(b[-1]['end'])}\n\n" + " ".join(s["text"].strip() for s in b) for b in blocks
    )


def transcribe(samples, speech_model) -> Extracted:
    text = format_transcript(speech_model.transcribe(samples))
    if not text:
        raise StudyBuddyError("No speech was found in this recording.")
    return Extracted(
        _check_length(clean_text(text)),
        ["This is an automatic transcript. Names, numbers and technical terms are often misheard, so check them first."],
    )
