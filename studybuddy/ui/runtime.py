"""Shared models and the generate step."""

import logging

import streamlit as st

from .. import config, generation
from ..chunking import Chunk, build_chunks
from ..errors import StudyBuddyError
from ..models import LanguageModel, SpeechModel, language_model_is_downloaded
from ..session import StudySession

log = logging.getLogger("studybuddy")


@st.cache_resource(show_spinner=False, max_entries=1)
def _language_model() -> LanguageModel:
    return LanguageModel()


@st.cache_resource(show_spinner=False, max_entries=1)
def _speech_model() -> SpeechModel:
    return SpeechModel()


def language_model() -> LanguageModel:
    if language_model_is_downloaded():
        message = "Getting the language model ready…"
    else:
        message = "Downloading the language model (about 1 GB). This happens once and can take several minutes…"
    with st.spinner(message):
        return _language_model()


def speech_model() -> SpeechModel:
    with st.spinner(f"Getting the speech model (Whisper {config.WHISPER_MODEL}) ready. The first use downloads it…"):
        return _speech_model()


def explain_failure(error: Exception) -> str:
    """A message for the student. Unexpected errors are logged without any source text."""
    if isinstance(error, StudyBuddyError):
        return str(error)
    log.error("Unexpected %s", type(error).__name__, exc_info=error)
    return "Something went wrong while working on this. Your source and earlier results are safe. Try again, or try fewer sections."


def chunks_for(session: StudySession, model: LanguageModel) -> list[Chunk]:
    key = (session.id, session.fingerprint("chunks"))
    if st.session_state.get("chunk_key") != key:
        st.session_state.chunks = build_chunks(session.included, config.CHUNK_TOKENS, model.count_tokens)
        st.session_state.chunk_key = key
    return st.session_state.chunks


def generate(session: StudySession, kind: str) -> None:
    """Create one kind of study material and store it only when it is complete."""
    fingerprint = session.fingerprint(kind)
    sections = [s.title for s in session.included]
    model = language_model()
    chunks = chunks_for(session, model)
    bar = st.progress(0.0, "Reading your source…")

    def progress(fraction: float, message: str) -> None:
        bar.progress(fraction, message)

    if kind == "summary":
        payload = generation.make_summary(chunks, model, progress)
    elif kind == "explanation":
        payload = generation.make_explanation(chunks, model, progress)
    elif kind == "flashcards":
        payload = generation.make_flashcards(chunks, model, session.settings["flashcards"], progress)
    else:
        payload = generation.make_quiz(chunks, model, session.settings["quiz"], progress=progress)
    session.store(kind, payload, fingerprint, sections)
    bar.empty()
