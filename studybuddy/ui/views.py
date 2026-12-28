"""One function per view of the workspace."""

import os
import re

import streamlit as st

from .. import config, extraction
from ..export_pdf import TITLES, available_parts, build_pdf, missing_characters
from ..generation import MIN_WORDS, answer_question
from ..session import StudySession, Workspace, from_json, suggest_name
from ..text import looks_non_english, words
from . import runtime, theme


def _key(session: StudySession, name: str) -> str:
    return f"{name}-{session.id}"


# Sidebar ------------------------------------------------------------------------------------
def sidebar(workspace: Workspace) -> None:
    def new_session() -> None:
        workspace.add()
        st.session_state.view = "Source"

    def restore() -> None:
        upload = st.session_state.get("restore")
        if upload:
            try:
                workspace.add(from_json(upload.getvalue()))
                st.session_state.restore_message = None
            except Exception as error:
                st.session_state.restore_message = runtime.explain_failure(error)

    def pick() -> None:
        workspace.current_id = st.session_state.session_picker

    with st.sidebar:
        st.title("AI Study Buddy")
        ids = list(workspace.sessions)
        st.session_state.session_picker = workspace.current_id
        st.radio("Study sessions", ids, format_func=lambda i: theme.plain(workspace.sessions[i].name), key="session_picker", on_change=pick)
        st.button("New session", icon=":material/add:", on_click=new_session, disabled=workspace.is_full, width="stretch")
        if workspace.is_full:
            st.caption(f"{config.MAX_SESSIONS} sessions is the limit. Delete one to add another.")

        session = workspace.current
        with st.expander("Manage this session"):

            def rename() -> None:
                session.name = st.session_state[_key(session, "name")].strip()[:80] or session.name

            st.session_state[_key(session, "name")] = session.name
            st.text_input("Name", max_chars=80, key=_key(session, "name"), on_change=rename)
            st.download_button(
                "Save a backup", session.to_json, file_name=f"{_file_name(session)}.json", mime="application/json",
                on_click="ignore", width="stretch", help="Saves the source, results and progress to your computer.",
            )
            sure = st.checkbox("I want to delete this session", key=_key(session, "sure"))
            st.button("Delete session", disabled=not sure, on_click=workspace.delete_current, width="stretch")
        with st.expander("Open a backup"):
            st.file_uploader("Backup file", type=["json"], key="restore", max_upload_size=config.MAX_BACKUP_MB)
            st.button("Open backup", on_click=restore, disabled=not st.session_state.get("restore"), width="stretch")
            if st.session_state.get("restore_message"):
                st.error(st.session_state.restore_message)
        st.caption(
            "Sessions live in this browser tab. Refreshing or closing it, or a server restart, clears them, so save a backup to keep your work."
        )


def _file_name(session: StudySession) -> str:
    return re.sub(r"[^\w\-]+", "-", session.name).strip("-")[:60] or "study-session"


# Source -------------------------------------------------------------------------------------
def source(session: StudySession) -> None:
    has_text = bool(session.source.strip())
    if not has_text:
        st.subheader("Add something to study")
        st.write("Bring in notes, a PDF or a recording. You can check and correct the text before anything is generated from it.")
        _import(session, has_text)
        return
    with st.expander("Add more material"):
        _import(session, has_text)
    for note in session.notes:
        st.info(theme.plain(note))
    if looks_non_english(session.source):
        st.warning("This text doesn't look like English. The model and the question finder are built for English, so expect poor results.")

    def save() -> None:
        session.source = extraction.clean_text(st.session_state[_key(session, "editor")])[: config.MAX_SOURCE_CHARS]

    st.session_state[_key(session, "editor")] = session.source
    st.text_area(
        "Source text", key=_key(session, "editor"), height=420, max_chars=config.MAX_SOURCE_CHARS, on_change=save,
        help="Changes are kept when you click outside the box.",
    )
    st.caption(
        f"{len(words(session.source)):,} words. Start a line with # to begin a new section. Editing marks existing results as out of date."
    )
    sections = session.sections
    if len(sections) > 1:

        def choose() -> None:
            chosen = st.session_state[_key(session, "included")]
            session.excluded = [s.id for s in session.sections if s.id not in chosen]

        st.session_state[_key(session, "included")] = [s.id for s in session.included]
        st.multiselect(
            "Sections to study", [s.id for s in sections], key=_key(session, "included"), on_change=choose,
            help="Summaries, cards, quizzes and answers use only these sections.",
        )
        if session.excluded:
            st.caption(f"Using {len(session.included)} of {len(sections)} sections.")


def _import(session: StudySession, has_text: bool) -> None:
    method = st.segmented_control(
        "Import from", ["Text", "PDF", "Audio"], default="Text", required=True, key=_key(session, "method"), label_visibility="collapsed"
    )
    replace = False
    if has_text:
        choice = st.radio("What should happen to the current text?", ["Keep it and add this after", "Replace it"], key=_key(session, "mode"))
        replace = choice == "Replace it"

    if method == "Text":
        with st.form(_key(session, "paste"), border=False):
            pasted = st.text_area("Paste your notes", height=220, placeholder="Paste lecture notes, an article or a chapter…")
            submitted = st.form_submit_button("Use this text", type="primary")
        if submitted:
            _bring_in(session, lambda: extraction.import_text(pasted), "Pasted text", replace, suggest_name(pasted))
    elif method == "PDF":
        upload = st.file_uploader(
            f"PDF with selectable text, up to {config.MAX_PDF_MB} MB and {config.MAX_PDF_PAGES} pages", type=["pdf"], key=_key(session, "pdf"),
            max_upload_size=config.MAX_PDF_MB,
        )
        if st.button("Extract text", type="primary", disabled=upload is None):
            with st.spinner("Extracting text from the PDF…"):
                _bring_in(session, lambda: extraction.extract_pdf(upload.getvalue()), upload.name, replace)
    else:
        upload = st.file_uploader(
            f"Recording, up to {config.MAX_AUDIO_MB} MB and {config.MAX_AUDIO_MINUTES} minutes", type=config.AUDIO_TYPES, key=_key(session, "audio"),
            max_upload_size=config.MAX_AUDIO_MB,
        )
        st.caption("Transcribing can take several minutes for a long recording. Stay on this view until it finishes.")
        if st.button("Transcribe", type="primary", disabled=upload is None):

            def transcribe():
                with st.spinner("Checking the recording…"):
                    samples = extraction.decode_audio(upload.getvalue(), upload.name.rsplit(".", 1)[-1])
                model = runtime.speech_model()
                minutes = len(samples) / 16000 / 60
                with st.spinner(f"Transcribing {minutes:.1f} minutes of audio…"):
                    return extraction.transcribe(samples, model)

            _bring_in(session, transcribe, upload.name, replace)


def _bring_in(session: StudySession, read, origin: str, replace: bool, name: str | None = None) -> None:
    try:
        result = read()
        session.add_source(result.text, origin, result.notes, replace)
    except Exception as error:
        st.error(runtime.explain_failure(error))
        return
    if session.name == "Untitled session":
        session.name = (name or os.path.splitext(origin)[0])[:80]
    st.rerun()


# Shared result handling ---------------------------------------------------------------------
def _ready(session: StudySession, kind: str, action: str, pitch: str, options: tuple[int, int] | None = None) -> bool:
    """Show the right empty, out-of-date or generate state. Returns True if there is a result."""
    if not session.included:
        if session.source.strip():
            st.info("No sections are selected. Choose at least one in the Source view.")
        else:
            st.info("There is no source material yet. Add some in the Source view first.")
        return kind in session.results
    exists, current = kind in session.results, session.is_current(kind)
    if not exists:
        st.write(pitch)
    elif not current:
        st.warning("The source or settings changed after this was made. It is out of date and won't be exported until you update it.")

    def size_slider() -> None:
        def resize() -> None:
            session.settings[kind] = st.session_state[_key(session, f"size-{kind}")]

        if options:
            st.session_state[_key(session, f"size-{kind}")] = session.settings[kind]
            st.slider("How many", *options, key=_key(session, f"size-{kind}"), on_change=resize)

    if not exists:
        size_slider()
    if not current:
        if st.button("Update" if exists else action, type="primary", key=_key(session, f"make-{kind}")):
            st.caption("Stay on this view until it finishes. Switching views stops it.")
            try:
                runtime.generate(session, kind)
            except Exception as error:
                st.error(runtime.explain_failure(error))
                return exists
            st.rerun()
    if exists:
        used = session.results[kind].sections
        made_from = f"ade from {len(used)} section{'s' if len(used) != 1 else ''}"
        with st.expander(f"Settings, m{made_from}" if options else f"M{made_from}"):
            size_slider()
            st.text("\n".join(used))
    return exists


# Study views --------------------------------------------------------------------------------
def summary(session: StudySession) -> None:
    if not _ready(session, "summary", "Create summary", "Get the main points of every section, with key sentences quoted from your source."):
        return
    payload = session.results["summary"].payload
    if payload["overview"]:
        st.subheader("Key sentences")
        for point in payload["overview"]:
            theme.quote(point["text"], point["section"])
    for part in payload["parts"]:
        st.subheader(theme.plain(part["title"]))
        if part["summary"]:
            theme.prose(part["summary"])
        else:
            st.caption("The model's summary of this part didn't match the source closely enough, so only quotes are shown.")
        for point in part["points"]:
            theme.quote(point["text"], point["section"])


def explanation(session: StudySession) -> None:
    pitch = "Get the main idea of each part, the terms your source defines, and the sentences that say how and why. The wording stays close to your source."
    if not _ready(session, "explanation", "Explain it", pitch):
        return
    for part in session.results["explanation"].payload["parts"]:
        st.subheader(theme.plain(part["title"]))
        if part["explanation"]:
            theme.prose(part["explanation"])
        for term in part["terms"]:
            st.markdown(f"**{theme.plain(term['term'])}**: {theme.plain(term['meaning'])}")
            theme.quote(term["quote"], term["section"])
        if part["reasons"]:
            st.markdown("**How and why**")
            for item in part["reasons"]:
                theme.quote(item["text"], item["section"])


def flashcards(session: StudySession) -> None:
    pitch = "Make cards whose answers come straight from your source."
    if not _ready(session, "flashcards", "Make flashcards", pitch, (5, 30)):
        return
    cards = session.results["flashcards"].payload["cards"]
    known = sum(c["question"] in session.known for c in cards)
    if session.is_current("flashcards") and len(cards) < session.settings["flashcards"]:
        st.caption(f"This material had enough distinct facts for {len(cards)} cards.")
    st.progress(known / len(cards), f"{known} of {len(cards)} known")

    only_unknown = st.toggle("Only show cards I don't know yet", key=_key(session, "unknown"))
    deck = [c for c in cards if not (only_unknown and c["question"] in session.known)]
    if not deck:
        st.success("You know every card in this set.")
        return
    index_key, reveal_key = _key(session, "card"), _key(session, "revealed")
    index = st.session_state.get(index_key, 0) % len(deck)
    card = deck[index]
    revealed = st.session_state.get(reveal_key) == card["question"]

    def go(step: int) -> None:
        st.session_state[index_key] = (index + step) % len(deck)
        st.session_state[reveal_key] = None

    def reveal() -> None:
        st.session_state[reveal_key] = card["question"]

    def mark(is_known: bool) -> None:
        session.mark_card(card["question"], is_known)
        # A card that leaves the deck pulls the next one into its place.
        go(0 if is_known and only_unknown else 1)

    with st.container(border=True):
        state = "known" if card["question"] in session.known else "still learning" if card["question"] in session.learning else "new"
        st.caption(f"Card {index + 1} of {len(deck)}, {state}")
        theme.block(card["question"], "sb-card")
        if revealed:
            theme.block(card["answer"], "sb-answer")
            theme.quote(card["quote"], card["section"])
            left, right = st.columns(2)
            left.button("Still learning", on_click=mark, args=(False,), width="stretch")
            right.button("Got it", type="primary", on_click=mark, args=(True,), width="stretch")
        else:
            st.button("Show answer", type="primary", on_click=reveal, width="stretch")
    left, right = st.columns(2)
    left.button("Previous", icon=":material/arrow_back:", on_click=go, args=(-1,), width="stretch", disabled=len(deck) < 2)
    right.button("Next", icon=":material/arrow_forward:", on_click=go, args=(1,), width="stretch", disabled=len(deck) < 2)


def quiz(session: StudySession) -> None:
    pitch = "Test yourself with multiple-choice questions. Every answer is explained with a quote from your source."
    if not _ready(session, "quiz", "Make a quiz", pitch, (3, 20)):
        return
    result = session.results["quiz"]
    questions = result.payload["questions"]
    if session.is_current("quiz") and len(questions) < session.settings["quiz"]:
        st.caption(f"This material had enough distinct facts for {len(questions)} questions.")
    if session.submitted:
        right, total = session.score()
        theme.block(f"{right} of {total} correct", "sb-score")
        st.button("Try again", type="primary", on_click=session.retry_quiz)

    def choose(number: str, widget: str) -> None:
        if st.session_state[widget] is not None:
            session.answers[number] = st.session_state[widget]

    for i, item in enumerate(questions):
        widget = _key(session, f"answer-{result.fingerprint[:8]}-{i}")
        with st.container(border=True):
            chosen = session.answers.get(str(i))
            st.session_state[widget] = chosen
            st.radio(
                f"**{i + 1}. {theme.plain(item['question'])}**", range(len(item["options"])), key=widget, on_change=choose,
                args=(str(i), widget), format_func=lambda j, item=item: theme.plain(item["options"][j]), disabled=session.submitted,
            )
            if session.submitted:
                if chosen == item["correct"]:
                    st.success(f"Correct: {theme.plain(item['answer'])}")
                else:
                    st.error(f"{'Not answered' if chosen is None else 'Incorrect'}. The answer is {theme.plain(item['answer'])}")
                theme.quote(item["quote"], item["section"])
    if not session.submitted:
        left = len(questions) - len(session.answers)

        def submit() -> None:
            session.submitted = True

        st.button("Check answers", type="primary", on_click=submit, disabled=not session.answers)
        if left:
            st.caption(f"{left} not answered yet.")


def ask(session: StudySession) -> None:
    if not session.included:
        st.info("Add source material, or select at least one section, before asking questions.")
        return
    st.write("Ask about your source. Short factual questions work best, and each one is answered on its own, without memory of earlier ones.")

    def show(entry: dict) -> None:
        with st.chat_message("user"):
            theme.prose(entry["question"])
        with st.chat_message("assistant"):
            if entry["answer"]:
                theme.prose(entry["answer"])
            else:
                st.write("I can't find support for an answer in your selected material." + (" The closest passage is:" if entry["sources"] else ""))
            for item in entry["sources"]:
                theme.quote(item["text"], item["section"])

    for entry in session.chat:
        show(entry)
    question = st.chat_input("Ask a question about your source", max_chars=400)
    if question:
        try:
            if sum(len(words(s.text)) for s in session.included) < MIN_WORDS:
                st.warning("There is very little source text, so most questions can't be answered.")
            model = runtime.language_model()
            with st.spinner("Searching your source…"):
                reply = answer_question(runtime.chunks_for(session, model), question, model)
        except Exception as error:
            st.error(runtime.explain_failure(error))
            return
        session.chat.append({"question": question, **reply})
        st.rerun()
    if session.chat:
        st.button("Clear conversation", on_click=session.chat.clear)


def export(session: StudySession) -> None:
    ready = available_parts(session)
    stale = [k for k in session.results if k not in ready]
    if stale:
        st.warning("Out of date, so left out: " + ", ".join(TITLES[k].lower() for k in stale) + ". Update them in their own views to include them.")
    if not ready:
        st.info("Nothing to export yet. Create a summary, explanation, flashcards or a quiz first.")
        return
    st.write("Download a study pack as a PDF. Quiz answers go on a separate page at the end of the quiz.")
    choices = [*ready, "source"]
    parts = st.multiselect("Include", choices, default=ready, format_func=TITLES.get, key=_key(session, "parts-" + "-".join(ready)))
    if not parts:
        st.caption("Choose at least one part.")
        return
    missing = missing_characters(session.source)
    if missing:
        st.warning("The PDF font can't show some characters in your source: " + " ".join(sorted(missing)[:12]) + ". They will appear as boxes.")
    prepared_for = (session.id, tuple(parts), session.to_json())
    if st.session_state.get("pdf_for") != prepared_for:
        st.session_state.pop("pdf", None)
        if st.button("Prepare PDF", type="primary"):
            try:
                with st.spinner("Laying out the PDF…"):
                    st.session_state.pdf = build_pdf(session, parts)
                st.session_state.pdf_for = prepared_for
            except Exception as error:
                st.error(runtime.explain_failure(error))
                return
            st.rerun()
        return
    st.download_button(
        "Download PDF", st.session_state.pdf, file_name=f"{_file_name(session)}.pdf", mime="application/pdf", type="primary", on_click="ignore"
    )
