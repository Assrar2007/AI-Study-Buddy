"""Drives the real Streamlit app with a scripted model."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from studybuddy.errors import StudyBuddyError
from studybuddy.ui import runtime

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app(monkeypatch, fake):
    monkeypatch.setattr(runtime, "language_model", lambda: fake)
    return AppTest.from_file(APP, default_timeout=30).run()


def click(app, label):
    next(b for b in app.button if b.label == label).click()
    app.run()
    assert not app.exception
    return app


def go(app, view):
    app.segmented_control(key="view").set_value(view).run()
    assert not app.exception
    return app


def load(app, notes):
    app.text_area[0].set_value(notes)
    return click(app, "Use this text")


def html(app):
    return " ".join(h.proto.body for h in app.get("html") if "<style>" not in h.proto.body)


def test_empty_states(app):
    assert not app.exception
    for view in ("Summary", "Explain", "Flashcards", "Quiz", "Ask", "Export"):
        go(app, view)
        assert app.info, view


def test_import_names_session_and_shows_sections(app, notes):
    load(app, notes)
    assert app.header[0].value == "Photosynthesis"
    assert app.multiselect[0].value == ["Photosynthesis", "The French Revolution"]
    assert app.text_input[0].value == "Photosynthesis"
    app.text_input[0].set_value("Revision").run()
    assert go(app, "Quiz").header[0].value == "Revision"


def test_results_survive_navigation_without_more_model_work(app, notes, fake):
    load(app, notes)
    click(go(app, "Summary"), "Create summary")
    calls = fake.calls
    assert calls and "<mark>" in html(app)
    for view in ("Quiz", "Source", "Summary"):
        go(app, view)
    assert "<mark>" in html(app) and fake.calls == calls


def test_editing_marks_results_out_of_date(app, notes):
    load(app, notes)
    click(go(app, "Summary"), "Create summary")
    go(app, "Source")
    next(t for t in app.text_area if t.key and t.key.startswith("editor-")).set_value(notes + "\nThe Directory governed France from 1795.").run()
    go(app, "Summary")
    assert "out of date" in app.warning[0].value
    go(app, "Export")
    assert app.info
    click(go(app, "Summary"), "Update")
    assert not app.warning


def test_flashcards_reveal_and_progress(app, notes):
    load(app, notes)
    click(go(app, "Flashcards"), "Make flashcards")
    assert "sb-answer" not in html(app)
    click(app, "Show answer")
    assert 'class="sb-answer"' in html(app)
    click(app, "Got it")
    workspace = app.session_state["workspace"]
    assert len(workspace.current.known) == 1 and "Card 2 of" in " ".join(c.value for c in app.caption)


def test_quiz_scores_explains_and_retries(app, notes):
    load(app, notes)
    click(go(app, "Quiz"), "Make a quiz")
    questions = app.session_state["workspace"].current.results["quiz"].payload["questions"]
    radios = [r for r in app.radio if r.key.startswith("answer-")]
    assert len(radios) == len(questions) == 5
    for radio, item in zip(radios, questions):
        radio.set_value(item["correct"])
    app.run()
    go(go(app, "Source"), "Quiz")  # answers survive leaving the view
    click(app, "Check answers")
    assert "5 of 5 correct" in html(app) and len(app.success) == 5
    click(app, "Try again")
    assert all(r.value is None for r in app.radio if r.key.startswith("answer-"))


def test_ask_declines_unsupported_question(app, notes, fake):
    fake.answers["Who was executed by guillotine?"] = "Louis XVI"
    load(app, notes)
    go(app, "Ask")
    app.chat_input[0].set_value("Who was executed by guillotine?").run()
    app.chat_input[0].set_value("Who won the 1998 World Cup?").run()
    assert not app.exception
    answers = [c["answer"] for c in app.session_state["workspace"].current.chat]
    assert answers == ["Louis XVI", None]
    assert any("can't find support" in m.value for m in app.markdown)


def test_sessions_are_separate(app, notes):
    load(app, notes)
    first = app.session_state["workspace"].current_id
    click(app, "New session")
    assert app.session_state["workspace"].current.source == ""
    app.radio(key="session_picker").set_value(first).run()
    assert app.session_state["workspace"].current.source.startswith("# Photosynthesis")


def test_export_offers_download(app, notes):
    load(app, notes)
    click(go(app, "Summary"), "Create summary")
    click(go(app, "Export"), "Prepare PDF")
    assert app.session_state["pdf"].startswith(b"%PDF-")


@pytest.mark.parametrize("error, shown", [(StudyBuddyError("Model offline."), "Model offline."), (RuntimeError("secret path"), "Something went wrong")])
def test_failures_are_explained_and_keep_the_source(app, notes, monkeypatch, error, shown):
    def broken():
        raise error

    monkeypatch.setattr(runtime, "language_model", broken)
    load(app, notes)
    click(go(app, "Summary"), "Create summary")
    assert shown in app.error[0].value and "secret" not in app.error[0].value
    assert app.session_state["workspace"].current.source


def test_source_is_never_treated_as_markup(app):
    load(app, "# <script>alert(1)</script>\n" + "The <img src=x onerror=alert(1)> element is a kind of $x$ **bold** picture. " * 6)
    click(go(app, "Summary"), "Create summary")
    body = html(app)
    assert "<img" not in body and "&lt;img" in body and "<script" not in body
