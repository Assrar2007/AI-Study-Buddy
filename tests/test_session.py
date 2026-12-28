import json

import pytest

from studybuddy import config, generation
from studybuddy.errors import StudyBuddyError
from studybuddy.session import StudySession, Workspace, from_json, suggest_name


@pytest.fixture
def session(notes, chunks, fake):
    s = StudySession(name="Notes")
    s.add_source(notes, "notes.pdf", ["A note"])
    s.settings["quiz"] = 4
    for kind, make in (("summary", generation.make_summary), ("explanation", generation.make_explanation)):
        s.store(kind, make(chunks, fake), s.fingerprint(kind), ["Photosynthesis"])
    s.store("flashcards", generation.make_flashcards(chunks, fake, 5), s.fingerprint("flashcards"), [])
    s.store("quiz", generation.make_quiz(chunks, fake, 4), s.fingerprint("quiz"), [])
    return s


def test_results_go_stale_on_change_and_recover_on_undo(session, notes):
    assert session.is_current("summary")
    session.source += "\nMore."
    assert not session.is_current("summary")
    session.source = notes
    assert session.is_current("summary")
    session.excluded = ["Photosynthesis"]
    assert not session.is_current("quiz")
    session.excluded = []
    session.settings["quiz"] = 9
    assert not session.is_current("quiz") and session.is_current("summary")


def test_scoring_and_retry(session):
    questions = session.results["quiz"].payload["questions"]
    session.answers = {"0": questions[0]["correct"], "1": (questions[1]["correct"] + 1) % len(questions[1]["options"])}
    session.submitted = True
    assert session.score() == (1, 4)
    session.retry_quiz()
    assert session.score() == (0, 4) and not session.submitted


def test_card_progress(session):
    question = session.results["flashcards"].payload["cards"][0]["question"]
    session.mark_card(question, True)
    session.mark_card(question, False)
    assert session.known == [] and session.learning == [question]


def test_adding_and_replacing_source():
    s = StudySession()
    s.add_source("First.", "a", ["n"])
    s.add_source("Second.", "b", [])
    assert [x.title for x in s.sections] == ["Introduction", "b"] and s.origins == ["a", "b"]
    s.add_source("Third.", "c", [], replace=True)
    assert s.source == "Third." and s.origins == ["c"] and s.notes == []
    with pytest.raises(StudyBuddyError, match="limit"):
        s.add_source("x" * config.MAX_SOURCE_CHARS, "d", [])
    assert s.source == "Third."


def test_backup_round_trip(session):
    session.answers = {"0": 1}
    session.chat.append({"question": "q", "answer": None, "sources": []})
    restored = from_json(session.to_json().encode())
    assert restored.id != session.id
    restored.id = session.id
    assert restored == session and restored.is_current("quiz")


@pytest.mark.parametrize(
    "damage",
    [
        lambda d: d.update(app="other"),
        lambda d: d["session"].pop("source"),
        lambda d: d["session"].update(chat=[{"question": 3}]),
        lambda d: d["session"]["results"]["quiz"]["payload"]["questions"][0].update(correct=99),
        lambda d: d["session"]["results"]["flashcards"]["payload"].update(cards=[]),
        lambda d: d["session"].update(answers={"50": 0}),
    ],
)
def test_damaged_backups_are_refused(session, damage):
    data = json.loads(session.to_json())
    damage(data)
    with pytest.raises(StudyBuddyError, match="valid"):
        from_json(json.dumps(data).encode())


@pytest.mark.parametrize("raw", [b"", b"[]", b"null", b"\xff\xfe", b"[" * 100_000])
def test_non_backups_are_refused(raw):
    with pytest.raises(StudyBuddyError):
        from_json(raw)


def test_workspace_limits_and_deletion():
    w = Workspace()
    while not w.is_full:
        w.add()
    with pytest.raises(StudyBuddyError):
        w.add()
    while len(w.sessions) > 1:
        w.delete_current()
    only = w.current_id
    w.delete_current()
    assert len(w.sessions) == 1 and w.current_id != only


def test_suggest_name():
    assert suggest_name("\n# Cell biology\nText") == "Cell biology"
    assert len(suggest_name("word " * 40)) <= 48 and suggest_name("\n") == "Untitled session"
