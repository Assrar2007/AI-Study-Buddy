"""Study sessions held in memory, with JSON backup. Nothing here imports Streamlit."""

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime

from . import config
from .chunking import Section, split_sections
from .errors import StudyBuddyError
from .text import normalise

BACKUP_VERSION = 1
KINDS = ("summary", "explanation", "flashcards", "quiz")


@dataclass
class Result:
    fingerprint: str
    payload: dict
    sections: list[str]
    created: str


@dataclass
class StudySession:
    name: str = "Untitled session"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    source: str = ""
    origins: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    settings: dict = field(default_factory=lambda: {"flashcards": 10, "quiz": 5})
    results: dict[str, Result] = field(default_factory=dict)
    known: list[str] = field(default_factory=list)  # questions marked "Got it"
    learning: list[str] = field(default_factory=list)  # questions marked "Still learning"
    answers: dict[str, int] = field(default_factory=dict)  # question number -> chosen option
    submitted: bool = False
    chat: list[dict] = field(default_factory=list)

    # Source -----------------------------------------------------------------------------
    @property
    def sections(self) -> list[Section]:
        return split_sections(self.source)

    @property
    def included(self) -> list[Section]:
        return [s for s in self.sections if s.id not in self.excluded]

    def add_source(self, text: str, origin: str, notes: list[str], replace: bool = False) -> None:
        combined = text if replace or not self.source.strip() else f"{self.source.rstrip()}\n\n# {origin}\n\n{text}"
        if len(combined) > config.MAX_SOURCE_CHARS:
            raise StudyBuddyError(
                f"Adding this would exceed the {config.MAX_SOURCE_CHARS:,}-character limit for one session. Start a new session for it."
            )
        if replace:
            self.origins, self.notes, self.excluded = [], [], []
        self.source = combined
        self.origins.append(origin)
        self.notes += notes

    # Results ----------------------------------------------------------------------------
    def fingerprint(self, kind: str) -> str:
        """Identifies everything a result depends on, so any change marks it out of date."""
        parts = [kind, config.LANGUAGE_MODEL, str(self.settings.get(kind, ""))]
        parts += [f"{s.title}\n{s.text}" for s in self.included]
        return hashlib.sha256("\0".join(parts).encode()).hexdigest()

    def store(self, kind: str, payload: dict, fingerprint: str, sections: list[str]) -> None:
        self.results[kind] = Result(fingerprint, payload, sections, datetime.now().strftime("%d %b %Y, %H:%M"))
        if kind == "quiz":
            self.retry_quiz()
        if kind == "flashcards":
            current = {c["question"] for c in payload["cards"]}
            self.known = [q for q in self.known if q in current]
            self.learning = [q for q in self.learning if q in current]

    def is_current(self, kind: str) -> bool:
        return kind in self.results and self.results[kind].fingerprint == self.fingerprint(kind)

    # Practice ---------------------------------------------------------------------------
    def mark_card(self, question: str, known: bool) -> None:
        self.known = [q for q in self.known if q != question]
        self.learning = [q for q in self.learning if q != question]
        (self.known if known else self.learning).append(question)

    def retry_quiz(self) -> None:
        self.answers, self.submitted = {}, False

    def score(self) -> tuple[int, int]:
        questions = self.results["quiz"].payload["questions"]
        return sum(self.answers.get(str(i)) == q["correct"] for i, q in enumerate(questions)), len(questions)

    # Backup -----------------------------------------------------------------------------
    def to_json(self) -> str:
        return json.dumps({"app": "ai-study-buddy", "version": BACKUP_VERSION, "session": asdict(self)}, ensure_ascii=False, indent=1)


def _texts(value) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError("expected a list of text")
    return value


def _text(value) -> str:
    if not isinstance(value, str):
        raise ValueError("expected text")
    return value


def _quotes(items) -> list[dict]:
    return [{"text": _text(i["text"]), "section": _text(i["section"])} for i in items]


def _question(item: dict) -> dict:
    clean = {k: _text(item[k]) for k in ("question", "answer", "kind", "quote", "section")}
    return clean | {"written_by_model": bool(item["written_by_model"])}


def _payload(kind: str, data: dict) -> dict:
    """Rebuild a payload field by field, so a damaged or hand-edited backup can't break the app."""
    if kind == "summary":
        parts = [
            {"title": _text(p["title"]), "summary": p["summary"] and _text(p["summary"]), "points": _quotes(p["points"])}
            for p in data["parts"]
        ]
        return {"overview": _quotes(data["overview"]), "parts": parts}
    if kind == "explanation":
        keys = ("term", "meaning", "quote", "section")
        return {
            "parts": [
                {
                    "title": _text(p["title"]),
                    "explanation": p["explanation"] and _text(p["explanation"]),
                    "terms": [{k: _text(t[k]) for k in keys} for t in p["terms"]],
                    "reasons": _quotes(p["reasons"]),
                }
                for p in data["parts"]
            ]
        }
    if kind == "flashcards":
        cards = [_question(c) for c in data["cards"]]
        if not cards:
            raise ValueError("no cards")
        return {"cards": cards}
    questions = []
    for item in data["questions"]:
        options, correct = _texts(item["options"]), item["correct"]
        if type(correct) is not int or not 0 <= correct < len(options) or options[correct] != item["answer"]:
            raise ValueError("answer key doesn't match")
        questions.append(_question(item) | {"options": options, "correct": correct})
    if not questions:
        raise ValueError("no questions")
    return {"questions": questions}


def from_json(raw: bytes) -> StudySession:
    """Restore a backup as a new session."""
    if len(raw) > config.MAX_BACKUP_MB * 1024 * 1024:
        raise StudyBuddyError(f"This backup is larger than {config.MAX_BACKUP_MB} MB, so it can't be opened.")
    try:
        document = json.loads(raw.decode("utf-8"))
        if document["app"] != "ai-study-buddy" or document["version"] != BACKUP_VERSION:
            raise ValueError("not a backup from this version")
        data = document["session"]
        session = StudySession(
            name=_text(data["name"])[:80] or "Restored session",
            source=_text(data["source"])[: config.MAX_SOURCE_CHARS + 1],
            origins=_texts(data["origins"]),
            notes=_texts(data["notes"]),
            excluded=_texts(data["excluded"]),
            known=_texts(data["known"]),
            learning=_texts(data["learning"]),
            submitted=bool(data["submitted"]),
            chat=[
                {"question": _text(c["question"]), "answer": c["answer"] and _text(c["answer"]), "sources": _quotes(c["sources"])}
                for c in data["chat"]
            ],
        )
        if len(session.source) > config.MAX_SOURCE_CHARS:
            raise ValueError("source too long")
        for kind, low, high in (("flashcards", 5, 30), ("quiz", 3, 20)):
            session.settings[kind] = min(high, max(low, int(data["settings"][kind])))
        for kind in KINDS:
            if kind in data["results"]:
                r = data["results"][kind]
                session.results[kind] = Result(
                    _text(r["fingerprint"]), _payload(kind, r["payload"]), _texts(r["sections"]), _text(r["created"])
                )
        if "quiz" in session.results:
            questions = session.results["quiz"].payload["questions"]
            for key, choice in data["answers"].items():
                if type(choice) is int and 0 <= choice < len(questions[int(key)]["options"]):
                    session.answers[str(int(key))] = choice
        else:
            session.submitted = False
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError) as error:
        raise StudyBuddyError("This file isn't a valid AI Study Buddy backup. Choose a .json file saved from this app.") from error
    return session


class Workspace:
    """All sessions belonging to one browser tab."""

    def __init__(self) -> None:
        first = StudySession()
        self.sessions: dict[str, StudySession] = {first.id: first}
        self.current_id = first.id

    @property
    def current(self) -> StudySession:
        return self.sessions[self.current_id]

    @property
    def is_full(self) -> bool:
        return len(self.sessions) >= config.MAX_SESSIONS

    def add(self, session: StudySession | None = None) -> StudySession:
        if self.is_full:
            raise StudyBuddyError(f"You can keep {config.MAX_SESSIONS} sessions open. Back one up and delete it to make room.")
        session = session or StudySession()
        self.sessions[session.id] = session
        self.current_id = session.id
        return session

    def delete_current(self) -> None:
        del self.sessions[self.current_id]
        if not self.sessions:
            self.add()
        self.current_id = next(reversed(self.sessions))


def suggest_name(text: str) -> str:
    """A session name from the first heading or line of pasted text."""
    line = next((l.strip("# \t") for l in text.splitlines() if normalise(l)), "")
    return (line[:47].rsplit(" ", 1)[0] + "…" if len(line) > 48 else line) or "Untitled session"
