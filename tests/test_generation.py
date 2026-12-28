import random

import pytest

from conftest import FakeModel
from studybuddy import generation
from studybuddy.chunking import build_chunks, split_sections
from studybuddy.errors import StudyBuddyError
from studybuddy.grounding import parse_answer, parse_question, same_answer, search, support
from studybuddy.terms import find_definitions, find_terms
from studybuddy.text import normalise


@pytest.mark.parametrize(
    "raw, expected",
    [("Answer: the stroma", "the stroma"), ("(b) RuBisCO", "RuBisCO"), ("Unanswerable.", None), ("unanswerable", None), ("", None), ("?", None), ("not mentioned in the text", None)],
)
def test_parse_answer(raw, expected):
    assert parse_answer(raw) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [("Question: what is a cell made of?", "What is a cell made of?"), ("Q1. Who led the revolution?", "Who led the revolution?"),
     ("A statement.", None), ("Why?", None), ("What is it? Who was it then?", None)],
)
def test_parse_question(raw, expected):
    assert parse_question(raw) == expected


def test_support_rejects_new_words_and_numbers():
    source = "The heart has four chambers and beats 72 times per minute."
    assert support("Hearts beat 72 times", source) == 1
    assert support("The heart beats 80 times", source) == 0
    assert support("Elephants enjoy swimming", source) == 0


def test_same_answer():
    assert same_answer("the left atrium", "left atrium") and same_answer("1789", "1789")
    assert not same_answer("left atrium", "right ventricle") and not same_answer("1789", "1793")


def test_terms_are_whole_and_useful(chunks):
    terms = {t.text: t.kind for t in find_terms(chunks)}
    assert terms["RuBisCO"] == "name" and terms["1789"] == "year" and "Committee of Public Safety" in terms
    assert "14" not in terms and not any(t.endswith(",") for t in terms)


@pytest.mark.parametrize("make", [generation.make_flashcards, generation.make_quiz])
def test_answers_and_quotes_come_from_the_source(chunks, notes, fake, make):
    payload = make(chunks, fake, 6)
    items = payload.get("cards") or payload["questions"]
    assert len(items) == 6 and len({i["question"] for i in items}) == 6
    assert {i["section"] for i in items} == {"Photosynthesis", "The French Revolution"}
    for item in items:
        assert item["quote"] in notes and item["answer"] in item["quote"]


def test_quiz_options_are_distinct_with_one_correct(chunks, fake):
    for item in generation.make_quiz(chunks, fake, 8)["questions"]:
        assert item["options"][item["correct"]] == item["answer"]
        assert len({normalise(o) for o in item["options"]}) == len(item["options"]) >= 3
        wrong = [o for o in item["options"] if o != item["answer"]]
        assert not any(normalise(o) in normalise(item["quote"]) for o in wrong if item["kind"] in ("term", "name"))


def test_question_the_model_cannot_answer_back_is_replaced(chunks):
    class Forgetful(FakeModel):
        def _reply(self, prompt):
            return "something unrelated" if prompt.endswith("Answer:") else super()._reply(prompt)

    cards = generation.make_flashcards(chunks, Forgetful(), 5)["cards"]
    assert len(cards) == 5 and all(not c["written_by_model"] and "_____" in c["question"] for c in cards)


def test_number_options_are_sensible():
    rng = random.Random(1)
    assert all(0 <= int(o.rstrip("%")) <= 100 and o != "90%" for o in generation._number_options("90%", rng))
    assert all("," in o for o in generation._number_options("12,500 years", rng))


def test_invented_prose_is_dropped_and_every_part_is_covered(chunks):
    made_up = generation.make_summary(chunks, FakeModel(prose="Dragons rule the kingdom and eat many golden apples every single day."))
    assert [p["title"] for p in made_up["parts"]] == ["Photosynthesis", "The French Revolution"]
    assert all(p["summary"] is None and p["points"] for p in made_up["parts"])
    grounded = generation.make_summary(chunks, FakeModel())
    assert all(p["summary"] for p in grounded["parts"])


def test_definitions_are_only_those_the_source_states():
    text = (
        "Osmosis is the movement of water across a membrane. Leaves contain a green pigment called chlorophyll. "
        "A crowd stormed the Bastille, a royal fortress and prison in Paris. It is the largest one. "
        "Plants convert light energy into chemical energy. The sinoatrial node, located in the right atrium, acts as the natural pacemaker."
    )
    chunk = build_chunks(split_sections(text), 360, lambda t: len(t.split()))[0]
    assert {d["term"]: d["meaning"] for d in find_definitions(chunk)} == {
        "Osmosis": "the movement of water across a membrane",
        "chlorophyll": "a green pigment",
        "Bastille": "a royal fortress and prison in Paris",
        "sinoatrial node": "the natural pacemaker",
    }


def test_explanation_quotes_the_source(chunks, notes):
    parts = generation.make_explanation(chunks, FakeModel(prose="invented nonsense about dragons and castles in the sky today"))["parts"]
    assert len(parts) == 2 and all(p["explanation"] is None for p in parts)
    quotes = [t["quote"] for p in parts for t in p["terms"]] + [r["text"] for p in parts for r in p["reasons"]]
    assert quotes and all(q in notes for q in quotes)


def test_too_little_material_is_refused(fake):
    chunks = build_chunks(split_sections("Only a few words."), 360, fake.count_tokens)
    for make in (generation.make_summary, generation.make_explanation):
        with pytest.raises(StudyBuddyError, match="only 4 words"):
            make(chunks, fake)
    assert fake.calls == 0


def test_search_finds_the_right_section(chunks):
    assert search(chunks, "Who was executed by guillotine?")[0][0].label == "The French Revolution"
    assert search(chunks, "zebra xylophone") == []


def test_chat_answers_with_quote_or_declines(chunks):
    model = FakeModel(answers={"Who was executed by guillotine?": "Louis XVI", "Which enzyme fixes carbon dioxide?": "Pepsin"})
    good = generation.answer_question(chunks, "Who was executed by guillotine?", model)
    assert good["answer"] == "Louis XVI" and "guillotine" in good["sources"][0]["text"]
    invented = generation.answer_question(chunks, "Which enzyme fixes carbon dioxide?", model)
    assert invented["answer"] is None and "RuBisCO" in invented["sources"][0]["text"]
    before = model.calls
    assert generation.answer_question(chunks, "Who invented telephones?", model)["answer"] is None
    assert model.calls == before
