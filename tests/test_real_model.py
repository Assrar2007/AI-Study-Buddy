"""Checks behaviour that only the real FLAN-T5 can show. Run with: pytest -m model"""

import pytest

from studybuddy import config, generation
from studybuddy.chunking import build_chunks, split_sections

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def model():
    from studybuddy.models import LanguageModel

    return LanguageModel()


@pytest.fixture
def real_chunks(notes, model):
    return build_chunks(split_sections(notes), config.CHUNK_TOKENS, model.count_tokens)


@pytest.mark.parametrize("question, expected", [("Who was executed by guillotine?", "Louis XVI"), ("When did the French Revolution begin?", "1789")])
def test_answers_supported_questions(real_chunks, model, question, expected):
    assert expected in generation.answer_question(real_chunks, question, model)["answer"]


@pytest.mark.parametrize("question", ["What is the capital of Germany?", "When did the Russian Revolution begin?", "Who discovered chlorophyll?"])
def test_declines_unsupported_questions(real_chunks, model, question):
    assert generation.answer_question(real_chunks, question, model)["answer"] is None


def test_writes_and_verifies_questions(real_chunks, model):
    cards = generation.make_flashcards(real_chunks, model, 5)["cards"]
    assert len(cards) == 5 and sum(c["written_by_model"] for c in cards) >= 3


def test_refuses_to_truncate(model):
    with pytest.raises(ValueError, match="input limit"):
        model.generate(["word " * 600], max_new_tokens=5)
