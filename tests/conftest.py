import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NOTES = """# Photosynthesis

Photosynthesis is the process by which green plants convert light energy into chemical energy. It takes place in the chloroplasts, which contain a green pigment called chlorophyll. During the light-dependent reactions, water is split and oxygen is released as a by-product. In the Calvin cycle, which occurs in the stroma, carbon dioxide is fixed into glucose by the enzyme RuBisCO.

# The French Revolution

The French Revolution began in 1789 with the convocation of the Estates General. On 14 July 1789, a crowd stormed the Bastille, a royal fortress in Paris. Louis XVI was executed by guillotine in January 1793. The Reign of Terror, led by Maximilien Robespierre and the Committee of Public Safety, followed until July 1794. Napoleon Bonaparte seized power in November 1799.
"""


class FakeModel:
    """Follows the same prompts as FLAN-T5, with scripted behaviour."""

    def __init__(self, answers=None, prose=None):
        self.answers, self.prose, self.calls, self.asked = answers or {}, prose, 0, {}

    def count_tokens(self, text):
        return len(text.split())

    def generate(self, prompts, max_new_tokens, beams=1, batch_size=8):
        self.calls += 1
        return [self._reply(p) for p in prompts]

    def _reply(self, prompt):
        made = re.search(r'whose answer is "(.+?)"\.', prompt)
        if made:
            question = f"What does the text say about fact {chr(97 + len(self.asked) % 26)}?"
            self.asked[question] = made.group(1)
            return question
        asked = re.search(r"Question: (.+)\nAnswer:$", prompt)
        if asked:
            return self.answers.get(asked.group(1), self.asked.get(asked.group(1), "unanswerable"))
        if self.prose is not None:
            return self.prose
        body = prompt.split("Article: ")[-1].split("beginner in plain language.\n\n")[-1]
        return body.split(". ")[0] + "."


@pytest.fixture
def notes():
    return NOTES


@pytest.fixture
def fake():
    return FakeModel()


@pytest.fixture
def chunks(notes, fake):
    from studybuddy.chunking import build_chunks, split_sections

    return build_chunks(split_sections(notes), 360, fake.count_tokens)
