"""Styling and safe HTML snippets.

The visual idea is a highlighter: anything marked in yellow is quoted from the student's own
source, and nothing else in the app uses that colour.
"""

from html import escape

import streamlit as st

_CSS = """
<style>
.block-container { max-width: 60rem; padding-top: 3.5rem; }
.sb-quote { margin: 0; line-height: 1.75; }
.sb-quote mark { background: #FFE96B; color: #16202E; padding: .12em .3em; border-radius: 2px;
  -webkit-box-decoration-break: clone; box-decoration-break: clone; }
.sb-where { display: block; font-size: .8rem; opacity: .75; margin-top: .15rem; }
.sb-prose { line-height: 1.7; max-width: 68ch; margin: 0; overflow-wrap: anywhere; }
.sb-card { min-height: 7rem; display: flex; align-items: center; justify-content: center; text-align: center;
  font-size: 1.35rem; line-height: 1.45; padding: 1rem; overflow-wrap: anywhere; }
.sb-answer { text-align: center; font-size: 1.2rem; font-weight: 650; padding: .25rem 1rem .5rem; overflow-wrap: anywhere; }
.sb-score { font-size: 2.2rem; font-weight: 700; line-height: 1.2; font-variant-numeric: tabular-nums; }
@media (max-width: 640px) { .sb-card { min-height: 5rem; font-size: 1.15rem; } }
</style>
"""


def apply() -> None:
    st.html(_CSS)


def quote(text: str, section: str) -> None:
    st.html(f'<div class="sb-quote"><mark>{escape(text)}</mark><span class="sb-where">Source: {escape(section)}</span></div>')


def prose(text: str) -> None:
    st.html(f'<p class="sb-prose">{escape(text)}</p>')


def block(text: str, name: str) -> None:
    st.html(f'<div class="{name}">{escape(text)}</div>')


def plain(text: str) -> str:
    """Escape text for widgets that render Markdown, such as labels and headings."""
    for character in "\\`*_{}[]()#+-!|~$:<>":
        text = text.replace(character, "\\" + character)
    return " ".join(text.split())
