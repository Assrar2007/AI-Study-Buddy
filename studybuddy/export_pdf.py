"""Lay out a study pack as a paginated PDF using an embedded Unicode font."""

import io
import unicodedata
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer

from .session import StudySession

_FONTS = Path(__file__).resolve().parent.parent / "assets" / "fonts"
_INK, _BLUE, _GREY, _MARK = (colors.HexColor(c) for c in ("#16202E", "#1D4ED8", "#5A6677", "#FFF3A3"))
TITLES = {"summary": "Summary", "explanation": "Explanation", "flashcards": "Flashcards", "quiz": "Quiz", "source": "Source text"}


def _register_fonts() -> None:
    if "Study" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("Study", str(_FONTS / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("Study-Bold", str(_FONTS / "DejaVuSans-Bold.ttf")))
        pdfmetrics.registerFontFamily("Study", normal="Study", bold="Study-Bold", italic="Study", boldItalic="Study-Bold")


def _styles() -> dict[str, ParagraphStyle]:
    base = ParagraphStyle("body", fontName="Study", fontSize=9.5, leading=14.5, textColor=_INK, spaceAfter=5, splitLongWords=1)

    def style(name, **options):
        return ParagraphStyle(name, parent=base, **options)

    return {
        "body": base,
        "title": style("title", fontName="Study-Bold", fontSize=22, leading=28, spaceAfter=8),
        "h1": style("h1", fontName="Study-Bold", fontSize=15, leading=20, textColor=_BLUE, spaceAfter=8, keepWithNext=1),
        "h2": style("h2", fontName="Study-Bold", fontSize=10.5, leading=15, spaceBefore=9, spaceAfter=4, keepWithNext=1),
        "small": style("small", fontSize=8, leading=12, textColor=_GREY),
        "quote": style("quote", fontSize=8.5, leading=13, backColor=_MARK, borderPadding=(3, 5, 3, 5), leftIndent=6, rightIndent=6, spaceBefore=4, spaceAfter=9),
        "bullet": style("bullet", leftIndent=12, bulletIndent=2),
    }


def missing_characters(text: str) -> set[str]:
    """Characters the bundled font can't draw, such as Chinese or most emoji."""
    _register_fonts()
    available = pdfmetrics.getFont("Study").face.charToGlyph
    return {c for c in text if ord(c) not in available and not c.isspace() and unicodedata.category(c) not in ("Cf", "Mn", "Cc")}


def available_parts(session: StudySession) -> list[str]:
    return [k for k in ("summary", "explanation", "flashcards", "quiz") if session.is_current(k)]


def build_pdf(session: StudySession, parts: list[str]) -> bytes:
    _register_fonts()
    styles = _styles()

    def p(text: str, style: str = "body", **options) -> Paragraph:
        return Paragraph(escape(text), styles[style], **options)

    def quote(item: dict, key: str = "text") -> Paragraph:
        return Paragraph(f"{escape(item[key])}<br/><font size=7 color='#5A6677'>Source: {escape(item['section'])}</font>", styles["quote"])

    parts = [k for k in TITLES if k in parts and (k == "source" or session.is_current(k))]
    origins = ", ".join(session.origins) or "Typed into the app"
    story = [
        p(session.name, "title"),
        p(f"Made with AI Study Buddy on {datetime.now():%d %B %Y}", "small"),
        p(f"Source: {origins}", "small"),
        p("Contents: " + ", ".join(TITLES[k] for k in parts), "small"),
        p(
            "This pack was generated automatically and may contain mistakes or miss important points. "
            "Highlighted text is quoted from your source. Check anything important against the original.",
            "small",
        ),
    ]
    if session.notes:
        story.append(p("Import notes: " + " ".join(session.notes), "small"))
    story.append(Spacer(1, 6 * mm))

    answers = []
    for number, kind in enumerate(parts):
        if number:
            story.append(PageBreak())
        story.append(p(TITLES[kind], "h1"))
        if kind == "source":
            for section in session.sections:
                skipped = " (not used for study material)" if section.id in session.excluded else ""
                story.append(p(section.title + skipped, "h2"))
                story += [p(block.strip()) for block in section.text.split("\n\n") if block.strip()]
            continue
        result = session.results[kind]
        payload = result.payload
        story.append(p("Based on: " + ", ".join(result.sections), "small"))
        if kind == "summary":
            if payload["overview"]:
                story.append(p("Key sentences from the whole source", "h2"))
                story += [quote(point) for point in payload["overview"]]
            for part in payload["parts"]:
                story.append(p(part["title"], "h2"))
                if part["summary"]:
                    story.append(p(part["summary"]))
                story += [quote(point) for point in part["points"]]
        elif kind == "explanation":
            for part in payload["parts"]:
                story.append(p(part["title"], "h2"))
                if part["explanation"]:
                    story.append(p(part["explanation"]))
                for term in part["terms"]:
                    line = f"<b>{escape(term['term'])}</b>: {escape(term['meaning'])}"
                    story.append(KeepTogether([Paragraph(line, styles["body"]), quote(term, "quote")]))
                if part["reasons"]:
                    story.append(p("How and why", "h2"))
                    story += [quote(item) for item in part["reasons"]]
        elif kind == "flashcards":
            for i, card in enumerate(payload["cards"], 1):
                answer = Paragraph(f"<b>Answer:</b> {escape(card['answer'])}", styles["body"])
                story.append(KeepTogether([p(f"{i}. {card['question']}", "h2"), answer, quote(card, "quote")]))
        elif kind == "quiz":
            for i, item in enumerate(payload["questions"], 1):
                options = [p(option, "bullet", bulletText=f"{chr(65 + j)}.") for j, option in enumerate(item["options"])]
                story.append(KeepTogether([p(f"{i}. {item['question']}", "h2"), *options]))
                line = f"<b>{i}. {chr(65 + item['correct'])}.</b> {escape(item['answer'])}"
                answers.append(KeepTogether([Paragraph(line, styles["body"]), quote(item, "quote")]))
            story += [PageBreak(), p("Quiz answers", "h1"), *answers]

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Study", 7.5)
        canvas.setFillColor(_GREY)
        name = session.name if len(session.name) <= 70 else session.name[:69] + "…"
        canvas.drawString(20 * mm, 11 * mm, name)
        canvas.drawRightString(A4[0] - 20 * mm, 11 * mm, f"Page {document.page}")
        canvas.restoreState()

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=20 * mm,
        title=session.name, author="AI Study Buddy", subject=f"Study pack from {origins}",
    )
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
