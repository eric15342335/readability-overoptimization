# mypy: disallow-untyped-calls=False
"""Shared parts of the report checks: the lists the author edits, the registry and the readers.

See ``check_report.py`` for how to run the checks. The upper-case lists below (``JARGON``,
``MODEL_NAMES``, ``LINKED_NAMES``, ``ALLOWED_DASH_NAMES``, ``PROSE_TABLES``, ``PRIVATE_PATTERNS``)
are meant to be extended.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

# --------------------------------------------------------------------------------------------
# Lists and limits the author may edit
# --------------------------------------------------------------------------------------------

STUDENT_ID = "23340240063"
AFFILIATION = "Fudan University"
MAIN_TEXT_LAST_PAGE = 6
BLANK_AREA_LIMIT = 0.25  # largest blank region as a fraction of the text area
CAPTION_MAX_WORDS = 70
PARAGRAPH_MAX_WORDS = 120
NUMBERS_PER_PARAGRAPH = 3
OVERFULL_LIMIT_PT = 2.0
FIG_FONT_MIN, FIG_FONT_MAX = 6.5, 9.0
FIG_WIDTHS = {"columnwidth": 218.0, "textwidth": 454.0}
FIG_WIDTH_TOL = 4.0
TABLE_MIN_FONT = 7.95
CMDBOX_MAX_CHARS = 48  # Inconsolata 8 pt in one ACL column

# Tables whose cells are prose (X or p{} columns): rows may wrap there by design.
PROSE_TABLES = {"tab:examples", "tab:ai_decisions"}

# Home-made jargon to replace or define (soft). A plain string is matched case-insensitively as
# a literal; a string starting with "re:" is a regular expression. The optional second item limits
# the search to one table (by label); None searches all text outside the references.
JARGON: list[tuple[str, str | None]] = [
    ("cheat 1", None),
    ("cheat 2", None),
    ("cheat 3", None),
    ("cheat 4", None),
    ("+length", None),
    (r"re:\bcheat\s+(?:L|level\s*)[1-4]\b", None),
    ("ZeroMQ", "tab:ai_decisions"),
    (r"re:\bMPS\b", "tab:ai_decisions"),
]

# Model names that should be set in monospace in the body and captions (soft).
MODEL_NAMES = [
    "GLM-5.3-Flash",
    "qwen3.8-flash",
    "Qwen3-1.7B",
    r"Gemma\s*4\s*26B-A4B",
    "gte-modernbert-base",
]

# Libraries, models and datasets that need a clickable link on first mention (soft).
LINKED_NAMES = [
    "verl",
    "vLLM",
    "PyTorch",
    "Transformers",
    "Label Studio",
    "Qwen3-1.7B",
    "GLM-5.3-Flash",
    "qwen3.8-flash",
    "Gemma",
    "gte-modernbert-base",
    "Dolly",
    "Wikipedia",
]

# Proper names written with an en dash; any other word--word dash fails.
ALLOWED_DASH_NAMES = ["Flesch--Kincaid"]
# Allowed dash patterns, stated explicitly:
#   1. number ranges: 2--5, $1.5$--$1.9$, 80--87\%, 0.0--0.5\%, steps 1--10;
#   2. the proper names in ALLOWED_DASH_NAMES;
#   3. an empty table cell written as --- or {---} inside a tabular.
# Everything else (--, ---, U+2013, U+2014 in prose) fails.

# Private or machine-specific strings that must not appear anywhere in the PDF text.
PRIVATE_PATTERNS: list[tuple[str, str]] = [
    (".scratch", r"\.scratch"),
    ("/inspire", r"/inspire"),
    ("/root", r"/root\b"),
    ("Windows drive path", r"\b[A-Za-z]:[\\/]"),
    ("Git Bash home path", r"(?i)/c/users/"),
    ("tenant drive", r"tenant_|\binspire\b"),
    ("checkpoint folder", r"global_step_\d+|\bgrpo\d\b"),
    ("localhost", r"\blocalhost\b|127\.0\.0\.1"),
    ("internal hostname", r"\b[\w-]+\.(?:local|internal|lan|intra|corp)\b"),
    ("user@host", r"\b[\w.-]+@(?!\$)[\w-]+(?:\.[\w-]+)+"),
]
IPV4 = r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])"
IPV4_ALLOWED_CONTEXT = r"(?i)maca\s?$"  # MACA 3.8.0.9 is a version string, not an address
USER_HOST_ALLOWED = r"(?i)@(?:(?:m\.)?fudan\.edu\.cn|connect\.hku\.hk)$"  # author mail

# File names that belong in command boxes or the one data-availability sentence only.
FILE_NAME_RE = (
    r"\.csv\b|\.jsonl?\b|\.txt\b|\.tex\b|\.py\b|\.sh\b|\.ps1\b|\bresults/|\bscripts/|"
    r"\bsrc/|\.planning/|\bconfigs/"
)
DATA_AVAILABILITY_CUE = r"(?i)\breleased?\b|\bavailable\b"

SHELL_BUILTINS = {"PWD", "HOME", "USER", "PATH", "SHELL", "OLDPWD", "RANDOM"}

MONO_FONT = re.compile(r"(?i)inconsolata|mono|courier|typewriter|cmtt|zi4")
SERIF_FONT = re.compile(r"(?i)times|roman|serif(?!.*sans)|nimbusrom|cmr\d|georgia|garamond|minion")
SANS_FONT = re.compile(
    r"(?i)arial|helvetica|dejavusans|liberationsans|nimbussan|geist|inter\b|sourcesans|"
    r"opensans|roboto|lato|fira ?sans|noto ?sans|segoe|calibri|verdana"
)

# --------------------------------------------------------------------------------------------
# Results and the check registry
# --------------------------------------------------------------------------------------------


@dataclass
class Result:
    """One line of output."""

    status: str  # PASS, FAIL, WARN or INFO
    check: str
    where: str = ""
    evidence: str = ""


@dataclass
class Check:
    """A registered check: hard checks FAIL, soft ones WARN."""

    func: Callable[[Ctx], list[Result]]
    soft: bool


CHECKS: list[Check] = []


def check(
    *, soft: bool = False
) -> Callable[[Callable[[Ctx], list[Result]]], Callable[..., list[Result]]]:
    """Register a check function."""

    def wrap(func: Callable[[Ctx], list[Result]]) -> Callable[[Ctx], list[Result]]:
        CHECKS.append(Check(func, soft))
        return func

    return wrap


def bad(name: str, where: str, evidence: str) -> Result:
    """Make a failing result; soft checks turn FAIL into WARN in run_checks."""
    return Result("FAIL", name, where, evidence)


def ok(name: str, evidence: str = "") -> Result:
    """Make a passing result."""
    return Result("PASS", name, "", evidence)


# --------------------------------------------------------------------------------------------
# LaTeX source helpers
# --------------------------------------------------------------------------------------------


def strip_comments(tex: str) -> str:
    """Blank out % comments, keeping line numbers and character offsets."""
    return re.sub(r"(?<!\\)%[^\n]*", lambda m: " " * len(m.group()), tex)


def read_with_inputs(path: Path) -> str:
    """Text of path with each line that inputs a local .tex file replaced by that file's text."""

    def inline(m: re.Match[str]) -> str:
        part = path.parent / f"{m.group(1)}.tex"
        return part.read_text(encoding="utf-8") if part.exists() else m.group()

    return re.sub(r"^\\input\{([^}]+)\}\n", inline, path.read_text(encoding="utf-8"), flags=re.M)


def brace_arg(s: str, i: int) -> tuple[str, int]:
    """Return the balanced {...} group starting at s[i] == '{' and the index after it."""
    assert s[i] == "{", s[i : i + 20]
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{" and s[j - 1] != "\\":
            depth += 1
        elif s[j] == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return s[i + 1 : j], j + 1
    return s[i + 1 :], len(s)


def iter_command(tex: str, name: str) -> Iterator[tuple[int, str]]:
    r"""Yield (offset, first mandatory argument) for every \name[..]{...}."""
    for m in re.finditer(rf"\\{name}\*?\s*(?:\[[^\]]*\]\s*)*(?=\{{)", tex):
        arg, _ = brace_arg(tex, m.end())
        yield m.start(), arg


def iter_env(tex: str, name: str) -> Iterator[tuple[int, int, str]]:
    r"""Yield (start, end, body) for every non-nested \begin{name} ... \end{name}."""
    pat = re.compile(rf"\\begin\{{{re.escape(name)}\}}(.*?)\\end\{{{re.escape(name)}\}}", re.S)
    for m in pat.finditer(tex):
        yield m.start(), m.end(), m.group(1)


def line_no(tex: str, pos: int) -> int:
    """1-based source line of an offset."""
    return tex.count("\n", 0, pos) + 1


TEXT_MACROS = r"textbf|emph|textit|texttt|textsc|mathrm|mathit|text|path|url|textsf|mbox|boldsymbol"


def detex(s: str) -> str:
    """Plain text from LaTeX, good enough to count words and find a passage in the PDF."""
    s = re.sub(r"\\(?:cite\w*|ref|eqref|label|footnote)\*?(?:\[[^\]]*\])*\{[^}]*\}", " ", s)
    s = re.sub(r"\\begin\{(equation|align)\*?\}.*?\\end\{\1\*?\}", " ", s, flags=re.S)
    s = s.replace("{,}", "").replace("~", " ").replace("\\%", "%").replace("\\&", "&")
    s = s.replace("``", '"').replace("''", '"').replace("---", "\u2014").replace("--", "\u2013")
    for _ in range(3):
        s = re.sub(rf"\\(?:{TEXT_MACROS})\s*\{{([^{{}}]*)\}}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)
    s = re.sub(r"[{}$\\^_]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def word_count(plain: str) -> int:
    """Count words that contain a letter or a digit."""
    return sum(1 for w in plain.split() if re.search(r"\w", w))


def letter_words(s: str) -> list[str]:
    """Lower-case alphabetic words, for matching LaTeX source against PDF text."""
    s = unicodedata.normalize("NFKC", s).lower()
    return re.findall(r"[a-z]+", s)


# --------------------------------------------------------------------------------------------
# PDF helpers
# --------------------------------------------------------------------------------------------


@dataclass
class Line:
    """One PDF text line in content-stream order."""

    page: int  # 1-based
    bbox: pymupdf.Rect
    text: str
    fonts: list[str]  # font name per character of text
    sizes: list[float]  # font size per character
    region: str = "main"  # main, refs or appendix


def span_line(pno: int, ln: dict[str, Any]) -> Line:
    """One pymupdf text line as a Line with per-character fonts and sizes."""
    text, fonts, sizes = "", [], []
    for sp in ln["spans"]:
        t = unicodedata.normalize("NFKC", sp["text"])
        text += t
        fonts += [sp["font"]] * len(t)
        sizes += [sp["size"]] * len(t)
    return Line(pno, pymupdf.Rect(ln["bbox"]), text, fonts, sizes)


def tag_regions(lines: list[Line]) -> None:
    """Mark lines from the References heading as refs, and from appendix A on as appendix."""
    region = "main"
    for ln in lines:
        big_bold = ln.sizes and max(ln.sizes) > 11.5 and "Medi" in "".join(set(ln.fonts))
        if big_bold and ln.text.strip() == "References":
            region = "refs"
        elif region == "refs" and big_bold and re.match(r"^A\s+[A-Z]", ln.text.strip()):
            region = "appendix"
        ln.region = region


def read_lines(doc: pymupdf.Document) -> list[Line]:
    """All text lines with per-character fonts, tagged main / refs / appendix."""
    out: list[Line] = []
    for pno in range(1, doc.page_count + 1):
        raw = [ln for b in doc[pno - 1].get_text("dict")["blocks"] for ln in b.get("lines", [])]
        for cur in (span_line(pno, ln) for ln in raw):
            prev = out[-1] if out else None
            if not cur.text.strip():
                continue
            if (
                prev
                and prev.page == pno
                and abs(prev.bbox.y1 - cur.bbox.y1) < 1.5
                and cur.bbox.x0 > prev.bbox.x1
            ):
                # Same baseline, to the right: one visual line (heading number and title,
                # table cells, a command and its trailing comment).
                prev.text += " " + cur.text
                prev.fonts += [cur.fonts[0], *cur.fonts]
                prev.sizes += [cur.sizes[0], *cur.sizes]
                prev.bbox |= cur.bbox
            else:
                out.append(cur)
    tag_regions(out)
    return out


def is_heading(ln: Line) -> bool:
    """Section headings: bold, 12 pt, start with a number or appendix letter."""
    return (
        bool(ln.sizes)
        and max(ln.sizes) > 11.5
        and "Medi" in "".join(set(ln.fonts))
        and bool(re.match(r"^(?:\d+|[A-H])\s+[A-Z]", ln.text.strip()))
    )


# --------------------------------------------------------------------------------------------
# Context
# --------------------------------------------------------------------------------------------


@dataclass
class Ctx:  # pylint: disable=too-many-instance-attributes  # shared state for every check
    """Everything the checks read, loaded once."""

    pdf_path: Path
    tex_path: Path
    tex: str = ""
    body: str = ""  # from \begin{document}, comments blanked, offsets kept relative to tex
    body_start: int = 0
    doc: pymupdf.Document = field(init=False)
    lines: list[Line] = field(default_factory=list)
    page_words: list[str] = field(default_factory=list)
    labels: dict[str, tuple[str, int]] = field(default_factory=dict)  # label -> (number, page)
    log: str = ""
    table_regions: dict[str, tuple[int, pymupdf.Rect]] = field(default_factory=dict)

    def load(self) -> None:
        """Read the PDF, the source with the files it inputs, main.aux and main.log."""
        self.tex = strip_comments(read_with_inputs(self.tex_path))
        self.body_start = self.tex.find("\\begin{document}")
        self.body = self.tex[self.body_start :]
        self.doc = pymupdf.open(self.pdf_path)
        self.lines = read_lines(self.doc)
        for p in range(1, self.doc.page_count + 1):
            joined = " ".join(ln.text for ln in self.lines if ln.page == p)
            joined = re.sub(r"(\w)-\s+(\w)", r"\1\2", joined)  # undo hyphenation
            self.page_words.append(" ".join(letter_words(joined)))
        aux = self.tex_path.with_suffix(".aux")
        if aux.exists():
            for m in re.finditer(
                r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}\{(\d+)\}", aux.read_text("utf-8")
            ):
                self.labels[m.group(1)] = (m.group(2), int(m.group(3)))
        log = self.tex_path.with_suffix(".log")
        self.log = log.read_text("utf-8", errors="replace") if log.exists() else ""

    @property
    def refs_page(self) -> int | None:
        """Page of the References heading."""
        return next((ln.page for ln in self.lines if ln.region == "refs"), None)

    def locate(self, plain: str) -> int | None:
        """Page on which a source passage appears, found by a run of 6 alphabetic words."""
        words = letter_words(plain)
        for start in range(0, max(1, len(words) - 5), 3):
            snippet = " ".join(words[start : start + 6])
            if len(snippet) < 12:
                continue
            for p, text in enumerate(self.page_words, start=1):
                if snippet in text:
                    return p
        return None

    def where(self, pos: int, plain: str = "") -> str:
        """'p.N l.M' for a source offset."""
        page = self.locate(plain) if plain else None
        return f"p.{page or '?'} l.{line_no(self.tex, pos)}"
