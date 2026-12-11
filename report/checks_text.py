# mypy: disallow-untyped-calls=False
"""Report checks on text: prose, private paths, build log, structure and command boxes."""

from __future__ import annotations

import re
from collections import Counter

import pymupdf

from checklib import (
    ALLOWED_DASH_NAMES,
    CAPTION_MAX_WORDS,
    CMDBOX_MAX_CHARS,
    DATA_AVAILABILITY_CUE,
    FILE_NAME_RE,
    IPV4,
    IPV4_ALLOWED_CONTEXT,
    JARGON,
    LINKED_NAMES,
    MODEL_NAMES,
    MONO_FONT,
    NUMBERS_PER_PARAGRAPH,
    OVERFULL_LIMIT_PT,
    PARAGRAPH_MAX_WORDS,
    PRIVATE_PATTERNS,
    SHELL_BUILTINS,
    USER_HOST_ALLOWED,
    Ctx,
    Line,
    Result,
    bad,
    check,
    detex,
    iter_command,
    iter_env,
    line_no,
    ok,
    word_count,
)
from checks_layout import table_region

# --------------------------------------------------------------------------------------------
# Checks: prose
# --------------------------------------------------------------------------------------------


@check()
def caption_length(ctx: Ctx) -> list[Result]:
    """Every caption has at most 70 words (design rule 6)."""
    name = "caption_length"
    out, counts = [], []
    for pos, arg in iter_command(ctx.body, "caption"):
        plain = detex(arg)
        n = word_count(plain)
        counts.append(n)
        if n > CAPTION_MAX_WORDS:
            out.append(
                bad(name, ctx.where(ctx.body_start + pos, plain), f"{n} words: {plain[:60]}...")
            )
    return out or [ok(name, f"word counts {counts}")]


def main_paragraphs(ctx: Ctx) -> list[tuple[int, str]]:
    """(offset, source) of each prose paragraph from the Introduction to the bibliography."""
    start = ctx.tex.find("\\section", ctx.body_start)
    end = ctx.tex.find("\\bibliography", start)
    text = ctx.tex[start:end]
    for env in (
        "figure",
        "figure*",
        "table",
        "table*",
        "cmdbox",
        "equation",
        "itemize",
        "enumerate",
    ):
        text = re.sub(
            rf"\\begin\{{{re.escape(env)}\}}.*?\\end\{{{re.escape(env)}\}}",
            lambda m: re.sub(r"[^\n]", " ", m.group()),
            text,
            flags=re.S,
        )
    text = re.sub(
        r"\\(?:sub)*section\*?\{[^}]*\}|\\paragraph\{[^}]*\}|\\label\{[^}]*\}", "\n\n", text
    )
    out = []
    for m in re.finditer(r"(?:[^\n]|\n(?!\s*\n))+", text):
        para = m.group()
        if word_count(detex(para)) >= 8:
            out.append((start + m.start(), para))
    return out


@check(soft=True)
def paragraph_length(ctx: Ctx) -> list[Result]:
    """Main-text paragraphs have at most ~120 words (requirement 24, design rule 3)."""
    name = "paragraph_length"
    out, longest = [], 0
    for pos, para in main_paragraphs(ctx):
        plain = detex(para)
        n = word_count(plain)
        longest = max(longest, n)
        if n > PARAGRAPH_MAX_WORDS:
            out.append(bad(name, ctx.where(pos, plain), f"{n} words: {plain[:60]}..."))
    return out or [ok(name, f"longest paragraph {longest} words")]


NUMBER_RE = re.compile(r"(?<![\w.])[-+\u2212]?\d+(?:\.\d+)?(?:\^\{?-?\d+\}?)?%?(?![\w]|[.\-]\w)")


def count_numbers(para: str) -> list[str]:
    """Numbers in a paragraph; an interval or range counts once; names and code are skipped."""
    s = re.sub(
        r"\\(?:cite\w*|ref|eqref|label|texttt|path|url)\*?(?:\[[^\]]*\])*\{[^}]*\}", " ", para
    )
    s = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", s, flags=re.S)
    for model in [
        *MODEL_NAMES,
        r"Gemma\s*~?\s*4",
        r"Dolly-15k",
        r"Qwen3-8B",
        r"DeepSeek-V4-Flash",
        r"\(P\d\)",
    ]:
        s = re.sub(model.replace(r"\s*", r"[\s~]*"), " NAME ", s)
    s = s.replace("{,}", "").replace("$", "").replace("~", " ").replace("\\%", "%")
    s = re.sub(r"\[[^\]]*\d[^\]]*\]", " 0 ", s)  # an interval counts as one number
    s = re.sub(r"[-+]?\d+(?:\.\d+)?%?\s*(?:--|\\to|to)\s*[-+]?\d+(?:\.\d+)?%?", " 0 ", s)
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    return NUMBER_RE.findall(s)


@check(soft=True)
def numbers_per_paragraph(ctx: Ctx) -> list[Result]:
    """Prose paragraphs cite at most 3 numbers; the rest go in tables (req. 7, design rule 2)."""
    name = "numbers_per_paragraph"
    out = []
    for pos, para in main_paragraphs(ctx):
        nums = count_numbers(para)
        if len(nums) > NUMBERS_PER_PARAGRAPH:
            plain = detex(para)
            out.append(
                bad(name, ctx.where(pos, plain), f"{len(nums)} numbers {nums[:8]}: {plain[:50]}...")
            )
    return out or [ok(name, f"every paragraph has <= {NUMBERS_PER_PARAGRAPH} numbers")]


def masked_spans(ctx: Ctx) -> list[tuple[int, int]]:
    r"""Find offsets in tex that hold code, not prose: command boxes, \texttt, \path, \url."""
    spans = [(s, e) for s, e, _ in iter_env(ctx.tex, "cmdbox")]
    for cmd in ("texttt", "path", "url", "urldef"):
        for pos, arg in iter_command(ctx.tex, cmd):
            spans.append((pos, pos + len(cmd) + len(arg) + 3))
    for m in re.finditer(r"\\path\|[^|]*\||\\verb\|[^|]*\|", ctx.tex):
        spans.append(m.span())
    return spans


def dash_allowed(left: str, dash: str, right: str, in_table: bool) -> bool:
    """Whether a dash is one of the allowed patterns listed in checklib (ALLOWED_DASH_NAMES)."""
    lclean = re.sub(r"[\s$]|\\%|\{,\}|\\,", "", left)
    rclean = re.sub(r"^[\s$]+", "", right)
    if dash in ("--", "\u2013") and re.search(r"\d%?$", lclean) and re.match(r"[-+]?\d", rclean):
        return True  # number range
    lword = re.search(r"[\w-]*$", left)
    rword = re.match(r"[\w-]*", right)
    if (lword.group() if lword else "") + dash + (
        rword.group() if rword else ""
    ) in ALLOWED_DASH_NAMES:
        return True
    cell = re.search(r"(?:^|&)\s*\{?$", left) and re.match(r"\}?\s*(?:&|\\\\)", right)
    return bool(dash == "---" and in_table and cell)  # empty table cell


@check()
def dashes(ctx: Ctx) -> list[Result]:
    """Check no en or em dash is prose punctuation (requirement 14; allowed list in checklib)."""
    name = "dashes"
    spans = masked_spans(ctx)
    tab_spans = [(s, e) for env in ("tabular", "tabularx") for s, e, _ in iter_env(ctx.tex, env)]
    out = []
    for m in re.finditer(r"-{2,3}|[\u2013\u2014]", ctx.body):
        pos = ctx.body_start + m.start()
        end = ctx.body_start + m.end()
        if any(s <= pos < e for s, e in spans):
            continue
        left, right = ctx.tex[max(0, pos - 25) : pos], ctx.tex[end : end + 25]
        if dash_allowed(left, m.group(), right, any(s <= pos < e for s, e in tab_spans)):
            continue
        context = (left[-20:] + m.group() + right[:20]).replace("\n", " ")
        out.append(
            bad(name, ctx.where(pos, detex(left) + " " + detex(right)), f"{context.strip()!r}")
        )
    return out or [ok(name, "only number ranges, allowed names and empty cells")]


def in_scope(ctx: Ctx, ln: Line, scope: str | None) -> bool:
    """Whether a line is outside the references and, if a table label is given, in that table."""
    if ln.region == "refs":
        return False
    if scope is None:
        return True
    if scope not in ctx.table_regions and scope in ctx.labels:
        table_region(ctx, scope, *ctx.labels[scope])
    reg = ctx.table_regions.get(scope)
    return reg is not None and reg[0] == ln.page and bool(reg[1].intersects(ln.bbox))


def per_page(hits: Counter[int]) -> str:
    """'p.4 x2, p.5 x8' from a page counter."""
    return ", ".join(f"p.{p} x{n}" for p, n in sorted(hits.items()) if n)


@check(soft=True)
def jargon(ctx: Ctx) -> list[Result]:
    """Check the home-made jargon in JARGON is replaced or defined (requirements 19, 22, 33)."""
    name = "jargon"
    out = []
    for term, scope in JARGON:
        pat = re.compile(term[3:] if term.startswith("re:") else re.escape(term), re.I)
        hits: Counter[int] = Counter()
        for ln in (ln for ln in ctx.lines if in_scope(ctx, ln, scope)):
            hits[ln.page] += len(pat.findall(ln.text))
        if per_page(hits):
            scope_txt = f" in {scope}" if scope else ""
            out.append(bad(name, per_page(hits), f"{term.removeprefix('re:')!r}{scope_txt}"))
    return out or [ok(name, f"none of {len(JARGON)} terms found")]


def is_mono(ln: Line, start: int, end: int) -> bool:
    """Whether every non-space character of ln.text[start:end] is in a monospace font."""
    return all(MONO_FONT.search(ln.fonts[i]) for i in range(start, end) if not ln.text[i].isspace())


@check(soft=True)
def model_names_monospace(ctx: Ctx) -> list[Result]:
    """Check model names are set in monospace in body and captions (requirement 18)."""
    name = "model_names_monospace"
    out = []
    for model in MODEL_NAMES:
        pat = re.compile(model, re.I)
        found = [(ln, m) for ln in ctx.lines if ln.region != "refs" for m in pat.finditer(ln.text)]
        plain = Counter(ln.page for ln, m in found if not is_mono(ln, m.start(), m.end()))
        if plain:
            label = model.replace("\\s*", " ")
            evidence = f"{label}: {plain.total()}/{len(found)} not monospace"
            out.append(bad(name, per_page(plain), evidence))
    return out or [ok(name, "all model names in monospace")]


def first_mention(ctx: Ctx, term: str) -> tuple[int, pymupdf.Rect, Line] | None:
    """Page, rectangle and line of the first mention of a term outside the references."""
    pat = re.compile(rf"(?<![\w-]){re.escape(term)}", re.I)
    for pno in range(1, ctx.doc.page_count + 1):
        for r in ctx.doc[pno - 1].search_for(term):
            on_page = (ln for ln in ctx.lines if ln.page == pno and ln.bbox.intersects(r))
            line = next((ln for ln in on_page if pat.search(ln.text)), None)
            if line is not None and line.region != "refs":
                return pno, r, line
    return None


def has_link(ctx: Ctx, pno: int, r: pymupdf.Rect, line: Line) -> bool:
    """Find a link on the term, after it on the same line, or at the start of the next line."""
    links = [pymupdf.Rect(lk["from"]) for lk in ctx.doc[pno - 1].get_links()]
    on_term = any(lk.intersects(r) for lk in links)
    after = any(lk.y0 < r.y1 and lk.y1 > r.y0 and r.x0 - 1 <= lk.x0 <= r.x1 + 120 for lk in links)
    next_line = r.x1 > line.bbox.x1 - 40 and any(
        r.y1 <= lk.y0 <= r.y1 + 14 and line.bbox.x0 - 2 <= lk.x0 <= line.bbox.x0 + 60
        for lk in links
    )
    return bool(on_term or after or next_line)


@check(soft=True)
def links_first_mention(ctx: Ctx) -> list[Result]:
    """Check named libraries, models and datasets are linked at first mention (requirement 31)."""
    name = "links_first_mention"
    out, linked = [], []
    for term in LINKED_NAMES:
        hit = first_mention(ctx, term)
        if hit is None:
            out.append(Result("INFO", name, "", f"{term!r} not mentioned"))
        elif has_link(ctx, *hit):
            linked.append(term)
        else:
            text = hit[2].text.strip()[:70]
            out.append(bad(name, f"p.{hit[0]}", f"first mention of {term!r} unlinked: {text!r}"))
    return [*out, ok(name, f"linked at first mention: {linked}")]


# --------------------------------------------------------------------------------------------
# Checks: private paths and file names
# --------------------------------------------------------------------------------------------


def private_hits(text: str) -> list[str]:
    """Private strings in one page of text, with some context."""
    hits = []
    for label, pat in PRIVATE_PATTERNS:
        for m in re.finditer(pat, text):
            if label != "user@host" or not re.search(USER_HOST_ALLOWED, m.group()):
                hits.append(f"{label}: {text[max(0, m.start() - 20) : m.end() + 20]!r}")
    for m in re.finditer(IPV4, text):
        if not re.search(IPV4_ALLOWED_CONTEXT, text[max(0, m.start() - 6) : m.start()]):
            hits.append(f"IPv4 address: {m.group()}")
    return hits


@check()
def private_paths(ctx: Ctx) -> list[Result]:
    """Check the PDF text has no private paths, hosts, addresses or user names (req. 12, 32)."""
    name = "private_paths"
    out = []
    for pno in range(1, ctx.doc.page_count + 1):
        text = "\n".join(ln.text for ln in ctx.lines if ln.page == pno)
        out += [bad(name, f"p.{pno}", h) for h in private_hits(text)]
    for idx, (_, _, box) in enumerate(iter_env(ctx.tex, "cmdbox"), start=1):
        for m in re.finditer(r"\b2\d{4}\b", box):
            out.append(bad(name, f"command box {idx}", f"port-like number {m.group()}"))
    return out or [ok(name, "no private paths, hosts or addresses")]


def cmdbox_sources(ctx: Ctx) -> list[tuple[int, str, list[str]]]:
    """(offset, title, source lines) for each command box."""
    out = []
    for m in re.finditer(
        r"\\begin\{cmdbox\}(?:\[([^\]]*)\])?\n(.*?)\\end\{cmdbox\}", ctx.tex, re.S
    ):
        out.append((m.start(), m.group(1) or "", m.group(2).rstrip("\n").split("\n")))
    return out


def collapse(s: str) -> str:
    """Collapse runs of white space."""
    return re.sub(r"\s+", " ", s).strip()


@check()
def file_names_in_text(ctx: Ctx) -> list[Result]:
    """File names appear only in command boxes and one data-availability sentence (req. 23)."""
    name = "file_names_in_text"
    box_lines = {collapse(s) for _, _, lines in cmdbox_sources(ctx) for s in lines}
    box_titles = {collapse(t) for _, t, _ in cmdbox_sources(ctx)}
    text, pages = "", []
    for ln in ctx.lines:
        if ln.region == "refs" or collapse(ln.text) in box_lines | box_titles:
            continue
        piece = ln.text.rstrip()
        sep = "" if piece.endswith(("/", "-")) else " "
        text += piece + sep
        pages += [ln.page] * (len(piece) + len(sep))
    out, availability = [], 0
    for m in re.finditer(r"[^.!?]*(?:\.(?=\w)|[^.!?])*[.!?]", text):
        sent = m.group()
        hit = re.search(FILE_NAME_RE, sent)
        if not hit:
            continue
        page = pages[min(m.start() + hit.start(), len(pages) - 1)]
        if re.search(DATA_AVAILABILITY_CUE, sent) and availability == 0:
            availability += 1
            continue
        out.append(bad(name, f"p.{page}", f"{hit.group()!r} in: {collapse(sent)[:110]!r}"))
    return out or [
        ok(name, f"file names only in command boxes and {availability} availability sentence")
    ]


# --------------------------------------------------------------------------------------------
# Checks: build log and bibliography
# --------------------------------------------------------------------------------------------


@check()
def build_log(ctx: Ctx) -> list[Result]:
    """No undefined references or citations and no overfull box over 2 pt; the build is fresh."""
    name = "build_log"
    if not ctx.log:
        return [bad(name, "main.log", "log not found")]
    out = []
    for m in re.finditer(r"(Citation|Reference) [`']([^']+)' on page (\d+) undefined", ctx.log):
        out.append(bad(name, f"p.{m.group(3)}", f"undefined {m.group(1).lower()} {m.group(2)}"))
    if "There were undefined references" in ctx.log and not out:
        out.append(bad(name, "main.log", "There were undefined references"))
    if "Label(s) may have changed" in ctx.log:
        out.append(bad(name, "main.log", "labels may have changed: run LaTeX again"))
    worst = 0.0
    for m in re.finditer(r"Overfull \\[hv]box \(([\d.]+)pt too \w+\) (.*?lines? [\d-]+)", ctx.log):
        pt = float(m.group(1))
        worst = max(worst, pt)
        if pt > OVERFULL_LIMIT_PT:
            out.append(bad(name, m.group(2), f"overfull box {pt:.1f} pt"))
    blg = ctx.tex_path.with_suffix(".blg")
    if blg.exists():
        for m in re.finditer(
            r"Warning--I didn't find a database entry for \"([^\"]+)\"", blg.read_text("utf-8")
        ):
            out.append(bad(name, "main.blg", f"no bib entry {m.group(1)}"))
    tex_mtime = ctx.tex_path.stat().st_mtime
    if ctx.pdf_path.stat().st_mtime + 1 < tex_mtime:
        out.append(
            Result(
                "WARN",
                name,
                "main.pdf",
                "PDF is older than main.tex: rebuild before trusting results",
            )
        )
    return out or [ok(name, f"no undefined refs/citations; largest overfull box {worst:.1f} pt")]


@check()
def citations_vs_bib(ctx: Ctx) -> list[Result]:
    r"""Check every \cite key is in refs.bib and every bib entry is cited."""
    name = "citations_vs_bib"
    bib_files = [a for _, a in iter_command(ctx.body, "bibliography")]
    keys_bib: set[str] = set()
    for b in ",".join(bib_files).split(","):
        path = ctx.tex_path.parent / (b.strip() + ".bib")
        if path.exists():
            keys_bib |= set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", path.read_text("utf-8")))
    cited: set[str] = set()
    for m in re.finditer(r"\\(?:no)?cite\w*\*?(?:\[[^\]]*\])*\{([^}]*)\}", ctx.body):
        cited |= {k.strip() for k in m.group(1).split(",") if k.strip()}
    out = [bad(name, "refs.bib", f"cited but missing: {k}") for k in sorted(cited - keys_bib)]
    out += [
        bad(name, "refs.bib", f"in refs.bib but never cited: {k}") for k in sorted(keys_bib - cited)
    ]
    return out or [ok(name, f"{len(cited)} keys cited, all in refs.bib, none unused")]


@check()
def pending(ctx: Ctx) -> list[Result]:
    r"""Count \PENDING placeholders per page (information only; design rule 28)."""
    counts = Counter(ln.page for ln in ctx.lines for _ in re.finditer(r"PENDING:", ln.text))
    src = len(re.findall(r"\\PENDING\{", ctx.body))
    pages = per_page(counts) or "none"
    return [Result("INFO", "pending", "", f"{src} \\PENDING in source; in PDF: {pages}")]


# --------------------------------------------------------------------------------------------
# Checks: structure required by the author
# --------------------------------------------------------------------------------------------


def list_spans(ctx: Ctx) -> list[tuple[int, int]]:
    """Offsets of itemize / enumerate / description environments."""
    return [
        (s, e)
        for env in ("itemize", "enumerate", "description")
        for s, e, _ in iter_env(ctx.tex, env)
    ]


@check()
def hypotheses_list(ctx: Ctx) -> list[Result]:
    """Check the P1-P4 predictions are a list, not one paragraph (requirement 20)."""
    name = "hypotheses_list"
    spans = list_spans(ctx)
    out = []
    for p in ("P1", "P2", "P3", "P4"):
        m = re.search(rf"\\item[^\n]*\({p}\)|\({p}\)", ctx.body)
        if not m:
            out.append(bad(name, "", f"({p}) not found"))
            continue
        pos = ctx.body_start + m.start()
        if not any(s <= pos < e for s, e in spans):
            out.append(
                bad(name, ctx.where(pos, ctx.tex[pos : pos + 200]), f"({p}) is not inside a list")
            )
    return out or [ok(name, "P1-P4 are list items")]


@check()
def reward_terms_list(ctx: Ctx) -> list[Result]:
    """Check the reward check terms (numbers ... length) are a list or table (req. 21)."""
    name = "reward_terms_list"
    terms = ("number", "entit", "similarity", "length")
    for env in ("itemize", "enumerate", "description"):
        for _, _, body in iter_env(ctx.tex, env):
            if all(t in body.lower() for t in terms):
                return [ok(name, f"terms are in a {env}")]
    for env in ("table", "table*"):
        for _, _, body in iter_env(ctx.tex, env):
            label = re.search(r"\\label\{([^}]+)\}", body)
            if (
                label
                and re.search(r"reward|check|guard", label.group(1))
                and all(t in body.lower() for t in terms)
            ):
                return [ok(name, f"terms are in table {label.group(1)}")]
    m = re.search(r"\\textbf\{similarity\}|similarity", ctx.body)
    pos = ctx.body_start + (m.start() if m else 0)
    return [
        bad(
            name,
            ctx.where(pos, ctx.tex[pos - 300 : pos]),
            "reward terms are not in a list or table",
        )
    ]


@check()
def environment_table(ctx: Ctx) -> list[Result]:
    """Hardware and software versions are in a table (requirement 11)."""
    name = "environment_table"
    for env in ("table", "table*"):
        for _, _, body in iter_env(ctx.tex, env):
            caps = [c for _, c in iter_command(body, "caption")]
            if caps and re.search(r"(?i)environment|hardware", caps[0]):
                return [ok(name, f"table caption: {detex(caps[0])[:60]}")]
    return [bad(name, "", "no table whose caption names the environment or hardware")]


# --------------------------------------------------------------------------------------------
# Checks: command boxes
# --------------------------------------------------------------------------------------------


def shell_events(raw: str) -> list[tuple[int, str, str]]:
    """(offset, 'use' or 'def', name) for the variables of one shell line.

    A ``source FILE  # sets A, B`` comment declares the variables that the sourced file sets.
    """
    code = re.sub(r"(?:^|\s)#.*$", "", raw)
    events = [(m.start(), "use", m.group(1)) for m in re.finditer(r"\$\{?([A-Za-z_]\w*)", code)]
    assign = r"(?:^|[\s;&|(])(?:export\s+)?([A-Za-z_]\w*)=\S*"
    events += [(m.end(), "def", m.group(1)) for m in re.finditer(assign, code)]
    events += [(m.end(), "def", m.group(1)) for m in re.finditer(r"\bfor\s+(\w+)\s+in\b", code)]
    sets = re.search(r"^\s*(?:source|\.)\s.*#\s*sets\s+(.*)$", raw)
    if sets:
        events += [(len(raw), "def", v) for v in re.findall(r"[A-Za-z_]\w*", sets.group(1))]
    return sorted(events)


@check()
def cmdbox_variables(ctx: Ctx) -> list[Result]:
    """Check every $VARIABLE in a box is defined earlier in this box or an earlier one."""
    name = "cmdbox_variables"
    defined = set(SHELL_BUILTINS)
    out = []
    boxes = cmdbox_sources(ctx)
    for idx, (pos, _, lines) in enumerate(boxes, start=1):
        for i, raw in enumerate(lines):
            for _, kind, var in shell_events(raw):
                if kind == "use" and var not in defined:
                    where = f"box {idx} l.{line_no(ctx.tex, pos) + 1 + i}"
                    out.append(bad(name, where, f"${var} used but not defined: {raw.strip()!r}"))
                defined.add(var)  # a definition, or report an undefined variable only once
    return out or [ok(name, f"{len(boxes)} boxes, every variable defined in the box text")]


@check()
def cmdbox_extract(ctx: Ctx) -> list[Result]:
    """Command boxes copy out of the PDF as typed: same text, straight quotes, no hyphenation."""
    name = "cmdbox_extract"
    out, summary = [], []
    for idx, (_, title, src) in enumerate(cmdbox_sources(ctx), start=1):
        t_idx = next(
            (i for i, ln in enumerate(ctx.lines) if collapse(ln.text) == collapse(title)), None
        )
        if t_idx is None:
            out.append(bad(name, f"box {idx}", f"title {title!r} not found in the PDF"))
            continue
        got = ctx.lines[t_idx + 1 : t_idx + 1 + len(src)]
        page = ctx.lines[t_idx].page
        bad_lines = 0
        for s, g in zip(src, got, strict=False):
            if collapse(s) != collapse(g.text):
                bad_lines += 1
                out.append(
                    bad(name, f"p.{g.page} box {idx}", f"want {s.strip()!r} got {g.text.strip()!r}")
                )
            if re.search(r"[\u2018\u2019\u201c\u201d\u2013\u2014\u2212]", g.text):
                out.append(
                    bad(name, f"p.{g.page} box {idx}", f"curly quote or dash: {g.text.strip()!r}")
                )
            if g.text.rstrip().endswith("-") and not s.rstrip().endswith("-"):
                out.append(
                    bad(name, f"p.{g.page} box {idx}", f"hyphenated line: {g.text.strip()!r}")
                )
        if len(got) < len(src):
            out.append(
                bad(name, f"p.{page} box {idx}", f"{len(src)} source lines, {len(got)} found")
            )
        summary.append(f"box {idx} p.{page} {len(src) - bad_lines}/{len(src)} lines")
    return out or [ok(name, ", ".join(summary))]


@check(soft=True)
def cmdbox_line_length(ctx: Ctx) -> list[Result]:
    """Command-box source lines fit a column box (<= 48 characters, design rule 30)."""
    name = "cmdbox_line_length"
    out = []
    for idx, (pos, _, src) in enumerate(cmdbox_sources(ctx), start=1):
        for i, s in enumerate(src):
            if len(s) > CMDBOX_MAX_CHARS:
                out.append(
                    bad(
                        name,
                        f"box {idx} l.{line_no(ctx.tex, pos) + 1 + i}",
                        f"{len(s)} chars: {s.strip()!r}",
                    )
                )
    return out or [ok(name, f"all lines <= {CMDBOX_MAX_CHARS} characters")]


@check()
def mono_hyphenation(ctx: Ctx) -> list[Result]:
    """No monospace text (code, paths) is hyphenated at a line end (design rule 33)."""
    name = "mono_hyphenation"
    out = []
    for ln in ctx.lines:
        t = ln.text.rstrip()
        if (
            t.endswith("-")
            and MONO_FONT.search(ln.fonts[len(t) - 1])
            and not re.search(r"\s--?$", t)
        ):
            out.append(bad(name, f"p.{ln.page}", f"line ends in a monospace hyphen: {t[-50:]!r}"))
    return out or [ok(name, "no hyphenated monospace text")]
