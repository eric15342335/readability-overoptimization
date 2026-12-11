# mypy: disallow-untyped-calls=False
"""Report checks on layout: pages, tables and figures (registered in checklib.CHECKS)."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from checklib import (
    AFFILIATION,
    BLANK_AREA_LIMIT,
    FIG_FONT_MAX,
    FIG_FONT_MIN,
    FIG_WIDTH_TOL,
    FIG_WIDTHS,
    MAIN_TEXT_LAST_PAGE,
    PROSE_TABLES,
    SANS_FONT,
    SERIF_FONT,
    STUDENT_ID,
    TABLE_MIN_FONT,
    Ctx,
    Result,
    bad,
    brace_arg,
    check,
    is_heading,
    iter_command,
    iter_env,
    line_no,
    ok,
)

# --------------------------------------------------------------------------------------------
# Checks: layout
# --------------------------------------------------------------------------------------------


@check()
def page_limit(ctx: Ctx) -> list[Result]:
    """Check the main text ends on page 6: References heading on page 6 or earlier."""
    name = "page_limit"
    heads = [
        f"{ln.text.strip()} (p.{ln.page})"
        for ln in ctx.lines
        if is_heading(ln) and ln.region == "main"
    ]
    refs = ctx.refs_page
    if refs is None:
        return [bad(name, "", "no 'References' heading found")]
    if refs > MAIN_TEXT_LAST_PAGE:
        return [bad(name, f"p.{refs}", f"References start on page {refs}; headings: {heads}")]
    last = heads[-1] if heads else "none found"
    return [ok(name, f"References on p.{refs} of {ctx.doc.page_count}; last section {last}")]


@check()
def page_numbers(ctx: Ctx) -> list[Result]:
    """Every page shows its page number in the top or bottom margin (requirement 30)."""
    name = "page_numbers"
    missing = []
    for pno in range(1, ctx.doc.page_count + 1):
        h = ctx.doc[pno - 1].rect.height
        found = any(
            ln.page == pno
            and ln.text.strip() == str(pno)
            and (ln.bbox.y0 > 0.92 * h or ln.bbox.y1 < 0.08 * h)
            for ln in ctx.lines
        )
        if not found:
            missing.append(pno)
    if missing:
        return [
            bad(name, f"p.{','.join(map(str, missing))}", f"no page number on {len(missing)} pages")
        ]
    return [ok(name, f"all {ctx.doc.page_count} pages numbered")]


def content_rects(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Rectangles of everything drawn on a page: text, images and vector paths."""
    rects = [pymupdf.Rect(b["bbox"]) for b in page.get_text("dict")["blocks"]]
    rects += [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()]
    rects += [pymupdf.Rect(d["rect"]) for d in page.get_drawings()]
    rects += [pymupdf.Rect(r) for _, r in page.get_bboxlog()]
    page_area = page.rect.width * page.rect.height
    return [
        r for r in rects if (r.width > 0 or r.height > 0) and r.width * r.height < 0.5 * page_area
    ]


Gap = tuple[float, float]


def column_gaps(rects: list[pymupdf.Rect], x0: float, x1: float, frame: pymupdf.Rect) -> list[Gap]:
    """Vertical gaps over 20 pt between drawn things in one column of the text frame."""
    spans = sorted(
        (max(r.y0, frame.y0), min(r.y1, frame.y1)) for r in rects if r.x1 > x0 and r.x0 < x1
    )
    cur, gaps = frame.y0, []
    for y0, y1 in spans:
        if y0 > cur:
            gaps.append((cur, y0))
        cur = max(cur, y1)
    gaps.append((cur, frame.y1))
    return [g for g in gaps if g[1] - g[0] > 20]


def largest_blank(left: list[Gap], right: list[Gap], colw: float) -> tuple[float, str]:
    """Largest blank area: one column gap, or two gaps side by side that overlap in height."""
    cands = [
        ((g[1] - g[0]) * colw, f"{c} column y={g[0]:.0f}-{g[1]:.0f}")
        for c, gs in (("L", left), ("R", right))
        for g in gs
    ]
    cands += [
        (
            ((lg[1] - lg[0]) + (rg[1] - rg[0])) * colw,
            f"both columns y={max(lg[0], rg[0]):.0f}-{min(lg[1], rg[1]):.0f}",
        )
        for lg in left
        for rg in right
        if min(lg[1], rg[1]) > max(lg[0], rg[0])
    ]
    return max(cands, default=(0.0, ""))


def text_frame(ctx: Ctx) -> pymupdf.Rect:
    """Bounding box of all text in the document except the page numbers."""
    body = [ln.bbox for ln in ctx.lines if not re.fullmatch(r"\d+", ln.text.strip())]
    return pymupdf.Rect(
        min(r.x0 for r in body),
        min(r.y0 for r in body),
        max(r.x1 for r in body),
        max(r.y1 for r in body),
    )


def page_blank(ctx: Ctx, pno: int, frame: pymupdf.Rect) -> tuple[float, str]:
    """Largest blank region of a page as a fraction of the text frame, and where it is."""
    rects = [
        r for r in content_rects(ctx.doc[pno - 1]) if frame.y0 - 2 < r.y1 and r.y0 < frame.y1 + 2
    ]
    mid = (frame.x0 + frame.x1) / 2
    area, desc = largest_blank(
        column_gaps(rects, frame.x0, mid - 5, frame),
        column_gaps(rects, mid + 5, frame.x1, frame),
        frame.width / 2,
    )
    return area / (frame.width * frame.height), desc


@check()
def blank_area(ctx: Ctx) -> list[Result]:
    """Check no blank region exceeds 25% of the text area on any page but the last."""
    name = "blank_area"
    frame = text_frame(ctx)
    blanks = {pno: page_blank(ctx, pno, frame) for pno in range(1, ctx.doc.page_count)}
    out = [
        bad(name, f"p.{pno}", f"blank {frac:.0%} of text area ({desc})")
        for pno, (frac, desc) in blanks.items()
        if frac > BLANK_AREA_LIMIT
    ]
    worst = max((frac for frac, _ in blanks.values()), default=0.0)
    return out or [
        ok(name, f"largest blank region {worst:.0%} of text area (limit {BLANK_AREA_LIMIT:.0%})")
    ]


@check()
def author_block(ctx: Ctx) -> list[Result]:
    """Check the author block has the student ID and affiliation (requirements 2, 29)."""
    name = "author_block"
    authors = [a for _, a in iter_command(ctx.tex, "author")]
    block = authors[0] if authors else ""
    page1 = " ".join(ln.text for ln in ctx.lines if ln.page == 1)
    out = []
    for needle in (STUDENT_ID, AFFILIATION):
        if needle not in block:
            out.append(bad(name, "\\author", f"'{needle}' missing from the author block"))
        elif needle not in page1:
            out.append(bad(name, "p.1", f"'{needle}' not in the page-1 PDF text"))
    return out or [ok(name, f"author block has {STUDENT_ID} and {AFFILIATION}")]


@check(soft=True)
def teaser_on_page1(ctx: Ctx) -> list[Result]:
    """Page 1 shows a result float (design rule 1)."""
    name = "teaser_on_page1"
    caps = [
        ln.text.strip()[:9]
        for ln in ctx.lines
        if ln.page == 1 and re.match(r"^(Figure|Table) \d+:", ln.text)
    ]
    return (
        [ok(name, f"page 1 has {caps}")]
        if caps
        else [bad(name, "p.1", "no figure or table on page 1")]
    )


@check(soft=True)
def float_near_mention(ctx: Ctx) -> list[Result]:
    """Each main-text float is on the page of its first mention or the next (design rule 5)."""
    name = "float_near_mention"
    refs = ctx.refs_page or MAIN_TEXT_LAST_PAGE
    out = []
    for label, (num, fpage) in sorted(ctx.labels.items(), key=lambda kv: kv[1][1]):
        kind = (
            "Figure" if label.startswith("fig:") else "Table" if label.startswith("tab:") else None
        )
        if kind is None or fpage > refs or fpage == 1:
            continue  # appendix floats, and the page-1 teaser (design rule 1)
        pat = re.compile(rf"\b{kind}\s+{re.escape(num)}(?![\d:])")
        first = next(
            (ln.page for ln in ctx.lines if ln.region != "refs" and pat.search(ln.text)), None
        )
        if first is None:
            out.append(bad(name, f"p.{fpage}", f"{kind} {num} is never mentioned in the text"))
        elif fpage - first not in (0, 1):
            out.append(
                bad(name, f"p.{fpage}", f"{kind} {num} on p.{fpage}, first mentioned on p.{first}")
            )
    return out or [ok(name, "every main-text float is on its first-mention page or the next")]


# --------------------------------------------------------------------------------------------
# Checks: tables
# --------------------------------------------------------------------------------------------


@dataclass
class SourceTable:
    """A table environment in the source."""

    label: str
    pos: int
    spec: str
    rows: int


def source_tables(ctx: Ctx) -> list[SourceTable]:
    r"""List every table / table* with its label, column spec and number of \\ rows."""
    out = []
    for env in ("table", "table*"):
        for start, _, body in iter_env(ctx.tex, env):
            label = re.search(r"\\label\{([^}]+)\}", body)
            tab = re.search(r"\\begin\{(tabularx?)\}", body)
            if not label or not tab:
                continue
            spec, after = brace_arg(body, tab.end())
            if tab.group(1) == "tabularx":
                spec, after = brace_arg(body, after)
            inner = body[tab.end() : body.find(f"\\end{{{tab.group(1)}}}")]
            rows = len(re.findall(r"\\\\(?!\w)", inner))
            out.append(SourceTable(label.group(1), start, spec, rows))
    return out


def rules_on(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Thin horizontal rules (booktabs) on a page."""
    out = []
    for d in page.get_drawings():
        r = pymupdf.Rect(d["rect"])
        if r.height < 1.5 and r.width > 20:
            out.append(r)
    return out


def caption_floor(ctx: Ctx, pno: int, cap: pymupdf.Rect) -> float:
    """Bottom of the nearest caption above a caption on the same page and columns (0 if none)."""
    above = [
        ln.bbox.y1
        for ln in ctx.lines
        if ln.page == pno
        and re.match(r"^(Table|Figure) \d+:", ln.text)
        and ln.bbox.y1 < cap.y0
        and ln.bbox.x1 > cap.x0
        and ln.bbox.x0 < cap.x1
    ]
    return max(above, default=0.0)


def table_region(ctx: Ctx, label: str, num: str, pno: int) -> pymupdf.Rect | None:
    """Area between a table's top and bottom rule, found above its caption."""
    cap_re = re.compile(rf"^Table {re.escape(num)}:")
    cap = next((ln.bbox for ln in ctx.lines if ln.page == pno and cap_re.match(ln.text)), None)
    if cap is None:
        return None
    floor = caption_floor(ctx, pno, cap)
    rules = [
        r
        for r in rules_on(ctx.doc[pno - 1])
        if floor < r.y0 < cap.y0 and r.x1 > cap.x0 and r.x0 < cap.x1
    ]
    if not rules:
        return None
    bottom = max(rules, key=lambda r: r.y0)
    same = [r for r in rules if abs(r.x0 - bottom.x0) < 1.5 and abs(r.x1 - bottom.x1) < 1.5]
    topr = min(same, key=lambda r: r.y0)
    region = pymupdf.Rect(bottom.x0 - 1, topr.y1, bottom.x1 + 1, bottom.y0)
    ctx.table_regions[label] = (pno, region)
    return region


def baselines(ctx: Ctx, pno: int, region: pymupdf.Rect) -> tuple[int, list[float]]:
    """Count text baselines in a region and collect the font sizes of its characters."""
    ys, sizes = [], []
    for ln in ctx.lines:
        if ln.page == pno and region.contains(
            pymupdf.Point((ln.bbox.x0 + ln.bbox.x1) / 2, (ln.bbox.y0 + ln.bbox.y1) / 2)
        ):
            body_sizes = [s for s in ln.sizes if s >= 6.9]
            if not body_sizes:
                continue  # a line of sub- or superscripts only
            ys.append(ln.bbox.y1)
            sizes += [s for s, ch in zip(ln.sizes, ln.text, strict=True) if not ch.isspace()]
    ys.sort()
    count = 0
    last = -99.0
    for y in ys:
        if y - last > 3.0:
            count += 1
        last = y
    return count, sizes


def table_problems(ctx: Ctx, st: SourceTable) -> tuple[str, list[str]]:
    """Summary and problems of one table: wrapped rows, small font, wrapping column types."""
    if st.label not in ctx.labels:
        return "", [f"{st.label}: not in main.aux (rebuild?)"]
    num, pno = ctx.labels[st.label]
    region = table_region(ctx, st.label, num, pno)
    if region is None:
        return "", [f"Table {num} ({st.label}) on p.{pno}: rules not found"]
    lines, sizes = baselines(ctx, pno, region)
    body = Counter(round(s, 1) for s in sizes if s >= 6.9)
    main_size = body.most_common(1)[0][0] if body else TABLE_MIN_FONT
    prose = st.label in PROSE_TABLES
    problems = []
    if main_size < TABLE_MIN_FONT:
        problems.append(f"Table {num} p.{pno}: body font {main_size} pt < 8 pt")
    if lines != st.rows and not prose:
        problems.append(
            f"Table {num} p.{pno} ({st.label}): {st.rows} source rows render as {lines} lines"
        )
    if not prose and re.search(r"[pmX]\{|X", st.spec):
        problems.append(f"Table {num} p.{pno}: wrapping column type in spec {st.spec!r}")
    return f"T{num} p.{pno} {st.rows}/{lines}{' prose' if prose else ''}", problems


@check()
def tables_no_wrap(ctx: Ctx) -> list[Result]:
    """Check no table row wraps: baselines between the rules equal the source rows (req. 4)."""
    name = "tables_no_wrap"
    out, summary = [], []
    for st in source_tables(ctx):
        line, problems = table_problems(ctx, st)
        summary.append(line)
        out += [bad(name, f"l.{line_no(ctx.tex, st.pos)}", p) for p in problems]
    return out or [ok(name, "source rows / rendered lines: " + ", ".join(summary))]


@check()
def tables_booktabs(ctx: Ctx) -> list[Result]:
    """Tables use booktabs only and are not scaled (design rules 23 and 25)."""
    name = "tables_booktabs"
    out = []
    for m in re.finditer(r"\\hline|\\resizebox|\\scalebox", ctx.body):
        pos = ctx.body_start + m.start()
        out.append(bad(name, f"l.{line_no(ctx.tex, pos)}", m.group()))
    for st in source_tables(ctx):
        if "|" in st.spec:
            out.append(
                bad(
                    name,
                    f"l.{line_no(ctx.tex, st.pos)}",
                    f"{st.label}: vertical rule in {st.spec!r}",
                )
            )
    return out or [ok(name, "no \\hline, |, \\resizebox or \\scalebox")]


# --------------------------------------------------------------------------------------------
# Checks: figures and fonts
# --------------------------------------------------------------------------------------------


def figure_text(page: pymupdf.Page) -> tuple[Counter[float], set[str]]:
    """Character counts per font size, and the font names, of a figure page (scripts skipped)."""
    sizes: Counter[float] = Counter()
    fonts: set[str] = set()
    spans = [
        sp
        for b in page.get_text("dict")["blocks"]
        for ln in b.get("lines", [])
        for sp in ln["spans"]
    ]
    for prev, sp in zip([None, *spans], spans, strict=False):
        # A subscript or superscript (mathtext draws it at 0.7 of its base) is not body text.
        script = (
            prev is not None and len(sp["text"].strip()) <= 2 and sp["size"] < 0.8 * prev["size"]
        )
        if sp["text"].strip() and not script:
            sizes[round(sp["size"], 2)] += len(sp["text"].strip())
            fonts.add(sp["font"])
    return sizes, fonts


def figure_problems(path: Path, opts: str) -> tuple[str, list[str]]:
    """Summary and problems of one figure PDF: sizes, faces, embedding, MediaBox width."""
    fdoc = pymupdf.open(path)
    page = fdoc[0]
    sizes, fonts = figure_text(page)
    lo, hi = min(sizes, default=0.0), max(sizes, default=0.0)
    problems = []
    if sizes and (lo < FIG_FONT_MIN - 0.01 or hi > FIG_FONT_MAX + 0.01):
        problems.append(f"font sizes {lo}-{hi} pt outside {FIG_FONT_MIN}-{FIG_FONT_MAX}")
    problems += [
        f"font {f} is not a known sans-serif face"
        for f in fonts
        if SERIF_FONT.search(f) or not SANS_FONT.search(f)
    ]
    for f in fdoc.get_page_fonts(0, full=True):
        if f[2] == "Type3" or f[1] == "n/a":
            problems.append(f"font {f[3]} is {'Type 3' if f[2] == 'Type3' else 'not embedded'}")
    width = next((w for key, w in FIG_WIDTHS.items() if f"width=\\{key}" in opts), None)
    if width is not None and abs(page.rect.width - width) > FIG_WIDTH_TOL:
        problems.append(f"MediaBox width {page.rect.width:.1f} pt, target {width:.0f}")
    return f"{path.stem} {lo}-{hi} pt {sorted(fonts)} w={page.rect.width:.0f}", problems


@check()
def figure_fonts(ctx: Ctx) -> list[Result]:
    """Check figure text is sans-serif, 6.5-9 pt, embedded, at printed width (rules 8, 9, 14)."""
    name = "figure_fonts"
    out, summary = [], []
    figdir = ctx.tex_path.parent / "figures"
    for m in re.finditer(r"\\includegraphics\[([^\]]*)\]\{([^}]+)\}", ctx.body):
        opts, fname = m.group(1), m.group(2)
        path = figdir / fname if (figdir / fname).exists() else ctx.tex_path.parent / fname
        if not path.exists():
            out.append(bad(name, fname, "figure file not found"))
            continue
        line, problems = figure_problems(path, opts)
        summary.append(line)
        out += [bad(name, fname, p) for p in problems]
    return out or [ok(name, "; ".join(summary))]


@check()
def pdf_fonts_embedded(ctx: Ctx) -> list[Result]:
    """main.pdf embeds every font and has no Type 3 fonts."""
    name = "pdf_fonts_embedded"
    out = []
    seen = set()
    for pno in range(ctx.doc.page_count):
        for f in ctx.doc.get_page_fonts(pno, full=True):
            key = (f[3], f[2], f[1])
            if key in seen:
                continue
            seen.add(key)
            if f[2] == "Type3":
                out.append(bad(name, f"p.{pno + 1}", f"Type 3 font {f[3]}"))
            if f[1] == "n/a":
                out.append(bad(name, f"p.{pno + 1}", f"font {f[3]} not embedded"))
    return out or [ok(name, f"{len(seen)} fonts, all embedded, no Type 3")]
