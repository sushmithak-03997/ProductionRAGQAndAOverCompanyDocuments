"""Parsing (PDF / DOCX / Markdown / TXT -> structural blocks) and chunking.

Parsers all emit the same thing: a list of Blocks (heading | para | table). The chunker then works on
structure, never on raw character windows, so headings, sections and tables stay intact.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from config import FIXED_CHUNK_CHARS, FIXED_OVERLAP, MAX_CHUNK_CHARS, MAX_TABLE_CHARS


@dataclass
class Block:
    kind: str                    # heading | para | table
    text: str = ""
    level: int = 0               # heading level (1 = title)
    rows: list = field(default_factory=list)   # table rows (first row = header)


@dataclass
class RawChunk:
    heading_path: str
    text: str
    kind: str                    # text | table


# --------------------------------------------------------------------------- parsers
def parse_markdown(text: str) -> list[Block]:
    if text.startswith("---"):                       # drop YAML front matter
        parts = text.split("---", 2)
        text = parts[2] if len(parts) == 3 else text
    blocks, para, lines, i = [], [], text.splitlines(), 0

    def flush():
        if para:
            blocks.append(Block("para", "\n".join(para).strip()))
            para.clear()

    while i < len(lines):
        line = lines[i]
        m = re.match(r"^(#{1,6})\s+(.*\S)\s*$", line)
        if m:
            flush()
            blocks.append(Block("heading", m.group(2).strip(), level=len(m.group(1))))
            i += 1
        elif line.lstrip().startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            blocks.append(Block("table", rows=rows))
        elif not line.strip():
            flush()
            i += 1
        else:
            para.append(line.rstrip())
            i += 1
    flush()
    return blocks


def parse_txt(text: str) -> list[Block]:
    """Plain text: blank-line separated paragraphs; short ALL-CAPS or 'Title:' lines are headings."""
    blocks = []
    for raw in re.split(r"\n\s*\n", text):
        raw = raw.strip()
        if not raw:
            continue
        if "\n" not in raw and len(raw) < 80 and (raw.isupper() or raw.endswith(":")):
            blocks.append(Block("heading", raw.rstrip(":").title(), level=2))
        else:
            blocks.append(Block("para", raw))
    return blocks


def parse_docx(path: Path) -> list[Block]:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc, blocks = Document(str(path)), []
    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            p = Paragraph(child, doc)
            text, style = p.text.strip(), (p.style.name if p.style is not None else "")
            if not text:
                continue
            if style == "Title":
                blocks.append(Block("heading", text, level=1))
            elif style.startswith("Heading"):
                digits = re.findall(r"\d+", style)
                blocks.append(Block("heading", text, level=int(digits[0]) if digits else 2))
            elif "List" in style:
                blocks.append(Block("para", f"- {text}"))
            else:
                blocks.append(Block("para", text))
        elif child.tag.endswith("}tbl"):
            t = Table(child, doc)
            rows = [[c.text.strip() for c in r.cells] for r in t.rows]
            blocks.append(Block("table", rows=rows))
    return blocks


def parse_pdf(path: Path) -> list[Block]:
    """Headings are detected from font size relative to the body text; tables via PyMuPDF find_tables()."""
    import pymupdf

    doc = pymupdf.open(str(path))
    size_chars = Counter()
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                for sp in ln["spans"]:
                    size_chars[round(sp["size"], 1)] += len(sp["text"].strip())
    body = size_chars.most_common(1)[0][0] if size_chars else 10.0
    heading_sizes = sorted({s for s in size_chars if s >= body * 1.15}, reverse=True)
    level_of = {s: i + 1 for i, s in enumerate(heading_sizes)}

    items = []   # (page, y, Block)
    for pno, page in enumerate(doc):
        tables = page.find_tables().tables
        tboxes = [pymupdf.Rect(t.bbox) for t in tables]
        for t in tables:
            rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in t.extract()]
            items.append((pno, t.bbox[1], Block("table", rows=rows)))
        for b in page.get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            r = pymupdf.Rect(b["bbox"])
            if any(r.intersects(tb) and (r & tb).get_area() > 0.5 * r.get_area() for tb in tboxes):
                continue
            lines = [(" ".join(sp["text"] for sp in ln["spans"]).strip(),
                      round(max(sp["size"] for sp in ln["spans"]), 1)) for ln in b["lines"] if ln["spans"]]
            lines = [(t, s) for t, s in lines if t]
            if not lines:
                continue
            if all(s in level_of for _, s in lines):
                items.append((pno, b["bbox"][1], Block("heading", " ".join(t for t, _ in lines),
                                                       level=level_of[lines[0][1]])))
            else:
                items.append((pno, b["bbox"][1], Block("para", " ".join(t for t, _ in lines))))
    items.sort(key=lambda x: (x[0], x[1]))
    return [b for _, _, b in items]


def parse_document(path: Path) -> list[Block]:
    ext = path.suffix.lower()
    if ext in (".md", ".markdown"):
        return parse_markdown(path.read_text(encoding="utf-8", errors="replace"))
    if ext == ".txt":
        return parse_txt(path.read_text(encoding="utf-8", errors="replace"))
    if ext == ".docx":
        return parse_docx(path)
    if ext == ".pdf":
        return parse_pdf(path)
    raise ValueError(f"unsupported file type: {path.suffix}")


SUPPORTED = {".md", ".markdown", ".txt", ".docx", ".pdf"}


# --------------------------------------------------------------------------- chunkers
def table_to_text(rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def _split_sentences(text: str) -> list[str]:
    from rag_pipeline import split_sentences     # local import: rag_pipeline imports this module
    return split_sentences(text)


def structure_chunks(blocks: list[Block], max_chars: int = MAX_CHUNK_CHARS,
                     max_table_chars: int = MAX_TABLE_CHARS) -> list[RawChunk]:
    """Chunk by document structure.

    * a heading path such as 'Travel Policy > Meals' is attached to every chunk
    * a new heading always closes the current chunk (sections are never merged)
    * a table is one chunk; if oversized it is split by rows with the header row repeated
    """
    stack: list[tuple[int, str]] = []
    out: list[RawChunk] = []
    buf: list[str] = []

    def path() -> str:
        return " > ".join(t for _, t in stack)

    def flush():
        if buf:
            out.append(RawChunk(path(), "\n\n".join(buf), "text"))
            buf.clear()

    for b in blocks:
        if b.kind == "heading":
            flush()
            while stack and stack[-1][0] >= b.level:
                stack.pop()
            stack.append((b.level, b.text))
        elif b.kind == "table":
            flush()
            rows = [r for r in b.rows if any(r)]
            if not rows:
                continue
            header, body, cur = rows[0], rows[1:], []
            size = len(table_to_text([header]))
            for r in body:
                rsize = len(table_to_text([r]))
                if cur and size + rsize > max_table_chars:
                    out.append(RawChunk(path(), table_to_text([header] + cur), "table"))
                    cur, size = [], len(table_to_text([header]))
                cur.append(r)
                size += rsize
            out.append(RawChunk(path(), table_to_text([header] + cur), "table"))
        else:
            pieces = [b.text] if len(b.text) <= max_chars else _split_sentences(b.text)
            for piece in pieces:
                if buf and sum(len(x) for x in buf) + len(piece) > max_chars:
                    flush()
                buf.append(piece)
    flush()
    return out


def fixed_chunks(blocks: list[Block], size: int = FIXED_CHUNK_CHARS, overlap: int = FIXED_OVERLAP) -> list[RawChunk]:
    """Baseline: flatten the document and cut it into fixed character windows (structure is ignored)."""
    parts = []
    for b in blocks:
        parts.append(table_to_text(b.rows) if b.kind == "table" else b.text)
    flat = "\n".join(parts)
    out, i = [], 0
    while i < len(flat):
        out.append(RawChunk("", flat[i:i + size], "text"))
        i += size - overlap
    return out


def chunk_blocks(blocks: list[Block], strategy: str, **kw) -> list[RawChunk]:
    if strategy == "fixed":
        return fixed_chunks(blocks, **kw)
    return structure_chunks(blocks, **kw)
