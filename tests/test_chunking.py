from pathlib import Path

import config
from docparse import Block, fixed_chunks, parse_document, parse_markdown, structure_chunks, table_to_text

D = config.DOCS_DIR


def test_heading_path_attached_to_every_chunk():
    chunks = structure_chunks(parse_document(D / "hr_travel_policy.md"))
    assert chunks and all(c.heading_path.startswith("Travel and Expense Policy > ") for c in chunks)
    assert "Travel and Expense Policy > Meals" in {c.heading_path for c in chunks}


def test_sections_are_never_merged():
    chunks = structure_chunks(parse_markdown("# T\n\n## A\n\nfoo.\n\n## B\n\nbar.\n"))
    assert [(c.heading_path, c.text) for c in chunks] == [("T > A", "foo."), ("T > B", "bar.")]


def test_nested_heading_path():
    chunks = structure_chunks(parse_markdown("# Policy\n\n## Travel\n\n### Meals\n\nx.\n\n## Lodging\n\ny.\n"))
    assert [c.heading_path for c in chunks] == ["Policy > Travel > Meals", "Policy > Lodging"]


def test_table_is_one_intact_chunk():
    chunks = structure_chunks(parse_document(D / "hr_travel_policy.md"))
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 1 and tables[0].text.count("\n") == 2          # header + 2 rows
    assert "High-cost cities" in tables[0].text and "$320" in tables[0].text


def test_oversized_table_splits_by_rows_and_repeats_header():
    rows = [["Name", "Value"]] + [[f"row{i}", "x" * 40] for i in range(60)]
    chunks = [c for c in structure_chunks([Block("heading", "T", 1), Block("table", rows=rows)], max_table_chars=600)
              if c.kind == "table"]
    assert len(chunks) > 1
    assert all(c.text.startswith("| Name | Value |") for c in chunks)
    got = [ln for c in chunks for ln in c.text.split("\n")[1:]]
    assert got == [table_to_text([r]) for r in rows[1:]]                   # no row lost, none duplicated


def test_abbreviation_does_not_split_sentence():
    text = "Outside counsel may settle Hartwell v. Orbit Systems for up to $2.5 million. Another sentence."
    chunks = structure_chunks([Block("heading", "T", 1), Block("para", text)], max_chars=60)
    assert any("Hartwell v. Orbit Systems" in c.text for c in chunks)


def test_docx_and_pdf_yield_same_structure():
    for name, path in (("docx", "legal_contract_approval.docx"), ("pdf", "fin_q3_revenue_report.pdf")):
        chunks = structure_chunks(parse_document(D / path))
        assert any(c.kind == "table" for c in chunks), name
        assert all(" > " in c.heading_path for c in chunks), name


def test_fixed_chunker_ignores_structure():
    chunks = fixed_chunks(parse_document(D / "hr_travel_policy.md"), size=200, overlap=0)
    assert all(c.heading_path == "" for c in chunks)
    assert not any("| City tier | Meals per day | Lodging per night |" in c.text and "$320" in c.text for c in chunks)
