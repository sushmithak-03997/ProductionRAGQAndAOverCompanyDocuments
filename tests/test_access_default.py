"""Default-deny: a document with no declared access rules is never public."""
import config
from rag_pipeline import ingest, load_chunks, resolve_access, Retriever


def test_missing_entry_is_admin_only():
    a = resolve_access(None)
    assert a["allowed_roles"] == ["admin"] and a["sensitivity"] == "restricted" and not a["declared"]


def test_empty_or_malformed_rules_are_admin_only():
    for entry in ({}, {"allowed_roles": []}, {"allowed_roles": None}, {"allowed_roles": 42},
                  {"allowed_roles": ["not_a_role"]}, "garbage", ["intern"]):
        assert resolve_access(entry)["allowed_roles"] == ["admin"], entry


def test_unknown_roles_are_dropped_but_valid_ones_kept():
    assert resolve_access({"allowed_roles": ["finance", "ceo-of-everything"]})["allowed_roles"] == ["finance"]
    assert resolve_access({"allowed_roles": "intern"})["allowed_roles"] == ["intern"]


def test_undeclared_document_in_corpus_is_admin_only(retriever):
    chunks = [c for c in retriever.chunks.values() if c.doc_id == "undeclared_board_notes"]
    assert chunks and all(c.allowed_roles == ["admin"] for c in chunks)
    for role in config.ROLES:
        hits = retriever.search("board acquisition Nimbus Labs", role).hits
        ids = {h["doc_id"] for h in hits}
        assert ("undeclared_board_notes" in ids) == (role == "admin"), role


def test_unreadable_manifest_falls_back_to_default_deny(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\n## S\n\nSecret text about zebras.\n")
    (tmp_path / "_access.yaml").write_text("{{{ not yaml")
    assert all(c.allowed_roles == ["admin"] for c in load_chunks(tmp_path))


def test_unknown_role_sees_nothing(retriever):
    assert retriever.search("meal limit", "hacker").hits == []
    assert retriever.search("meal limit", "").hits == []
