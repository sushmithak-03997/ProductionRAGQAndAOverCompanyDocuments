import json

import config
from qa_engine import QAEngine
from rag_pipeline import split_sentences

KEYS = {"question", "user_role", "answer", "citations", "grounded", "trace_id"}


def test_grounded_answer_shape_and_citations(engine):
    out = engine.ask("What is the daily meal limit when travelling?", "employee")
    assert set(out) == KEYS and out["grounded"] is True and out["trace_id"].startswith("tr_")
    assert "$75" in out["answer"] and "[1]" in out["answer"]
    c = out["citations"][0]
    assert set(c) == {"ref", "doc_id", "title", "chunk_id", "excerpt"}
    assert c["doc_id"] == "hr_travel_policy" and c["chunk_id"] in engine.retriever.chunks


def test_same_question_differs_by_role(engine):
    fin = engine.ask("What was Q3 revenue?", "finance")
    intern = engine.ask("What was Q3 revenue?", "intern")
    assert fin["grounded"] and "$48.2 million" in fin["answer"]
    assert not intern["grounded"] and intern["answer"] == config.REFUSAL and intern["citations"] == []


def test_restricted_and_unanswerable_refusals_are_indistinguishable(engine):
    restricted = engine.ask("What was Q3 revenue?", "intern")
    unknown = engine.ask("What is the cafeteria menu on Friday?", "intern")
    strip = lambda d: {k: v for k, v in d.items() if k not in ("trace_id", "question")}  # noqa: E731
    assert strip(restricted) == strip(unknown)


def test_refusal_never_mentions_restricted_material(engine):
    for q, role in (("What was Q3 revenue?", "intern"), ("How much can counsel settle the Hartwell case for?", "employee")):
        text = json.dumps(engine.ask(q, role)).lower()
        for leak in ("restricted", "permission", "not allowed", "confidential", "finance", "hartwell v", "48.2", "2.5 million"):
            assert leak not in text.replace(q.lower(), ""), (q, leak)


def test_trace_contents(engine):
    out = engine.ask("When is the holiday deployment freeze?", "employee")
    tr = engine.get_trace(out["trace_id"])
    for k in ("trace_id", "question", "user_role", "filters", "retrieved", "prompt", "answer", "citations", "latency_ms"):
        assert k in tr
    assert tr["filters"]["chroma_where"] == {"role_employee": True}
    assert all({"chunk_id", "semantic", "bm25", "rrf"} <= set(h) for h in tr["retrieved"])
    assert {"filter", "semantic", "bm25", "fuse", "llm", "verify", "total"} <= set(tr["latency_ms"])
    assert tr["trace_id"] == out["trace_id"] and "SOURCES:" in tr["prompt"]


def test_prompt_never_contains_restricted_text(engine):
    for q in ("What was Q3 revenue?", "What is the Series D raise target?", "settle Hartwell"):
        out = engine.ask(q, "intern")
        tr = engine.get_trace(out["trace_id"])
        blob = (tr["prompt"] or "") + json.dumps(tr["retrieved"])
        assert "CANARY" not in blob and "48.2" not in blob and "Series D" not in blob


def test_refusal_does_not_call_the_model_when_unsupported(engine):
    class Boom:
        def generate(self, *a):
            raise AssertionError("model must not be called")
    e = QAEngine(retriever=engine.retriever, generator=Boom(), trace_dir=engine.trace_dir)
    assert e.ask("What was Q3 revenue?", "intern")["grounded"] is False


def test_uncited_or_invalid_model_output_is_refused(engine):
    class G:
        def __init__(self, text): self.text = text
        def generate(self, *a): return self.text
    for text in ("Employees can claim $75 per day.",               # no citation
                 "Employees can claim $75 per day [9].",            # reference to a source that does not exist
                 "It is $75 [1]. It is also free to everyone.",     # second sentence uncited
                 "I don't have enough information to answer that."):
        e = QAEngine(retriever=engine.retriever, generator=G(text), trace_dir=engine.trace_dir)
        out = e.ask("What is the daily meal limit when travelling?", "employee")
        assert out["grounded"] is False and out["answer"] == config.REFUSAL, text


def test_verifier_accepts_abbreviations_and_renumbers(engine):
    class G:
        def generate(self, q, sources):
            return "Counsel may settle Hartwell v. Orbit Systems for $2.5 million [2]. Authority is in the memo [2][1]."
    e = QAEngine(retriever=engine.retriever, generator=G(), trace_dir=engine.trace_dir)
    out = e.ask("How much can outside counsel settle the Hartwell case for?", "executive")
    assert out["grounded"] and [c["ref"] for c in out["citations"]] == [1, 2]
    assert "[1]" in out["answer"] and "[9]" not in out["answer"]


def test_unknown_role_gets_standard_refusal(engine):
    out = engine.ask("What is the daily meal limit when travelling?", "stranger")
    assert out["grounded"] is False and out["answer"] == config.REFUSAL


def test_sentence_splitter():
    assert len(split_sentences("A v. B is a case [1]. Dr. Smith agreed [2].")) == 2
    assert len(split_sentences("Costs $2.5 million [1].")) == 1
