"""Answer generators. All take (question, sources) and return text that cites sources as [n].

extractive  Deterministic, offline. Picks the best-matching sentence (or table row) from the retrieved
            sources and cites it. This is what runs in CI so the eval suite needs no API key. It is a
            grounded-by-construction baseline, NOT a stand-in for a real model's fluency.
anthropic   Claude via the Anthropic API (ANTHROPIC_API_KEY, model via RAG_LLM_MODEL).
openai      OpenAI chat model (OPENAI_API_KEY, model via RAG_LLM_MODEL).
"""
from __future__ import annotations

import re

import config
from rag_pipeline import split_sentences, tokenize

PROMPT_TEMPLATE = """You answer questions about company documents using ONLY the numbered sources below.

Rules:
1. Every sentence of your answer must end with a citation marker such as [1] or [2][3], naming the source(s) that support it.
2. Use only facts that appear in the sources. Do not use outside knowledge and do not guess.
3. If the sources do not contain the answer, reply with exactly: {refusal}
4. Never mention documents, permissions or sources that are not listed below.

SOURCES:
{sources}

QUESTION: {question}

ANSWER:"""


def build_prompt(question: str, sources: list[dict]) -> str:
    blocks = [f"[{s['ref']}] doc_id={s['doc_id']} | chunk_id={s['chunk_id']} | {s['heading_path']}\n{s['text']}"
              for s in sources]
    return PROMPT_TEMPLATE.format(refusal=config.REFUSAL, sources="\n\n".join(blocks), question=question)


# ---------------------------------------------------------------------------
def call_deterministic(fn, **kwargs):
    """Call a chat API with temperature=0 where supported.

    Some SDK versions and models reject the `temperature` argument (client-side TypeError or a server-side
    error naming the parameter). In that case the call is repeated without it.
    """
    try:
        return fn(temperature=0, **kwargs)
    except TypeError:
        return fn(**kwargs)
    except Exception as exc:
        if "temperature" in str(exc).lower():
            return fn(**kwargs)
        raise


def _units(src: dict) -> list[tuple[str, str]]:
    """(text_to_show, text_to_score) units: sentences, or header-paired rows for tables."""
    if src["kind"] == "table":
        lines = [ln.strip().strip("|") for ln in src["text"].split("\n")]
        rows = [[c.strip() for c in ln.split("|")] for ln in lines]
        header = rows[0]
        out = []
        for r in rows[1:]:
            shown = "; ".join(f"{h}: {v}" for h, v in zip(header, r))
            out.append((shown, " ".join(header + r)))
        return out
    sents = split_sentences(src["text"].replace("\n", " "))
    return [(s, s) for s in sents]


class ExtractiveGenerator:
    name = "extractive"

    def generate(self, question: str, sources: list[dict]) -> str:
        q = set(tokenize(question))
        scored = []
        for rank, src in enumerate(sources):
            path_toks = set(tokenize(src["heading_path"]))
            for shown, to_score in _units(src):
                toks = set(tokenize(to_score))
                score = len(q & toks) + 0.5 * len(q & path_toks)
                scored.append((score, -rank, src["ref"], shown))
        if not scored or max(scored)[0] <= 0:
            return config.REFUSAL
        best = max(scored)
        picked = [x for x in scored if x[2] == best[2] and x[0] == best[0]][:2]
        return " ".join(f"{p[3].rstrip('.')} [{p[2]}]." for p in picked)


class AnthropicGenerator:
    name = "anthropic"

    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = config.LLM_MODEL or "claude-sonnet-5-5"

    def generate(self, question, sources):
        r = call_deterministic(self.client.messages.create, model=self.model, max_tokens=500,
                               messages=[{"role": "user", "content": build_prompt(question, sources)}])
        return "".join(b.text for b in r.content if b.type == "text").strip()


class OpenAIGenerator:
    name = "openai"

    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = config.LLM_MODEL or "gpt-4o-mini"

    def generate(self, question, sources):
        r = call_deterministic(self.client.chat.completions.create, model=self.model,
                               messages=[{"role": "user", "content": build_prompt(question, sources)}])
        return (r.choices[0].message.content or "").strip()


def get_generator(name: str | None = None):
    name = name or config.LLM_PROVIDER
    return {"extractive": ExtractiveGenerator, "anthropic": AnthropicGenerator, "openai": OpenAIGenerator}[name]()
