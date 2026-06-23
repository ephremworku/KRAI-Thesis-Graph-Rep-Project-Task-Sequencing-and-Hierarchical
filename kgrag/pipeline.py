"""Ingestion (document -> graph + vectors) and querying (Graph-RAG)."""
from __future__ import annotations

import os
import re

from . import config, db, llm


# ---------------------------------------------------------------------------
# Text extraction + chunking
# ---------------------------------------------------------------------------
def read_document(path: str) -> str:
    """Extract plain text from a PDF, TXT, or Markdown file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(path)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if ext in (".txt", ".md"):
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return fh.read()
    raise ValueError(f"Unsupported file type: {ext} (use .pdf, .txt, or .md)")


def chunk_text(text: str) -> list[str]:
    """Split text into overlapping chunks on paragraph/sentence boundaries."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    size, overlap = config.CHUNK_SIZE, config.CHUNK_OVERLAP
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        # Prefer to break on a paragraph or sentence boundary near the end.
        if end < len(text):
            window = text[start:end]
            for sep in ("\n\n", ". ", "\n"):
                idx = window.rfind(sep)
                if idx > size * 0.5:
                    end = start + idx + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)  # always make forward progress
    return chunks


# ---------------------------------------------------------------------------
# LLM-based entity / relation extraction
# ---------------------------------------------------------------------------
_EXTRACT_SYSTEM = (
    "You are a precise information-extraction engine that builds a knowledge "
    "graph. You only output JSON."
)

_EXTRACT_PROMPT = """Extract a knowledge graph from the TEXT below.

Return STRICT JSON of the form:
{{
  "entities": [{{"name": "...", "type": "..."}}],
  "relations": [{{"source": "...", "type": "...", "target": "..."}}]
}}

Rules:
- Entities are concrete nouns: systems, components, models, tasks, robots,
  sensors, algorithms, institutions, datasets, methods, metrics.
- Use a short canonical "name" (e.g. "Master Controller", "Expert Pool",
  "pgvector", "Quadrotor Drone"). "type" is a one-word category
  (e.g. Component, Model, Task, Robot, Sensor, Algorithm, Institution,
  Dataset, Method, Metric, Concept).
- "relations.type" is a short verb phrase in snake_case
  (e.g. selects, executes_on, requires, has_sensor, specialized_for,
  part_of, validated_at, uses, improves).
- Only use entity names that appear in the "entities" list.
- Keep it focused: at most 15 entities and 20 relations per text.

TEXT:
\"\"\"{text}\"\"\"
"""


def extract_graph(chunk: str) -> tuple[list[dict], list[dict]]:
    data = llm.generate_json(_EXTRACT_PROMPT.format(text=chunk[:4000]), system=_EXTRACT_SYSTEM)
    entities = data.get("entities", []) if isinstance(data, dict) else []
    relations = data.get("relations", []) if isinstance(data, dict) else []
    # Normalise / validate shape.
    ents = [
        {"name": str(e.get("name", "")).strip(), "type": str(e.get("type", "Concept")).strip()}
        for e in entities
        if isinstance(e, dict) and str(e.get("name", "")).strip()
    ]
    rels = [
        {
            "source": str(r.get("source", "")).strip(),
            "type": str(r.get("type", "related_to")).strip(),
            "target": str(r.get("target", "")).strip(),
        }
        for r in relations
        if isinstance(r, dict) and str(r.get("source", "")).strip() and str(r.get("target", "")).strip()
    ]
    return ents, rels


# ---------------------------------------------------------------------------
# Full ingestion
# ---------------------------------------------------------------------------
def ingest_document(path: str, progress=lambda *_: None) -> str:
    """Index a document: chunk -> embed -> pgvector, and extract -> AGE graph."""
    source = os.path.basename(path)
    text = read_document(path)
    if not text.strip():
        return f"No extractable text found in {source}."

    chunks = chunk_text(text)
    n_entities = n_relations = 0

    with db.connect() as conn:
        db.delete_source(conn, source)  # idempotent re-index
        for i, chunk in enumerate(chunks):
            progress((i + 1) / max(len(chunks), 1), f"Chunk {i + 1}/{len(chunks)}")
            # 1) Vector store
            vec = llm.embed(chunk)
            db.add_chunk(conn, source, i, chunk, vec)
            # 2) Graph store
            ents, rels = extract_graph(chunk)
            for e in ents:
                db.upsert_entity(conn, e["name"], e["type"])
                n_entities += 1
            for r in rels:
                db.upsert_relation(conn, r["source"], r["type"], r["target"])
                n_relations += 1
            conn.commit()
        nodes, edges = db.graph_counts(conn)

    return (
        f"Indexed '{source}'\n"
        f"  chunks embedded     : {len(chunks)}\n"
        f"  entities extracted  : {n_entities} (raw)\n"
        f"  relations extracted : {n_relations} (raw)\n"
        f"  graph now contains  : {nodes} unique entities, {edges} relations"
    )


# ---------------------------------------------------------------------------
# Querying: Graph-RAG
# ---------------------------------------------------------------------------
_ANSWER_SYSTEM = (
    "You are a helpful research assistant answering questions about a PhD "
    "proposal on a Hierarchical Master-Expert Robot Control System. Answer "
    "ONLY from the provided context. If the context is insufficient, say so."
)

_ANSWER_PROMPT = """Use the CONTEXT to answer the QUESTION.

CONTEXT (retrieved text passages):
{vector_context}

KNOWLEDGE-GRAPH FACTS (subject -> relation -> object):
{graph_context}

QUESTION: {question}

Answer concisely and cite which facts/passages you used."""


def _graph_context_for(conn, question: str, limit: int = 15) -> str:
    """Pull graph facts whose entity names appear in the question (lexical match)."""
    triples = db.all_triples(conn, limit=500)
    q = question.lower()
    hits = [t for t in triples if t[0].lower() in q or t[2].lower() in q]
    chosen = (hits or triples)[:limit]
    if not chosen:
        return "(no graph facts available)"
    return "\n".join(f"- {s} -> {p} -> {o}" for s, p, o in chosen)


def answer_question(question: str) -> str:
    if not question.strip():
        return "Please enter a question."
    with db.connect() as conn:
        qvec = llm.embed(question)
        hits = db.search_chunks(conn, qvec, top_k=config.TOP_K)
        graph_ctx = _graph_context_for(conn, question)

    if hits:
        vector_ctx = "\n\n".join(
            f"[{i + 1}] (from {src}) {content}" for i, (src, content, _dist) in enumerate(hits)
        )
    else:
        vector_ctx = "(no indexed passages yet)"

    prompt = _ANSWER_PROMPT.format(
        vector_context=vector_ctx, graph_context=graph_ctx, question=question
    )
    return llm.generate(prompt, system=_ANSWER_SYSTEM, temperature=0.2)
