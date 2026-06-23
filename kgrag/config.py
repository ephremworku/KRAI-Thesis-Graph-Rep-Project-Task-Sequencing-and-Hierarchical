"""Central configuration. Loads values from the local .env file.

The .env file already exists in the project root with the database credentials.
This module reads it via python-dotenv and exposes typed settings. It accepts a
range of common variable-name aliases so it works regardless of how the .env
keys were named.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load the .env that sits in the project root (one level above this package).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _get(*names: str, default: str | None = None) -> str | None:
    """Return the first non-empty environment variable among `names`."""
    for name in names:
        value = os.getenv(name)
        if value not in (None, ""):
            return value
    return default


# ---------------------------------------------------------------------------
# Database (PostgreSQL 16 + Apache AGE + pgvector, running in Docker)
# ---------------------------------------------------------------------------
# A full URL takes precedence if provided.
DATABASE_URL = _get("DATABASE_URL", "DB_URL")

DB_HOST = _get("POSTGRES_HOST", "PG_HOST", "DB_HOST", "DATABASE_HOST", default="localhost")
# The container maps 5432 -> 5456 on the host. Connect on the host port.
DB_PORT = _get("HOST_DB_PORT", "POSTGRES_PORT", "PG_PORT", "DB_PORT", "DATABASE_PORT", default="5456")
DB_NAME = _get("POSTGRES_DB", "POSTGRES_DATABASE", "PG_DATABASE", "DB_NAME", "DATABASE_NAME", default="postgres")
DB_USER = _get("POSTGRES_USER", "PG_USER", "DB_USER", "DATABASE_USER", default="postgres")
DB_PASSWORD = _get("POSTGRES_PASSWORD", "PG_PASSWORD", "DB_PASS", "DB_PASSWORD", "DATABASE_PASSWORD", default="")

# ---------------------------------------------------------------------------
# Ollama (local LLM + embeddings)
# ---------------------------------------------------------------------------
OLLAMA_HOST = _get("OLLAMA_HOST", "OLLAMA_BASE_URL", default="http://localhost:11434").rstrip("/")
LLM_MODEL = _get("LLM_MODEL", "OLLAMA_LLM_MODEL", default="llama3.2:latest")
EMBED_MODEL = _get("EMBED_MODEL", "OLLAMA_EMBED_MODEL", default="nomic-embed-text:latest")
EMBED_DIM = int(_get("EMBED_DIM", default="768"))  # nomic-embed-text -> 768 dims

# ---------------------------------------------------------------------------
# Knowledge-graph / retrieval settings
# ---------------------------------------------------------------------------
GRAPH_NAME = _get("GRAPH_NAME", default="krai_graph")
CHUNK_SIZE = int(_get("CHUNK_SIZE", default="1400"))
CHUNK_OVERLAP = int(_get("CHUNK_OVERLAP", default="200"))
TOP_K = int(_get("TOP_K", default="5"))


def db_dsn() -> dict:
    """Return psycopg2 connection kwargs (or a dsn dict from DATABASE_URL)."""
    if DATABASE_URL:
        return {"dsn": DATABASE_URL}
    return {
        "host": DB_HOST,
        "port": DB_PORT,
        "dbname": DB_NAME,
        "user": DB_USER,
        "password": DB_PASSWORD,
    }


def summary() -> str:
    """Human-readable config summary (password redacted)."""
    target = DATABASE_URL if DATABASE_URL else f"{DB_USER}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    return (
        f"DB        : {target}\n"
        f"Ollama    : {OLLAMA_HOST}\n"
        f"LLM model : {LLM_MODEL}\n"
        f"Embedder  : {EMBED_MODEL} ({EMBED_DIM}-dim)\n"
        f"Graph     : {GRAPH_NAME}"
    )
