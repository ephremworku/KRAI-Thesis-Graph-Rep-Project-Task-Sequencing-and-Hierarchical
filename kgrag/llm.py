"""Thin client over the local Ollama server: embeddings + text generation."""
from __future__ import annotations

import json
from typing import Any

import requests

from . import config


def embed(text: str) -> list[float]:
    """Return the embedding vector for `text` using nomic-embed-text."""
    text = (text or " ").strip() or " "
    # /api/embeddings (prompt) is supported across Ollama versions.
    resp = requests.post(
        f"{config.OLLAMA_HOST}/api/embeddings",
        json={"model": config.EMBED_MODEL, "prompt": text},
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    vec = data.get("embedding")
    if not vec:
        # Fallback to the newer /api/embed endpoint shape.
        resp = requests.post(
            f"{config.OLLAMA_HOST}/api/embed",
            json={"model": config.EMBED_MODEL, "input": text},
            timeout=120,
        )
        resp.raise_for_status()
        vec = resp.json().get("embeddings", [[None]])[0]
    if not vec:
        raise RuntimeError("Ollama returned an empty embedding.")
    return vec


def generate(prompt: str, system: str | None = None, json_mode: bool = False,
             temperature: float = 0.1) -> str:
    """Generate a completion from the LLM (llama3.2). Returns the raw text."""
    payload: dict[str, Any] = {
        "model": config.LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }
    if system:
        payload["system"] = system
    if json_mode:
        payload["format"] = "json"
    resp = requests.post(f"{config.OLLAMA_HOST}/api/generate", json=payload, timeout=600)
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


def generate_json(prompt: str, system: str | None = None) -> Any:
    """Generate and parse a JSON response. Returns {} on parse failure."""
    raw = generate(prompt, system=system, json_mode=True)
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        # Try to salvage the first {...} block.
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                pass
        return {}


def health() -> str:
    """Return a short status string for the Ollama server and models."""
    try:
        resp = requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=10)
        resp.raise_for_status()
        models = {m["name"] for m in resp.json().get("models", [])}
        ok_llm = "OK" if config.LLM_MODEL in models else "MISSING"
        ok_emb = "OK" if config.EMBED_MODEL in models else "MISSING"
        return f"Ollama reachable. {config.LLM_MODEL}: {ok_llm}, {config.EMBED_MODEL}: {ok_emb}"
    except Exception as exc:  # noqa: BLE001
        return f"Ollama NOT reachable at {config.OLLAMA_HOST}: {exc}"
