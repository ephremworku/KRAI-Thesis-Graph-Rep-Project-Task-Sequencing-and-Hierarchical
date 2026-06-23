# KRAI Knowledge Graph — Graph-RAG over a PhD Proposal

A small **knowledge graph** built in the author's PhD research domain —
*Task Sequencing and Hierarchical Master-Expert Robot Control System* — together
with a **Graph-RAG** interface for querying it.

Submitted for **Project #15** of the course *Knowledge Representation in
Artificial Intelligence* (KRAI): *"Design and implement a small knowledge graph
in a domain related to the student's own Ph.D. research. Define entities,
relations, and properties, populate the graph, and demonstrate at least one
inference or query over it."*

The system lets you **upload a document from the UI**, automatically extracts a
knowledge graph from it (entities + relations) and a vector index, and then lets
you **query the graph and chat with the document** — all powered by a local LLM.

---

## What it does

1. **Define & populate** a property graph
   `(:Entity {name, type}) -[:REL {type}]-> (:Entity {name, type})`
   from any uploaded PDF/TXT/MD document, using an LLM to extract entities and
   relations.
2. **Demonstrate inference / queries** over the graph (the KRAI requirement):
   - **Direct query** — list all relations of an entity.
   - **Multi-hop inference** — derive an *indirect* connection between two
     entities that is **not** stored as any single edge (transitive reasoning).
   - **Pattern query** — degree-centrality ranking ("graph hubs").
3. **Graph-RAG question answering** — combines vector retrieval (pgvector) with
   knowledge-graph facts (AGE) to answer questions with a local LLM.

## Architecture

```
        ┌─────────────── Gradio UI (app.py) ───────────────┐
        │  Upload & Index │  Ask (Graph-RAG) │  Graph/Infer │
        └───────┬─────────────────┬──────────────────┬──────┘
                │                 │                  │
          ingest_document    answer_question   find_path / queries
                │                 │                  │
   ┌────────────▼─────────────────▼──────────────────▼───────────┐
   │                        kgrag package                          │
   │  pipeline.py  ·  llm.py (Ollama)  ·  db.py  ·  config.py      │
   └──────┬───────────────────┬────────────────────┬──────────────┘
          │                   │                     │
   nomic-embed-text       llama3.2            PostgreSQL 16
   (embeddings)        (extract + answer)   ├─ Apache AGE  (graph)
                                            └─ pgvector    (vectors)
```

| Layer | Technology |
|-------|-----------|
| Graph store | **PostgreSQL 16 + Apache AGE** (openCypher) |
| Vector store | **pgvector** (768-dim, cosine) |
| LLM | **Ollama · llama3.2** (entity/relation extraction + answering) |
| Embeddings | **Ollama · nomic-embed-text** |
| UI | **Gradio** |
| Driver | psycopg2 |

---

## Prerequisites

- **Docker** running the database container (image bundling AGE + pgvector),
  published on host port **5456**:
  ```
  age_vector_v2 | pg16-age-vector | 0.0.0.0:5456->5432/tcp
  ```
- **Ollama** running locally with both models pulled:
  ```bash
  ollama pull llama3.2
  ollama pull nomic-embed-text
  ```
- **Python 3.11** (for the local run) or **Docker** (for the containerised run).

---

## Setup & Run (local — recommended)

```bash
# 1. From the project folder, create a virtual environment
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure credentials
#    Copy .env.example to .env and adjust if needed (the values already match
#    the age_vector_v2 container).
copy .env.example .env            # Windows  (cp on Linux/macOS)

# 4. Initialise the database (creates extensions, the AGE graph, the vector table)
python init_db.py

# 5. Launch the UI
python app.py
#    -> open http://localhost:7860
```

> A `.env` is already present in this folder with working credentials, so steps
> 3 can be skipped if you received the project as-is.

### Using the UI

1. **1 · Setup & Status** — confirm the DB and Ollama are reachable; click
   *Initialise database* once.
2. **2 · Upload & Index** — upload a document (e.g. `data/PhD_proposal.pdf`) and
   click *Index document*. Entities/relations are extracted into the graph and
   chunks are embedded into pgvector.
3. **3 · Ask (Graph-RAG)** — ask questions; answers are grounded in retrieved
   passages + graph facts.
4. **4 · Graph & Inference** — browse entities/relations, list hubs, view an
   entity's relations, and **infer a multi-hop connection** between two entities.

---

## Run with Docker

The app container talks to the existing DB (host port 5456) and to Ollama on the
host, via `host.docker.internal`:

```bash
docker compose up --build
# open http://localhost:7860
```

Run the one-off initialisation inside the container the first time:

```bash
docker compose run --rm app python init_db.py
```

(See `docker-compose.yml` for an optional `db` service to spin up the database
from scratch.)

---

## Demonstrating inference from the command line

After indexing at least one document:

```bash
python demo_inference.py
```

Example output (indexing the PhD proposal — 212 entities, 190 relations):

```
[1] DIRECT QUERY - relations of 'Master Controller':
      Master Controller -selects-> Expert Pool
      Master Controller -uses-> Vision-Language Model
      ...
[2] INFERENCE - indirect (multi-hop) connection:
      Ablation Studies -> Quadrotor Drone -> Expert Pool -> Action Expert
      (derived by traversal, not stored as a single direct edge)
[3] PATTERN QUERY - most connected entities (graph hubs):
      Master Controller   degree=37
      Expert Pool         degree=25
      UAS Laboratory      degree=24
```

---

## Project layout

```
.
├── app.py               # Gradio UI (4 tabs)
├── init_db.py           # one-off: extensions + AGE graph + vector table
├── demo_inference.py    # CLI demo of the 3 query/inference types
├── kgrag/
│   ├── config.py        # loads .env (flexible variable names)
│   ├── llm.py           # Ollama client: embeddings + generation
│   ├── db.py            # AGE graph ops + pgvector ops (the KG core)
│   └── pipeline.py      # ingest (chunk→embed→extract→store) + Graph-RAG query
├── data/                # sample document(s) to index
├── requirements.txt
├── Dockerfile / docker-compose.yml / .dockerignore
├── .env.example
└── REPORT.md            # 2–3 page project report
```

## Notes & limitations

- Entity/relation extraction quality depends on the LLM. `llama3.2:3b` is small
  and fast but occasionally produces noisy or slightly mis-directed relations;
  a larger model improves precision. The graph model is intentionally uniform
  (one node label `Entity`, one edge label `REL` with a `type` property) to keep
  the Cypher simple and the traversal generic.
- Apache AGE implements a subset of openCypher; this project avoids unsupported
  constructs (e.g. `ORDER BY` on an aggregate alias is done via `WITH`, and path
  node names are parsed in Python rather than via list comprehensions).
- Re-indexing the same file name replaces its previous chunks (idempotent), and
  graph `MERGE` keeps entities/relations unique.
