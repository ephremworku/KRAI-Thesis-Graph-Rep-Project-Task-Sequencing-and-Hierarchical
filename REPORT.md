# Project Report — A Knowledge Graph with Graph-RAG over a PhD Research Proposal

**Course:** Knowledge Representation in Artificial Intelligence (KRAI), Summer 2026
**Author:** Ephrem Worku Andarge
**Project (Theme #15):** *Design and implement a small knowledge graph in a domain
related to the student's own Ph.D. research; define entities, relations, and
properties, populate the graph, and demonstrate at least one inference or query over it.*
**PhD domain:** *Task Sequencing and Hierarchical Master-Expert Robot Control System.*

---

## 1. Objective

The goal of this project is to design, populate, and query a **knowledge graph (KG)**
in the author's own PhD research domain, and to wrap it in a usable interface. The
PhD investigates a *hierarchical master-expert architecture* for robot control, in
which a large vision-language "master" controller selects among a pool of lightweight
"experts" (neural policies, classical controllers, optimisation methods) to execute
robot actions. This domain is naturally relational — masters *select* experts, experts
*execute on* robots, robots *have* sensors, tasks are *validated at* institutions — and
is therefore well suited to a graph representation.

Concretely, the project delivers three things required by the theme:

1. a **schema** (entity classes, relation types, and properties);
2. an **automatically populated** graph extracted from the PhD proposal document; and
3. **inference and query** capabilities over the graph, exposed both as a command-line
   demonstration and through a web UI.

Beyond the minimum, the project integrates the KG with a **retrieval-augmented
generation (Graph-RAG)** pipeline so that natural-language questions about the domain
are answered using both graph facts and semantically retrieved text.

## 2. Method

**Knowledge model.** The graph uses a deliberately uniform schema to keep traversal
generic and the query language simple:

- **Entities** — a single node label `Entity` with properties `name` (canonical
  string identifier) and `type` (a category such as *Component, Model, Task, Robot,
  Sensor, Algorithm, Institution, Dataset, Method, Metric, Concept*).
- **Relations** — a single edge label `REL` with a property `type` holding the verb
  phrase (e.g. `selects`, `executes_on`, `requires`, `has_sensor`, `specialized_for`,
  `part_of`, `validated_at`, `uses`, `improves`).

So a fact is the triple `(:Entity{name})-[:REL{type}]->(:Entity{name})`, e.g.
*Master Controller — selects — Expert Pool*.

**Population pipeline.** A document uploaded through the UI is processed as follows:

1. *Text extraction* — PDF/TXT/MD text is read (PDFs via `pypdf`).
2. *Chunking* — the text is split into overlapping ~1400-character chunks on
   sentence/paragraph boundaries.
3. *Embedding* — each chunk is embedded with **nomic-embed-text** (768-dim) and stored
   in a **pgvector** column for semantic search.
4. *Graph extraction* — each chunk is sent to **llama3.2** with a strict JSON-mode
   prompt that returns `{entities:[…], relations:[…]}`. Entities and relations are
   then written to the graph with Cypher `MERGE`, which guarantees uniqueness (no
   duplicate nodes/edges) and makes re-indexing idempotent.

**Querying and inference.** Three classes of graph operation are demonstrated:

- **Direct query** — `MATCH (a {name})-[r:REL]->(b) RETURN r.type, b.name`: the
  explicit neighbourhood of an entity.
- **Multi-hop inference** — a variable-length path query
  `MATCH p = (a)-[:REL*1..n]-(b) RETURN p ORDER BY length(p)` that **derives an
  indirect relationship** between two entities even when no single edge connects them
  (transitive reasoning over the graph). This is the core "inference" deliverable.
- **Pattern query** — a degree-centrality aggregation that ranks the most connected
  entities ("hubs"), revealing the conceptual centre of the proposal.

**Graph-RAG answering.** For a natural-language question, the system (i) embeds the
question and retrieves the top-k nearest chunks from pgvector, (ii) selects graph
triples whose entity names occur in the question, and (iii) passes both as context to
llama3.2 with an instruction to answer only from that context and cite what it used.

## 3. Tools

| Concern | Tool |
|---------|------|
| Graph database | PostgreSQL 16 + **Apache AGE** (openCypher), in Docker |
| Vector database | **pgvector** (same PostgreSQL instance) |
| LLM (extraction + answering) | **Ollama** running `llama3.2` |
| Embeddings | **Ollama** running `nomic-embed-text` (768-dim) |
| Web UI | **Gradio** (document upload + interaction) |
| Language / driver | Python 3.11, `psycopg2`, `pypdf`, `requests`, `python-dotenv` |
| Packaging | `Dockerfile` + `docker-compose.yml` |

Storing the graph *and* the vectors in a single PostgreSQL instance (AGE + pgvector)
is the key design choice: it keeps the stack minimal while supporting both symbolic
graph traversal and sub-symbolic semantic retrieval.

## 4. Outcomes

The system is fully working end-to-end. Indexing the author's PhD proposal
(18 pages → 29 chunks) automatically produced a graph of **212 unique entities and
190 relations**, with no manual curation. Representative results:

- **Direct query** for *Master Controller* returns a rich neighbourhood, including
  `selects → Expert Pool`, `uses → Vision-Language Model`, `processes →
  Multi-Modal Observations`, and `builds_on → Vision-Language Model`.
- **Multi-hop inference** derives connections such as
  `Ablation Studies → Quadrotor Drone → Expert Pool → Action Expert` — a relationship
  present nowhere as a single stored edge, recovered purely by traversal.
- **Hub analysis** correctly identifies the conceptual core of the proposal:
  *Master Controller* (degree 37), *Expert Pool* (25), *UAS Laboratory* (24),
  *Quadrotor Drone* (22) — exactly the central constructs of the research.
- **Graph-RAG** answers domain questions accurately and with citations; e.g. asked
  about expert categories and sensors, it correctly distinguished neural-network vs.
  classical control experts and listed force/torque/vision sensors for manipulation
  against IMU/GPS/vision for aerial tasks.

**What was learned.** (i) A uniform `Entity/REL` schema makes generic traversal and
inference straightforward while still capturing typed semantics in properties.
(ii) Apache AGE implements only a subset of openCypher, so some constructs had to be
worked around (ordering on aggregates via `WITH`; parsing path nodes in Python rather
than with list comprehensions). (iii) LLM-based extraction with a small 3B model is
fast and surprisingly effective for bootstrapping a KG, but introduces some noise
(occasional mis-directed or spurious edges); a larger model or a verification pass
would raise precision. (iv) Combining a symbolic KG with vector retrieval yields
answers that are both grounded in explicit facts and robust to paraphrase.

**Possible extensions.** Entity resolution to merge near-duplicate names
(e.g. *Action Expert* vs *Action Experts*); ontology constraints (typed domains/ranges)
to validate extracted relations; and a graph visualisation panel for the oral defence.

## 5. Reproducibility

The repository includes a `README.md` with full setup instructions, a `.env.example`,
an `init_db.py` initialiser, a `demo_inference.py` command-line demonstration, and a
`Dockerfile`/`docker-compose.yml`. The graph is rebuilt from any uploaded document, so
results are fully reproducible.

---

## Bibliography

1. K. Black et al., "π0: A Vision-Language-Action Flow Model for General Robot
   Control," *arXiv:2410.24164*, 2024.
2. K. Black et al., "π0.5: A Vision-Language-Action Model with Open-World
   Generalization," *arXiv:2501*, 2025.
3. A. Sibilska-Mroziewicz, J. Możaryn, A. Ordys, et al., "VR-supported method for
   studying the MPC algorithm in controlling snake robot motion," *Robotics and
   Autonomous Systems*, vol. 191, p. 105002, 2025.
4. Apache Software Foundation, "Apache AGE — A Graph Extension for PostgreSQL,"
   https://age.apache.org/ (accessed June 2026).
5. pgvector contributors, "pgvector: Open-source vector similarity search for
   Postgres," https://github.com/pgvector/pgvector (accessed June 2026).
6. Ollama, "Ollama: Run large language models locally," https://ollama.com/
   (accessed June 2026); models `llama3.2` and `nomic-embed-text`.
7. P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP
   Tasks," *Advances in NeurIPS*, 2020.
8. Gradio, "Gradio: Build Machine Learning Web Apps in Python,"
   https://www.gradio.app/ (accessed June 2026).
