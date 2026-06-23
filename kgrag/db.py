"""Database layer: PostgreSQL + Apache AGE (graph) + pgvector (embeddings).

Graph model (intentionally simple and uniform):
    (:Entity {name, type})  -[:REL {type}]->  (:Entity {name, type})

All entities share one label `Entity` and all relationships share one label
`REL`, with the semantic kind stored in the `type` property. This keeps the
Cypher uniform and lets inference queries traverse the graph generically.
"""
from __future__ import annotations

import json
import re
from contextlib import contextmanager

import psycopg2

from . import config


# ---------------------------------------------------------------------------
# Connections
# ---------------------------------------------------------------------------
@contextmanager
def connect():
    """Yield a connection with AGE loaded and search_path set for this session.

    AGE requires `LOAD 'age'` and the ag_catalog schema on the search_path for
    every session before any cypher() call.
    """
    conn = psycopg2.connect(**config.db_dsn())
    try:
        with conn.cursor() as cur:
            cur.execute("LOAD 'age';")
            cur.execute('SET search_path = ag_catalog, "$user", public;')
        conn.commit()
        yield conn
    finally:
        conn.close()


def _cypher_str(value) -> str:
    """Escape a Python value as a single-quoted Cypher string literal."""
    return "'" + str(value).replace("\\", "\\\\").replace("'", "\\'") + "'"


def run_cypher(conn, cypher: str, columns: str = "v agtype"):
    """Execute a Cypher statement inside the graph and return raw rows.

    `cypher` is inlined as a literal (AGE needs the query string at parse time),
    so callers must pass already-escaped values via _cypher_str().
    """
    sql = f"SELECT * FROM cypher('{config.GRAPH_NAME}', $$ {cypher} $$) AS ({columns});"
    with conn.cursor() as cur:
        cur.execute(sql)
        try:
            return cur.fetchall()
        except psycopg2.ProgrammingError:
            return []


# ---------------------------------------------------------------------------
# Schema initialisation
# ---------------------------------------------------------------------------
def init_schema() -> str:
    """Create extensions, the AGE graph, and the pgvector chunk table."""
    log = []
    raw = psycopg2.connect(**config.db_dsn())
    raw.autocommit = True
    try:
        with raw.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS age CASCADE;")
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector CASCADE;")
            log.append("Extensions ensured: age, vector")

            cur.execute("LOAD 'age';")
            cur.execute('SET search_path = ag_catalog, "$user", public;')

            cur.execute("SELECT count(*) FROM ag_graph WHERE name = %s;", (config.GRAPH_NAME,))
            if cur.fetchone()[0] == 0:
                cur.execute("SELECT create_graph(%s);", (config.GRAPH_NAME,))
                log.append(f"Created graph: {config.GRAPH_NAME}")
            else:
                log.append(f"Graph already exists: {config.GRAPH_NAME}")

            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    id          SERIAL PRIMARY KEY,
                    source      TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content     TEXT NOT NULL,
                    embedding   vector({config.EMBED_DIM})
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS chunks_source_idx ON chunks (source);"
            )
            log.append("Table ensured: chunks (pgvector)")
    finally:
        raw.close()
    return "\n".join(log)


# ---------------------------------------------------------------------------
# Vector store (pgvector)
# ---------------------------------------------------------------------------
def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"


def add_chunk(conn, source: str, chunk_index: int, content: str, embedding: list[float]) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO chunks (source, chunk_index, content, embedding) "
            "VALUES (%s, %s, %s, %s::vector);",
            (source, chunk_index, content, _vec_literal(embedding)),
        )


def search_chunks(conn, query_embedding: list[float], top_k: int | None = None):
    """Return [(source, content, distance)] nearest to the query embedding."""
    top_k = top_k or config.TOP_K
    with conn.cursor() as cur:
        cur.execute(
            "SELECT source, content, embedding <=> %s::vector AS distance "
            "FROM chunks ORDER BY distance ASC LIMIT %s;",
            (_vec_literal(query_embedding), top_k),
        )
        return cur.fetchall()


def delete_source(conn, source: str) -> None:
    """Remove all chunks for a given source document (re-index support)."""
    with conn.cursor() as cur:
        cur.execute("DELETE FROM chunks WHERE source = %s;", (source,))


# ---------------------------------------------------------------------------
# Graph store (Apache AGE)
# ---------------------------------------------------------------------------
def upsert_entity(conn, name: str, etype: str = "Concept") -> None:
    name = (name or "").strip()
    if not name:
        return
    etype = (etype or "Concept").strip() or "Concept"
    run_cypher(
        conn,
        f"MERGE (n:Entity {{name: {_cypher_str(name)}}}) "
        f"SET n.type = {_cypher_str(etype)}",
        columns="v agtype",
    )


def upsert_relation(conn, source: str, rel_type: str, target: str) -> None:
    source, target = (source or "").strip(), (target or "").strip()
    rel_type = (rel_type or "related_to").strip() or "related_to"
    if not source or not target:
        return
    # Ensure both endpoints exist, then merge the typed edge.
    upsert_entity(conn, source)
    upsert_entity(conn, target)
    run_cypher(
        conn,
        f"MATCH (a:Entity {{name: {_cypher_str(source)}}}), "
        f"(b:Entity {{name: {_cypher_str(target)}}}) "
        f"MERGE (a)-[r:REL {{type: {_cypher_str(rel_type)}}}]->(b)",
        columns="v agtype",
    )


def graph_counts(conn) -> tuple[int, int]:
    """Return (#nodes, #edges)."""
    nodes = run_cypher(conn, "MATCH (n:Entity) RETURN count(n)", columns="c agtype")
    edges = run_cypher(conn, "MATCH ()-[r:REL]->() RETURN count(r)", columns="c agtype")
    n = int(str(nodes[0][0])) if nodes else 0
    e = int(str(edges[0][0])) if edges else 0
    return n, e


def neighbours(conn, name: str, limit: int = 50):
    """Direct relations of an entity: [(rel_type, neighbour, direction)]."""
    out = run_cypher(
        conn,
        f"MATCH (a:Entity {{name: {_cypher_str(name)}}})-[r:REL]->(b:Entity) "
        f"RETURN r.type, b.name LIMIT {int(limit)}",
        columns="rel agtype, nbr agtype",
    )
    inc = run_cypher(
        conn,
        f"MATCH (a:Entity)-[r:REL]->(b:Entity {{name: {_cypher_str(name)}}}) "
        f"RETURN r.type, a.name LIMIT {int(limit)}",
        columns="rel agtype, nbr agtype",
    )
    rows = [(_clean(r[0]), _clean(r[1]), "->") for r in out]
    rows += [(_clean(r[0]), _clean(r[1]), "<-") for r in inc]
    return rows


def find_path(conn, source: str, target: str, max_hops: int = 4):
    """INFERENCE: find an indirect (multi-hop) connection between two entities.

    Returns an ordered list of entity names along the path, or [] if none.
    This derives a relationship that is NOT stored as a single explicit edge.
    """
    rows = run_cypher(
        conn,
        f"MATCH p = (a:Entity {{name: {_cypher_str(source)}}})"
        f"-[:REL*1..{int(max_hops)}]-(b:Entity {{name: {_cypher_str(target)}}}) "
        f"RETURN p ORDER BY length(p) ASC LIMIT 1",
        columns="p agtype",
    )
    if not rows:
        return []
    return _parse_path_names(rows[0][0])


def _parse_path_names(raw) -> list[str]:
    """Extract ordered Entity names from an AGE path agtype value."""
    s = re.sub(r"::(vertex|edge|path)", "", str(raw))
    try:
        items = json.loads(s)
    except json.JSONDecodeError:
        return []
    names = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and item.get("label") == "Entity":
            nm = item.get("properties", {}).get("name")
            if nm:
                names.append(str(nm))
    return names


def all_entities(conn, limit: int = 500):
    rows = run_cypher(
        conn,
        f"MATCH (n:Entity) RETURN n.name, n.type ORDER BY n.name LIMIT {int(limit)}",
        columns="name agtype, type agtype",
    )
    return [(_clean(r[0]), _clean(r[1])) for r in rows]


def all_triples(conn, limit: int = 500):
    rows = run_cypher(
        conn,
        f"MATCH (a:Entity)-[r:REL]->(b:Entity) "
        f"RETURN a.name, r.type, b.name LIMIT {int(limit)}",
        columns="s agtype, p agtype, o agtype",
    )
    return [(_clean(r[0]), _clean(r[1]), _clean(r[2])) for r in rows]


def top_hubs(conn, limit: int = 15):
    """PATTERN QUERY: most connected entities (degree centrality)."""
    rows = run_cypher(
        conn,
        f"MATCH (n:Entity)-[r:REL]-() WITH n, count(r) AS deg "
        f"RETURN n.name, deg ORDER BY deg DESC LIMIT {int(limit)}",
        columns="name agtype, deg agtype",
    )
    out = []
    for name, deg in rows:
        try:
            out.append((_clean(name), int(str(deg))))
        except ValueError:
            out.append((_clean(name), 0))
    return out


def reset_graph(conn) -> None:
    """Delete all nodes and edges (keeps the graph itself)."""
    run_cypher(conn, "MATCH (n) DETACH DELETE n", columns="v agtype")


def _clean(agval) -> str:
    """Strip AGE agtype quoting from a scalar string value."""
    s = str(agval)
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    return s
