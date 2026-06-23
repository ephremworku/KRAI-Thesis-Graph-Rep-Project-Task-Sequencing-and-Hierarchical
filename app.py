"""Gradio UI for the KRAI Graph-RAG knowledge-graph system.

Tabs:
  1. Upload & Index  - upload a PDF/TXT and build the graph + vector index.
  2. Ask (Graph-RAG) - ask questions answered from graph facts + retrieved text.
  3. Graph & Inference - browse entities/relations and run inference queries.
"""
from __future__ import annotations

import gradio as gr

from kgrag import config, db, llm, pipeline


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
def cb_status() -> str:
    lines = [config.summary(), "-" * 40, llm.health()]
    try:
        with db.connect() as conn:
            nodes, edges = db.graph_counts(conn)
        lines.append(f"Database reachable. Graph: {nodes} entities, {edges} relations.")
    except Exception as exc:  # noqa: BLE001
        lines.append(f"Database NOT reachable: {exc}")
    return "\n".join(lines)


def cb_init() -> str:
    try:
        return db.init_schema()
    except Exception as exc:  # noqa: BLE001
        return f"Initialisation failed: {exc}"


def cb_index(file_obj, progress=gr.Progress()):
    if file_obj is None:
        return "Please choose a file first."
    try:
        progress(0, desc="Reading document...")
        return pipeline.ingest_document(file_obj.name, progress=progress)
    except Exception as exc:  # noqa: BLE001
        return f"Indexing failed: {exc}"


def cb_ask(question: str) -> str:
    try:
        return pipeline.answer_question(question)
    except Exception as exc:  # noqa: BLE001
        return f"Query failed: {exc}"


def cb_list_entities():
    try:
        with db.connect() as conn:
            rows = db.all_entities(conn, limit=500)
        return [[n, t] for n, t in rows] or [["(empty - index a document)", ""]]
    except Exception as exc:  # noqa: BLE001
        return [[f"Error: {exc}", ""]]


def cb_list_triples():
    try:
        with db.connect() as conn:
            rows = db.all_triples(conn, limit=500)
        return [[s, p, o] for s, p, o in rows] or [["(empty)", "", ""]]
    except Exception as exc:  # noqa: BLE001
        return [[f"Error: {exc}", "", ""]]


def cb_neighbours(name: str):
    if not name.strip():
        return [["Enter an entity name", "", ""]]
    try:
        with db.connect() as conn:
            rows = db.neighbours(conn, name.strip(), limit=100)
        out = [[name, f"-{r}->" if d == "->" else f"<-{r}-", nbr] for r, nbr, d in rows]
        return out or [["(no relations found)", "", ""]]
    except Exception as exc:  # noqa: BLE001
        return [[f"Error: {exc}", "", ""]]


def cb_infer_path(source: str, target: str) -> str:
    if not source.strip() or not target.strip():
        return "Enter both a source and a target entity."
    try:
        with db.connect() as conn:
            path = db.find_path(conn, source.strip(), target.strip(), max_hops=5)
        if not path:
            return f"No connecting path found between '{source}' and '{target}' (<= 5 hops)."
        return (
            "INFERRED CONNECTION (multi-hop traversal):\n\n  "
            + "  ->  ".join(path)
            + "\n\nThis relationship is derived by reasoning over the graph; "
            "it is not stored as any single direct edge."
        )
    except Exception as exc:  # noqa: BLE001
        return f"Inference failed: {exc}"


def cb_hubs():
    try:
        with db.connect() as conn:
            rows = db.top_hubs(conn, limit=15)
        return [[name, str(deg)] for name, deg in rows] or [["(empty)", ""]]
    except Exception as exc:  # noqa: BLE001
        return [[f"Error: {exc}", ""]]


def cb_reset() -> str:
    try:
        with db.connect() as conn:
            db.reset_graph(conn)
            db.delete_source(conn, source="__none__")  # no-op safety
            with conn.cursor() as cur:
                cur.execute("TRUNCATE chunks;")
            conn.commit()
        return "Graph and vector index cleared."
    except Exception as exc:  # noqa: BLE001
        return f"Reset failed: {exc}"


# ---------------------------------------------------------------------------
# UI layout
# ---------------------------------------------------------------------------
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="KRAI Knowledge Graph (Graph-RAG)") as demo:
        gr.Markdown(
            "# KRAI Knowledge Graph — Graph-RAG\n"
            "Domain: *Task Sequencing and Hierarchical Master-Expert Robot "
            "Control System* (PhD proposal).\n\n"
            "**Stack:** PostgreSQL + Apache AGE (graph) + pgvector (embeddings) · "
            "Ollama (llama3.2 + nomic-embed-text) · Gradio."
        )

        with gr.Tab("1 · Setup & Status"):
            status = gr.Textbox(label="System status", lines=10, interactive=False)
            with gr.Row():
                gr.Button("Refresh status").click(cb_status, outputs=status)
                gr.Button("Initialise database (run once)", variant="primary").click(
                    cb_init, outputs=status
                )
            demo.load(cb_status, outputs=status)

        with gr.Tab("2 · Upload & Index"):
            gr.Markdown(
                "Upload a **PDF / TXT / MD** document. It will be chunked and "
                "embedded into pgvector, and an LLM will extract entities & "
                "relations into the Apache AGE graph."
            )
            file_in = gr.File(label="Document", file_types=[".pdf", ".txt", ".md"])
            index_btn = gr.Button("Index document", variant="primary")
            index_out = gr.Textbox(label="Indexing result", lines=8, interactive=False)
            index_btn.click(cb_index, inputs=file_in, outputs=index_out)

        with gr.Tab("3 · Ask (Graph-RAG)"):
            gr.Markdown(
                "Ask a question. The system retrieves relevant passages "
                "(vector search) **and** matching graph facts, then answers "
                "with llama3.2."
            )
            q_in = gr.Textbox(
                label="Question",
                placeholder="e.g. What experts does the master controller select, and on what robot do they run?",
                lines=2,
            )
            ask_btn = gr.Button("Ask", variant="primary")
            a_out = gr.Textbox(label="Answer", lines=12, interactive=False)
            ask_btn.click(cb_ask, inputs=q_in, outputs=a_out)
            gr.Examples(
                examples=[
                    "What is the master-expert architecture and how does it work?",
                    "Which sensors are used for manipulation versus aerial tasks?",
                    "What are the expert categories in the expert pool?",
                    "Which institutions collaborate and on what?",
                ],
                inputs=q_in,
            )

        with gr.Tab("4 · Graph & Inference"):
            gr.Markdown("### Browse the knowledge graph")
            with gr.Row():
                ent_btn = gr.Button("List entities")
                tri_btn = gr.Button("List relations (triples)")
                hub_btn = gr.Button("Most-connected entities")
            ent_tbl = gr.Dataframe(headers=["entity", "type"], label="Entities", wrap=True)
            tri_tbl = gr.Dataframe(
                headers=["subject", "relation", "object"], label="Relations", wrap=True
            )
            hub_tbl = gr.Dataframe(headers=["entity", "degree"], label="Hubs")
            ent_btn.click(cb_list_entities, outputs=ent_tbl)
            tri_btn.click(cb_list_triples, outputs=tri_tbl)
            hub_btn.click(cb_hubs, outputs=hub_tbl)

            gr.Markdown("### Direct query — relations of one entity")
            nbr_in = gr.Textbox(label="Entity name", placeholder="e.g. Master Controller")
            nbr_btn = gr.Button("Show relations")
            nbr_tbl = gr.Dataframe(headers=["from", "relation", "to"], label="Relations")
            nbr_btn.click(cb_neighbours, inputs=nbr_in, outputs=nbr_tbl)

            gr.Markdown(
                "### Inference — find an indirect (multi-hop) connection\n"
                "Derives a relationship by traversing the graph, even when no "
                "single direct edge exists between the two entities."
            )
            with gr.Row():
                src_in = gr.Textbox(label="Source entity", placeholder="e.g. Master Controller")
                tgt_in = gr.Textbox(label="Target entity", placeholder="e.g. Robot")
            infer_btn = gr.Button("Infer connection", variant="primary")
            infer_out = gr.Textbox(label="Inference result", lines=6, interactive=False)
            infer_btn.click(cb_infer_path, inputs=[src_in, tgt_in], outputs=infer_out)

            gr.Markdown("### Danger zone")
            reset_out = gr.Textbox(label="", interactive=False)
            gr.Button("Clear graph + vectors").click(cb_reset, outputs=reset_out)

    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="0.0.0.0", server_port=7860)
