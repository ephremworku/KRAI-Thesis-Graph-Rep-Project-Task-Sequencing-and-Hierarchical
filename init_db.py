"""Initialise the database: extensions, AGE graph, and pgvector table.

Run once before starting the app:  python init_db.py
"""
from kgrag import config, db, llm


def main() -> None:
    print("=== KRAI Graph-RAG :: database initialisation ===")
    print(config.summary())
    print("-" * 50)
    print(llm.health())
    print("-" * 50)
    print(db.init_schema())
    with db.connect() as conn:
        nodes, edges = db.graph_counts(conn)
    print("-" * 50)
    print(f"Graph state: {nodes} entities, {edges} relations")
    print("Initialisation complete.")


if __name__ == "__main__":
    main()
