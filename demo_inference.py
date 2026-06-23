"""Demonstrate >= 1 inference / query over the knowledge graph (KRAI project req.).

This script runs three kinds of queries against the populated AGE graph:

  1. DIRECT QUERY      - list the explicit relations of an entity.
  2. MULTI-HOP INFERENCE - derive an INDIRECT connection between two entities
                           that is NOT stored as any single edge (transitive
                           reasoning over the graph).
  3. PATTERN QUERY     - aggregate query (most connected entities / "hubs").

Run after indexing at least one document:  python demo_inference.py
"""
import sys

from kgrag import db


def main() -> None:
    with db.connect() as conn:
        nodes, edges = db.graph_counts(conn)
        print(f"Graph: {nodes} entities, {edges} relations\n")
        if nodes == 0:
            print("Graph is empty. Index a document in the UI first.")
            sys.exit(0)

        entities = [n for n, _t in db.all_entities(conn, limit=500)]
        print("Sample entities:", ", ".join(entities[:15]), "...\n")

        # 1) DIRECT QUERY ---------------------------------------------------
        target = _pick(entities, ["Master Controller", "Master", "Expert", "Robot"])
        print(f"[1] DIRECT QUERY - relations of '{target}':")
        for rel, nbr, direction in db.neighbours(conn, target, limit=20):
            arrow = f"-{rel}->" if direction == "->" else f"<-{rel}-"
            print(f"      {target} {arrow} {nbr}")
        print()

        # 2) MULTI-HOP INFERENCE -------------------------------------------
        # Find any pair with an indirect (>= 2 hop) path to showcase reasoning.
        print("[2] INFERENCE - indirect (multi-hop) connection:")
        sample = entities[:12]
        found = []
        for a in sample:
            for b in sample:
                if a != b:
                    p = db.find_path(conn, a, b, max_hops=5)
                    if len(p) >= 3:  # at least one intermediate node
                        found = p
                        break
            if found:
                break
        if found:
            print(f"      {found[0]}  ...  {found[-1]}")
            print("      " + "  ->  ".join(found))
            print("      (this connection was DERIVED by traversal, not stored "
                  "as a single direct edge)")
        else:
            print("      No multi-hop path found (graph may be sparse/fragmented).")
        print()

        # 3) PATTERN QUERY -------------------------------------------------
        print("[3] PATTERN QUERY - most connected entities (graph hubs):")
        for name, deg in db.top_hubs(conn, limit=5):
            print(f"      {name:30s} degree={deg}")


def _pick(entities, preferred):
    low = {e.lower(): e for e in entities}
    for p in preferred:
        for key, val in low.items():
            if p.lower() in key:
                return val
    return entities[0]


if __name__ == "__main__":
    main()
