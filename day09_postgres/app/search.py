"""Day 09 - Nearest-neighbour search over the help-centre vectors.

    uv run python day09_postgres/app/search.py "my tent zipper broke" --k 5
    uv run python day09_postgres/app/search.py            # interactive; empty line quits

The question is embedded with the same model used for indexing, then VectorStore.search
runs ORDER BY embedding <=> query LIMIT k, which uses the HNSW cosine index.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import time

import psycopg
from fastembed import TextEmbedding
from models import DEFAULT_MODEL
from vector_store import VectorStore


def run_query(store: VectorStore, model: TextEmbedding, question: str, k: int) -> None:
    # bge models use a query instruction prefix; query_embed adds it for us.
    query_vec = next(iter(model.query_embed(question)))
    start = time.perf_counter()
    results = store.search(query_vec, k)
    elapsed_ms = (time.perf_counter() - start) * 1000

    print(f'\nTop {len(results)} for: "{question}"  ({elapsed_ms:.1f} ms in Postgres)')
    for rank, r in enumerate(results, start=1):
        print(f"{rank:>2}. {r.doc_id}  {r.similarity:.3f}  [{r.category}] {r.title}")
        print(textwrap.indent(textwrap.shorten(r.content, width=110), "      "))


def main() -> int:
    parser = argparse.ArgumentParser(description="Search help-centre articles by meaning.")
    parser.add_argument("query", nargs="?", help="Question to search for (omit for a prompt).")
    parser.add_argument("--k", type=int, default=5, help="Number of results.")
    args = parser.parse_args()

    model = TextEmbedding(model_name=DEFAULT_MODEL)
    try:
        with VectorStore.from_env() as store:
            print(f"Searching {store.count()} articles in {store.table}")
            if args.query:
                run_query(store, model, args.query, args.k)
                return 0
            while question := input("\nQuestion (empty to quit): ").strip():
                run_query(store, model, question, args.k)
    except psycopg.OperationalError as exc:
        print(f"Database error - is the container running? (docker compose up -d)\n  {exc}")
        return 1
    except (EOFError, KeyboardInterrupt):
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
