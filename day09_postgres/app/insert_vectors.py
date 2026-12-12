"""Day 09 - Embed the TrailPeak help-centre articles and store them in TimescaleDB/pgvector.

This is the "indexing" half of a RAG app:

    CSV rows  ->  embedding model  ->  VectorStore (vector_store.py: pgvector table + HNSW index)

Embeddings come from a small local model (BAAI/bge-small-en-v1.5 via fastembed, ONNX,
no API key). The first run downloads the model (~130 MB) and caches it.

Run from the repo root, with the database up (cd day09_postgres/docker; docker compose up -d):
    uv run python day09_postgres/app/insert_vectors.py
    uv run python day09_postgres/app/insert_vectors.py --recreate      # drop and rebuild the table
    uv run python day09_postgres/app/insert_vectors.py --query "can I return worn boots?"

Re-running is safe: rows are upserted on doc_id, so changed articles are updated in place.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import psycopg
from fastembed import TextEmbedding
from models import DEFAULT_MODEL, Article, Embedding
from vector_store import VectorStore

DAY09_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CSV = DAY09_DIR / "data" / "trailpeak_help_center.csv"
REQUIRED_COLUMNS = {"doc_id", "category", "title", "content"}


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
def load_articles(path: Path) -> list[Article]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        articles = []
        for line_no, row in enumerate(reader, start=2):  # line 1 is the header
            values = {key: (row.get(key) or "").strip() for key in REQUIRED_COLUMNS}
            if not all(values.values()):
                raise ValueError(f"{path.name} line {line_no}: empty field in {values}")
            articles.append(Article(**values))
    counts = Counter(a.doc_id for a in articles)
    if duplicates := {doc_id for doc_id, n in counts.items() if n > 1}:
        raise ValueError(f"{path.name}: duplicate doc_id values {sorted(duplicates)}")
    return articles


# --------------------------------------------------------------------------- #
# Embed
# --------------------------------------------------------------------------- #
def embed_articles(
    model: TextEmbedding, articles: list[Article], batch_size: int
) -> list[Embedding]:
    texts = [a.text_to_embed for a in articles]
    return list(model.embed(texts, batch_size=batch_size))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description="Embed help-centre articles into pgvector.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Source CSV file.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="fastembed model name.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--recreate", action="store_true", help="Drop and rebuild the table.")
    parser.add_argument(
        "--query", default="Can I return hiking boots I already wore on a trail?",
        help="Question for the post-insert sanity search.",
    )  # fmt: skip
    args = parser.parse_args()

    try:
        articles = load_articles(args.csv)
    except (OSError, ValueError) as exc:
        print(f"Could not read articles: {exc}", file=sys.stderr)
        return 1
    print(f"Loaded {len(articles)} articles from {args.csv.name}")

    print(f"Loading embedding model {args.model} (first run downloads it) ...")
    model = TextEmbedding(model_name=args.model)

    start = time.perf_counter()
    embeddings = embed_articles(model, articles, args.batch_size)
    dim = len(embeddings[0])
    elapsed = time.perf_counter() - start
    print(f"Embedded {len(embeddings)} articles -> vector({dim}) in {elapsed:.2f} s")

    try:
        with VectorStore.from_env() as store:  # commits on success, rolls back on error
            store.ensure_schema(dim, recreate=args.recreate)
            sent = store.upsert(articles, embeddings, args.model)
            print(f"Upserted {sent} rows; {store.table} now holds {store.count()}")
            if args.query:
                # bge models use a query instruction prefix; query_embed adds it for us.
                query_vec = next(iter(model.query_embed(args.query)))
                print(f'\nSanity check - top 3 articles for: "{args.query}"')
                for r in store.search(query_vec, k=3):
                    print(f"  {r.doc_id}  {r.similarity:.3f}  {r.title}")
    except psycopg.OperationalError as exc:
        print(f"Database error - is the container running? (docker compose up -d)\n  {exc}")
        return 1
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
