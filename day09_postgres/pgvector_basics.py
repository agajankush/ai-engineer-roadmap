"""Day 09 - pgvector basics against the local TimescaleDB container.

Start the database first:
    cd day09_postgres/docker
    docker compose up -d

Then from the repo root:
    uv run python day09_postgres/pgvector_basics.py

What it shows:
  1. The extensions that are enabled (timescaledb, vector, vectorscale).
  2. A table with a `vector(3)` column and a few toy "embeddings".
  3. Nearest-neighbour search with the three distance operators:
        <->  L2 (Euclidean) distance
        <=>  cosine distance  (= 1 - cosine similarity)
        <#>  negative inner product
  4. pgvector's cosine distance matches the NumPy cosine similarity from Day 02.
  5. An HNSW index, and EXPLAIN showing the query planner using it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

ENV_FILE = Path(__file__).parent / "docker" / ".env"

# Toy 3-d "embeddings": dimension 0 ~ fruit, 1 ~ animal, 2 ~ vehicle.
ITEMS: list[tuple[str, list[float]]] = [
    ("apple", [0.90, 0.10, 0.00]),
    ("banana", [0.85, 0.05, 0.05]),
    ("cherry", [0.95, 0.00, 0.10]),
    ("cat", [0.10, 0.90, 0.00]),
    ("dog", [0.05, 0.95, 0.05]),
    ("horse", [0.10, 0.80, 0.30]),
    ("car", [0.00, 0.05, 0.95]),
    ("bicycle", [0.05, 0.20, 0.85]),
    ("truck", [0.00, 0.00, 1.00]),
]


def database_url() -> str:
    """DATABASE_URL if set, otherwise built from docker/.env."""
    if url := os.environ.get("DATABASE_URL"):
        return url
    env: dict[str, str] = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip()
    user = env.get("POSTGRES_USER", "postgres")
    password = env.get("POSTGRES_PASSWORD", "")
    db = env.get("POSTGRES_DB", "vectordb")
    port = env.get("POSTGRES_PORT", "5432")
    return f"postgresql://{user}:{password}@localhost:{port}/{db}"


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> int:
    try:
        conn = psycopg.connect(database_url(), autocommit=True)
    except psycopg.OperationalError as exc:
        print(f"Could not connect - is the container running? (docker compose up -d)\n  {exc}")
        return 1

    with conn:
        register_vector(conn)  # lets psycopg send/receive numpy arrays as `vector`

        section("Extensions")
        for name, version in conn.execute(
            "SELECT extname, extversion FROM pg_extension ORDER BY extname"
        ):
            print(f"  {name:<12} {version}")

        section("Create table and insert")
        conn.execute("DROP TABLE IF EXISTS items")
        conn.execute(
            """
            CREATE TABLE items (
                id        bigserial PRIMARY KEY,
                content   text NOT NULL,
                embedding vector(3) NOT NULL
            )
            """
        )
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO items (content, embedding) VALUES (%s, %s)",
                [(content, np.array(vec)) for content, vec in ITEMS],
            )
        print(f"  inserted {len(ITEMS)} rows into items(content, embedding vector(3))")

        query = np.array([0.80, 0.30, 0.00])  # "fruit, slightly animal-ish"
        print(f"\n  query vector: {query.tolist()}")

        operators = [
            ("L2 distance", "<->"),
            ("cosine distance", "<=>"),
            ("neg. inner product", "<#>"),
        ]
        for label, op in operators:
            section(f"Top 3 by {label} ({op})")
            rows = conn.execute(
                f"SELECT content, embedding {op} %s AS score FROM items ORDER BY score LIMIT 3",
                (query,),
            ).fetchall()
            for content, score in rows:
                print(f"  {content:<8} {score: .4f}")

        section("pgvector cosine vs NumPy (Day 02)")
        db_dist: dict[str, float] = dict(
            conn.execute("SELECT content, embedding <=> %s FROM items", (query,)).fetchall()
        )
        for content, vec in ITEMS[:3]:
            v = np.array(vec)
            np_sim = float(v @ query / (np.linalg.norm(v) * np.linalg.norm(query)))
            print(
                f"  {content:<8} 1 - pg_distance = {1 - db_dist[content]:.6f}"
                f"   numpy similarity = {np_sim:.6f}"
            )

        section("HNSW index")
        conn.execute(
            "CREATE INDEX items_embedding_hnsw ON items USING hnsw (embedding vector_cosine_ops)"
        )
        # With only 9 rows the planner prefers a sequential scan;
        # turn that off to see the index being used.
        conn.execute("SET enable_seqscan = off")
        plan = conn.execute(
            "EXPLAIN SELECT content FROM items ORDER BY embedding <=> %s LIMIT 3", (query,)
        ).fetchall()
        for (line,) in plan:
            print(f"  {line}")
        conn.execute("RESET enable_seqscan")

    print("\nDone. Explore more with: docker compose exec db psql -U postgres -d vectordb")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
