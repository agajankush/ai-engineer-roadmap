"""VectorStore - all Postgres/pgvector access for the Day 09 RAG app.

with VectorStore.from_env() as store:     # connects, registers the vector type
    store.ensure_schema(dim=384)
    store.upsert(articles, embeddings, model_name)
    results = store.search(query_vec, k=3)
# leaving the block commits on success and rolls back on an exception
"""

from __future__ import annotations

import os
from pathlib import Path
from types import TracebackType

import psycopg
from models import Article, Embedding, SearchResult
from pgvector.psycopg import register_vector

DAY09_DIR = Path(__file__).resolve().parents[1]
ENV_FILE = DAY09_DIR / "docker" / ".env"
DEFAULT_TABLE = "support_articles"

Connection = psycopg.Connection[tuple[object, ...]]


def database_url(env_file: Path = ENV_FILE) -> str:
    """DATABASE_URL if set, otherwise built from day09_postgres/docker/.env."""
    if url := os.environ.get("DATABASE_URL"):
        return url
    env: dict[str, str] = {}
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip()
    user = env.get("POSTGRES_USER", "postgres")
    password = env.get("POSTGRES_PASSWORD", "")
    db = env.get("POSTGRES_DB", "vectordb")
    port = env.get("POSTGRES_PORT", "5432")
    return f"postgresql://{user}:{password}@localhost:{port}/{db}"


class VectorStore:
    """A pgvector table of articles with an HNSW cosine index."""

    def __init__(self, dsn: str, table: str = DEFAULT_TABLE) -> None:
        if not table.isidentifier():  # the name is formatted into SQL, so keep it simple
            raise ValueError(f"invalid table name: {table!r}")
        self.dsn = dsn
        self.table = table
        self._conn: Connection | None = None

    @classmethod
    def from_env(cls, table: str = DEFAULT_TABLE) -> VectorStore:
        return cls(database_url(), table)

    # ----------------------------------------------------------------------- #
    # Connection lifecycle
    # ----------------------------------------------------------------------- #
    def connect(self) -> None:
        if self._conn is None:
            self._conn = psycopg.connect(self.dsn)
            # The vector type must exist before register_vector can look it up.
            self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(self._conn)

    def close(self, commit: bool = True) -> None:
        if self._conn is None:
            return
        try:
            if commit:
                self._conn.commit()
            else:
                self._conn.rollback()
        finally:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> VectorStore:
        self.connect()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close(commit=exc_type is None)

    @property
    def conn(self) -> Connection:
        if self._conn is None:
            raise RuntimeError("VectorStore is not connected; use `with VectorStore(...)`.")
        return self._conn

    # ----------------------------------------------------------------------- #
    # Schema
    # ----------------------------------------------------------------------- #
    def ensure_schema(self, dim: int, recreate: bool = False) -> None:
        if recreate:
            self.conn.execute(f"DROP TABLE IF EXISTS {self.table}")
        self.conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {self.table} (
                id              bigserial PRIMARY KEY,
                doc_id          text        NOT NULL UNIQUE,
                category        text        NOT NULL,
                title           text        NOT NULL,
                content         text        NOT NULL,
                embedding_model text        NOT NULL,
                embedding       vector({dim}) NOT NULL,
                updated_at      timestamptz NOT NULL DEFAULT now()
            )
            """
        )
        # An existing table built with another model would have a different dimension.
        existing = self.embedding_type()
        if existing != f"vector({dim})":
            raise RuntimeError(
                f"{self.table}.embedding is {existing}, but the model produces vector({dim}). "
                "Run again with --recreate."
            )
        # HNSW index for cosine distance (<=>). bge models are trained for cosine similarity.
        self.conn.execute(
            f"CREATE INDEX IF NOT EXISTS {self.table}_embedding_hnsw "
            f"ON {self.table} USING hnsw (embedding vector_cosine_ops)"
        )

    def embedding_type(self) -> str:
        """The embedding column's type, e.g. 'vector(384)', or '' if it doesn't exist."""
        row = self.conn.execute(
            """
            SELECT format_type(atttypid, atttypmod) FROM pg_attribute
            WHERE attrelid = to_regclass(%s) AND attname = 'embedding'
            """,
            (self.table,),
        ).fetchone()
        return str(row[0]) if row else ""

    # ----------------------------------------------------------------------- #
    # Writes
    # ----------------------------------------------------------------------- #
    def upsert(self, articles: list[Article], embeddings: list[Embedding], model_name: str) -> int:
        """Insert or update articles by doc_id. Returns the number of rows sent."""
        rows = [
            (a.doc_id, a.category, a.title, a.content, model_name, emb)
            for a, emb in zip(articles, embeddings, strict=True)
        ]
        with self.conn.cursor() as cur:
            cur.executemany(
                f"""
                INSERT INTO {self.table}
                    (doc_id, category, title, content, embedding_model, embedding)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (doc_id) DO UPDATE SET
                    category        = EXCLUDED.category,
                    title           = EXCLUDED.title,
                    content         = EXCLUDED.content,
                    embedding_model = EXCLUDED.embedding_model,
                    embedding       = EXCLUDED.embedding,
                    updated_at      = now()
                """,
                rows,
            )
        return len(rows)

    # ----------------------------------------------------------------------- #
    # Reads
    # ----------------------------------------------------------------------- #
    def count(self) -> int:
        row = self.conn.execute(f"SELECT count(*) FROM {self.table}").fetchone()
        return int(str(row[0])) if row else 0

    def search(self, query_vec: Embedding, k: int = 3) -> list[SearchResult]:
        """Nearest neighbours by cosine distance; similarity = 1 - distance."""
        rows = self.conn.execute(
            f"""
            SELECT doc_id, category, title, content, 1 - (embedding <=> %s) AS similarity
            FROM {self.table}
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            (query_vec, query_vec, k),
        ).fetchall()
        return [
            SearchResult(
                doc_id=str(doc_id),
                category=str(category),
                title=str(title),
                content=str(content),
                similarity=float(str(similarity)),
            )
            for doc_id, category, title, content, similarity in rows
        ]
