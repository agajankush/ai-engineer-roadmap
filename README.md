# AI Engineer Roadmap

Daily hands-on exercises on the path to becoming an AI engineer. Each day lives in its own
folder (`dayNN_<topic>/`) and the log below tracks what was built and learned.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # create .venv and install dependencies
```

Common commands:

```bash
uv run python day01_typed_api_client/fetch_users.py   # run a script
uv run mypy .                                         # strict type check
uv run ruff check . && uv run ruff format .           # lint + format
uv add <package>                                      # add a dependency
```

## Projects

| Day | Folder | Summary |
| --- | ------ | ------- |
| 01 | [`day01_typed_api_client`](day01_typed_api_client/fetch_users.py) | Typed client for a public JSON API with dataclasses and error handling |
| 02 | [`day02_numpy`](day02_numpy/loops_vs_vectorized.py) | Cosine similarity, softmax and matmul: Python loops vs NumPy, timed |
| 03 | [`day03_pandas`](day03_pandas/pandas-cheat-sheet.md) | Pandas basics cheat sheet |
| 08 | [`day08_fasapiapp`](day08_fasapiapp/) | FastAPI app; token streaming endpoint load-tested with 100 concurrent clients |
| 09 | [`day09_postgres`](day09_postgres/) | TimescaleDB (Postgres 18) in Docker with pgvector; vector search basics |

---

## Daily Log

<!-- Copy this template for each new day, newest entry on top.

### Day NN — YYYY-MM-DD — <Topic>

**Goal:**
**What I built:**
**What I learned:**
-
**Blockers / questions:**
**Next:**
-->

### Day 09 — 2026-12-12 — Postgres, TimescaleDB and pgvector

**Goal:** Run TimescaleDB locally so I can learn pgvector.

**Setup** (`day09_postgres/docker/`):
- `docker-compose.yml` runs `timescale/timescaledb-ha:pg18` (PostgreSQL 18.7). The image
  ships with `timescaledb` 2.32, `vector` (pgvector) 0.8.7 and `vectorscale` 0.9.1.
- `init/01-extensions.sql` enables all three the first time the database is created.
- Credentials come from `docker/.env` (git-ignored); `.env.example` is the template.
- Exposed on port 5432. Only one container can use a host port at a time, so stop any other
  Postgres container first (`docker ps` shows what is running).

```powershell
cd day09_postgres/docker
Copy-Item .env.example .env    # first time only, then set a password
docker compose up -d
docker compose exec db psql -U postgres -d vectordb
```

**What I built:** `day09_postgres/pgvector_basics.py` connects with `psycopg` 3 and the
`pgvector` Python package and:
- stores 9 toy 3-d "embeddings" in a `vector(3)` column;
- runs top-k search with each distance operator: `<->` L2, `<=>` cosine distance,
  `<#>` negative inner product;
- checks that `1 - (a <=> b)` equals my NumPy cosine similarity from Day 02;
- creates an HNSW index (`vector_cosine_ops`) and uses `EXPLAIN` to show the planner
  using it.

**What I learned:**
- `<=>` returns cosine *distance*, not similarity; `ORDER BY ... LIMIT k` gives nearest first.
- `<#>` is the *negative* inner product, so ascending order still means "most similar first".
- An index's operator class must match the query operator: `vector_cosine_ops` ↔ `<=>`.
- On tiny tables Postgres skips the index; a sequential scan is cheaper there.
- `docker-entrypoint-initdb.d` scripts run only when the data volume is new
  (`docker compose down -v` resets it).

**RAG indexing - TrailPeak Gear support assistant:**
- Use case: a customer-support assistant for a made-up outdoor gear store. Customers ask
  questions; the app retrieves the matching help-centre articles to answer from.
- `day09_postgres/data/trailpeak_help_center.csv`: 30 articles (`doc_id, category, title,
  content`) covering shipping, returns, warranty, sizing, product care, orders and membership.
- `day09_postgres/app/insert_vectors.py`: loads and validates the CSV, embeds title + body
  with a local model (`BAAI/bge-small-en-v1.5` via `fastembed`, 384 dims, no API key),
  upserts into `support_articles` (`embedding vector(384)` + HNSW cosine index), then runs
  a test search.
- Re-running is safe: rows are upserted on `doc_id`. `--recreate` rebuilds the table.

```powershell
uv run python day09_postgres/app/insert_vectors.py
uv run python day09_postgres/app/insert_vectors.py --query "how long until I get my money back"
```

Test searches (top hit, cosine similarity):

| Question | Top article |
| --- | --- |
| Can I return hiking boots I already wore on a trail? | KB-008 Returning used or worn items (0.78) |
| my jacket isn't waterproof anymore | KB-021 Washing waterproof jackets (0.78) |
| how long until I get my money back | KB-010 Refund timing (0.82) |
| what size backpack do I need | KB-019 Backpack torso length (0.82) |

**Search 1,000 articles:**
- The code is split into `models.py` (dataclasses), `vector_store.py` (a `VectorStore` class
  with all the database code) and the scripts that use it.
- `generate_articles.py` keeps the 30 originals and adds 970 template-generated articles
  (25 products x 40 topics), written to `data/trailpeak_help_center_1000.csv`.
- `search.py` embeds a question and returns the top-k nearest articles. It runs interactively
  if no question is given.
- With 1,000 rows, embedding takes about 14 s on CPU and a search about 3 ms. `EXPLAIN` shows
  `Index Scan using support_articles_embedding_hnsw`.

```powershell
uv run python day09_postgres/app/generate_articles.py
uv run python day09_postgres/app/insert_vectors.py --csv day09_postgres/data/trailpeak_help_center_1000.csv --recreate
uv run python day09_postgres/app/search.py "my tent zipper broke" --k 5
```

**Next:**
- Retrieval + generation: embed the question, fetch the top-k articles, and have Claude
  answer only from them, citing the `doc_id`s.
- Try a `diskann` index from pgvectorscale.

### Day 08 — 2026-12-12 — FastAPI streaming and concurrency

**Goal:** Add a streaming endpoint that yields tokens one at a time, call it 100 times
concurrently with `httpx.AsyncClient`, and measure.

**What I built:**
- `GET /stream` in `day08_fasapiapp/app/app.py`: an async generator yields one word at a
  time as Server-Sent Events (`data: {...}` lines, ending with `data: [DONE]`), the
  format LLM APIs use. `?delay=` sets the seconds per token (default 0.05).
- `GET /stream-blocking`: the same thing with `time.sleep` instead of
  `await asyncio.sleep`, to show what blocking the event loop does.
- `day08_fasapiapp/stream_benchmark.py`: fires N concurrent requests with
  `asyncio.gather`, reads each stream line by line, and reports wall time, throughput,
  and p50/p95 of time-to-first-token (TTFT) and total time.

**Results** (35 tokens per response, 0.05 s per token, local server):

| Run | Wall time | Speedup vs sequential | TTFT p50 |
| --- | ---: | ---: | ---: |
| 100 concurrent, `/stream` | 2.4 s | ~94x | 251 ms |
| 10 concurrent, `/stream` | 2.0 s | 10x | 69 ms |
| 10 concurrent, `/stream-blocking` | 17.8 s | none (requests ran one after another) | 17.7 s |

**What I learned:**
- One request takes about 2 s; 100 at once also take about 2.4 s. While a request
  `await`s, the event loop serves the others.
- One blocking call inside `async def` stalls every request on the server: 10
  "concurrent" requests took 10x as long.
- TTFT is what a chat user feels. It rose from ~70 ms to ~250 ms at 100 clients as the
  single event loop got busier.
- `httpx` allows 100 connections per client by default; raise `httpx.Limits` for more.

**Try it:**
```bash
cd day08_fasapiapp
uv run python main.py                                  # terminal 1
uv run python stream_benchmark.py                      # terminal 2
uv run python stream_benchmark.py -n 10 --path /stream-blocking
```

### Day 03 — 2026-11-29 — Pandas basics

**Goal:** Learn the core pandas workflow.

**Notes:** [Pandas cheat sheet](day03_pandas/pandas-cheat-sheet.md). It covers creating and
loading DataFrames (CSV, Parquet, Excel), inspecting data, filtering, adding and removing
columns, merging and concatenating, handling nulls, `groupby` and pivot tables, rolling,
rank and shift, and the PyArrow backend.

### Day 02 — 2026-11-28 — NumPy fundamentals

**Goal:** Learn NumPy basics, then implement cosine similarity, softmax and matrix multiply
with and without loops and time both.

**What I learned:**
- NumPy array basics and indexing.
- Vectorization vs. Python loops.
- Matrix multiplication, axis operations (`axis=`, `keepdims=True`) and random sampling
  (`np.random.default_rng(seed)`).
- Broadcasting: arithmetic between arrays of different shapes, e.g. dividing a `(n, d)`
  matrix by its `(n, 1)` row norms.

**What I built:**
- `day02_numpy/loops_vs_vectorized.py` — each operation written twice (pure Python lists
  vs NumPy), a correctness check that both agree (`np.allclose`), and a best-of-N timer.
  - **Cosine similarity:** single vectors, plus a query-vs-corpus matrix done by
    normalising rows with broadcasting and then a single `@`.
  - **Softmax:** numerically stable (subtract the max before `exp`), row-wise via `axis=-1`.
  - **Matmul:** triple loop in i-k-j order vs `a @ b`.

**Results** (best of 5, dim=384, size=150, on my machine):

| Operation | Python loop | NumPy | Speedup |
| --- | ---: | ---: | ---: |
| cosine, one vector pair (384,) | 39.6 µs | 6.1 µs | 6.5x |
| cosine, (15, 384) vs (150, 384) | 95.1 ms | 336.8 µs | 282x |
| softmax (150, 1000) | 23.8 ms | 4.6 ms | 5.2x |
| matmul (150, 150) @ (150, 150) | 205.1 ms | 307.6 µs | 667x |

**Takeaways:**
- The speedup grows with how much work happens per Python-level call. On one small vector,
  NumPy's per-call overhead eats most of the gain. Matmul, with O(n³) work in one
  call to optimized BLAS, gains the most.
- Softmax gains least: the time is mostly spent in `exp`, which costs about the same per
  element either way.
- Batch the work: computing a whole similarity matrix with one `@` beats looping over pairs.
- Always check the fast version against the simple one before trusting the timing.

**Try it:**
```bash
uv run python day02_numpy/loops_vs_vectorized.py
uv run python day02_numpy/loops_vs_vectorized.py --size 300 --dim 768 --repeat 3
```

**Next:**
- Look at how matmul time grows with size (O(n³)) for loops vs NumPy.

### Day 01 — 2026-11-27 — Typed JSON API client

**Goal:** Call a public JSON API, parse the response into typed data classes, and handle errors cleanly.

**What I built:**
- `day01_typed_api_client/fetch_users.py` — fetches users from
  [JSONPlaceholder](https://jsonplaceholder.typicode.com/users) with `httpx`.
- Frozen, slotted dataclasses (`User`, `Address`, `Geo`, `Company`) each with a
  `from_json` classmethod that validates every field and reports the exact failing path
  (e.g. `users[3].address.geo.lat: expected str, got NoneType`).
- An error hierarchy rooted at `ApiError`: `ApiConnectionError`, `ApiStatusError`,
  `ApiDecodeError`, `ApiSchemaError` — callers catch one base class, or a specific one.
- A small CLI: `--user-id N` for a single user, `--base-url` to point elsewhere.
  Exit codes: `0` ok, `1` API/parse error, `2` HTTP status error.
- Project managed with `uv`; `mypy --strict` and `ruff` configured in `pyproject.toml`.

**What I learned:**
- `response.json()` returns `Any` — treat it as `object` and narrow with `isinstance`
  so the type checker actually protects you.
- `bool` is a subclass of `int` in Python; reject it explicitly when validating ints.
- Wrapping library exceptions (`raise ... from exc`) keeps the original traceback while
  giving callers a stable, domain-specific error type.
- `typing.Self` makes `from_json` classmethods type-correct for subclasses.

**Try it:**
```bash
uv run python day01_typed_api_client/fetch_users.py
uv run python day01_typed_api_client/fetch_users.py --user-id 999    # 404 -> exit 2
uv run python day01_typed_api_client/fetch_users.py --base-url http://localhost:1  # connection error
```

**Next:**
- Swap hand-written validation for Pydantic and compare.
- Add retries with exponential backoff and unit tests with mocked responses.
