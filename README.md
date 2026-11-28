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
