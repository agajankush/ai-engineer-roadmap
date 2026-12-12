"""Call the /stream endpoint N times concurrently with httpx.AsyncClient and measure.

Start the server first (in another terminal):
    uv run python main.py

Then:
    uv run python stream_benchmark.py                        # 100 concurrent calls to /stream
    uv run python stream_benchmark.py -n 10 --path /stream-blocking

For each request it records:
  * TTFT  - time to first token (what a chat user feels as "responsiveness")
  * total - time until the stream finished
  * tokens received
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass

import httpx


@dataclass(frozen=True, slots=True)
class StreamResult:
    request_id: int
    ttft: float | None  # None if no token arrived
    total: float
    tokens: int
    text: str
    error: str | None = None


async def stream_once(
    client: httpx.AsyncClient, request_id: int, path: str, delay: float
) -> StreamResult:
    start = time.perf_counter()
    ttft: float | None = None
    tokens: list[str] = []
    try:
        async with client.stream("GET", path, params={"delay": delay}) as response:
            response.raise_for_status()
            # SSE: every event is a line starting with "data: ", events end with a blank line.
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line.removeprefix("data: ")
                if data == "[DONE]":
                    break
                if ttft is None:
                    ttft = time.perf_counter() - start
                tokens.append(json.loads(data)["token"])
    except (httpx.HTTPError, json.JSONDecodeError, KeyError) as exc:
        return StreamResult(
            request_id, ttft, time.perf_counter() - start, len(tokens), "".join(tokens),
            error=f"{type(exc).__name__}: {exc}",
        )  # fmt: skip
    return StreamResult(request_id, ttft, time.perf_counter() - start, len(tokens), "".join(tokens))


def percentile(values: list[float], pct: int) -> float:
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[pct - 1]


def summarize(label: str, values: list[float]) -> str:
    return (
        f"{label:<6} min {min(values) * 1e3:7.1f} ms   "
        f"p50 {percentile(values, 50) * 1e3:7.1f} ms   "
        f"p95 {percentile(values, 95) * 1e3:7.1f} ms   "
        f"max {max(values) * 1e3:7.1f} ms"
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description="Concurrent streaming benchmark.")
    parser.add_argument("-n", "--requests", type=int, default=100, help="Concurrent requests.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--path", default="/stream", help="/stream or /stream-blocking")
    parser.add_argument("--delay", type=float, default=0.05, help="Server delay per token (s).")
    args = parser.parse_args()

    # httpx allows 100 connections by default; raise the limit so no request waits for a slot.
    limits = httpx.Limits(max_connections=args.requests, max_keepalive_connections=args.requests)
    timeout = httpx.Timeout(120.0, connect=10.0)

    async with httpx.AsyncClient(base_url=args.base_url, limits=limits, timeout=timeout) as client:
        # Warm-up request so connection setup / first-import costs don't skew the numbers.
        warmup = await stream_once(client, -1, args.path, args.delay)
        if warmup.error:
            print(f"Warm-up failed - is the server running at {args.base_url}?\n  {warmup.error}")
            return 1

        print(f"Firing {args.requests} concurrent requests at {args.base_url}{args.path} ...")
        wall_start = time.perf_counter()
        results = await asyncio.gather(
            *(stream_once(client, i, args.path, args.delay) for i in range(args.requests))
        )
        wall = time.perf_counter() - wall_start

    ok = [r for r in results if r.error is None and r.ttft is not None]
    failed = [r for r in results if r.error is not None]
    total_tokens = sum(r.tokens for r in ok)

    print(f"\nRequests   {len(ok)} ok, {len(failed)} failed")
    print(f"Tokens     {total_tokens} total ({warmup.tokens} per request)")
    print(f"Wall time  {wall:.2f} s for all {args.requests} requests")
    print(f"Throughput {total_tokens / wall:,.0f} tokens/s, {len(ok) / wall:.1f} requests/s")
    if ok:
        sequential = sum(r.total for r in ok)
        print(
            f"Sequential would take ~{sequential:.1f} s"
            f" -> concurrency speedup {sequential / wall:.1f}x"
        )
        print()
        print(summarize("TTFT", [r.ttft for r in ok if r.ttft is not None]))
        print(summarize("total", [r.total for r in ok]))
        if any(r.text != warmup.text for r in ok):
            print("\nWARNING: some responses differ from the warm-up response.")
    for r in failed[:5]:
        print(f"  request {r.request_id}: {r.error}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
