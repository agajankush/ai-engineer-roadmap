"""Day 02 - Cosine similarity, softmax and matrix multiply: Python loops vs NumPy.

Each operation is written twice:
  * a pure-Python version over lists (explicit loops, no NumPy), and
  * a vectorized NumPy version (broadcasting, axis reductions, `@`).

The script checks both versions give the same answer, then times them.

Run:
    uv run python day02_numpy/loops_vs_vectorized.py
    uv run python day02_numpy/loops_vs_vectorized.py --size 200 --repeat 3
"""

from __future__ import annotations

import argparse
import math
import timeit
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

Matrix = list[list[float]]
Vector = list[float]
FloatArray = NDArray[np.float64]


# --------------------------------------------------------------------------- #
# Cosine similarity
#   cos(a, b) = (a . b) / (||a|| * ||b||)
# --------------------------------------------------------------------------- #
def cosine_similarity_loop(a: Vector, b: Vector) -> float:
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    dot = norm_a = norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def cosine_similarity_matrix_loop(queries: Matrix, docs: Matrix) -> Matrix:
    """Similarity of every query row against every doc row -> (n_queries, n_docs)."""
    return [[cosine_similarity_loop(q, d) for d in docs] for q in queries]


def cosine_similarity_np(a: FloatArray, b: FloatArray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0.0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    return float(a @ b / denom)


def cosine_similarity_matrix_np(queries: FloatArray, docs: FloatArray) -> FloatArray:
    # Normalise each row to unit length (keepdims=True keeps shape (n, 1) so it
    # broadcasts across the columns), then one matmul gives all pairwise dots.
    q_norms = np.linalg.norm(queries, axis=1, keepdims=True)
    d_norms = np.linalg.norm(docs, axis=1, keepdims=True)
    if np.any(q_norms == 0) or np.any(d_norms == 0):
        raise ValueError("cosine similarity is undefined for a zero vector")
    result: FloatArray = (queries / q_norms) @ (docs / d_norms).T
    return result


# --------------------------------------------------------------------------- #
# Softmax
#   softmax(x)_i = exp(x_i - max(x)) / sum_j exp(x_j - max(x))
# Subtracting the max doesn't change the result but prevents exp() overflow.
# --------------------------------------------------------------------------- #
def softmax_loop(logits: Vector) -> Vector:
    if not logits:
        raise ValueError("softmax of an empty vector is undefined")
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


def softmax_rows_loop(logits: Matrix) -> Matrix:
    return [softmax_loop(row) for row in logits]


def softmax_np(logits: FloatArray, axis: int = -1) -> FloatArray:
    shifted = logits - logits.max(axis=axis, keepdims=True)
    exps = np.exp(shifted)
    result: FloatArray = exps / exps.sum(axis=axis, keepdims=True)
    return result


# --------------------------------------------------------------------------- #
# Matrix multiply
#   C[i][j] = sum_k A[i][k] * B[k][j]
# --------------------------------------------------------------------------- #
def matmul_loop(a: Matrix, b: Matrix) -> Matrix:
    n, k_a = len(a), len(a[0])
    k_b, m = len(b), len(b[0])
    if k_a != k_b:
        raise ValueError(f"shape mismatch: ({n}, {k_a}) @ ({k_b}, {m})")
    c = [[0.0] * m for _ in range(n)]
    for i in range(n):
        a_row, c_row = a[i], c[i]
        for k in range(k_a):  # i-k-j order: walks rows of B, friendlier to caches
            a_ik, b_row = a_row[k], b[k]
            for j in range(m):
                c_row[j] += a_ik * b_row[j]
    return c


def matmul_np(a: FloatArray, b: FloatArray) -> FloatArray:
    result: FloatArray = a @ b
    return result


# --------------------------------------------------------------------------- #
# Benchmark harness
# --------------------------------------------------------------------------- #
def best_time(fn: Callable[[], object], repeat: int) -> float:
    """Best-of-N wall time in seconds (min is the least noisy estimate)."""
    return min(timeit.repeat(fn, number=1, repeat=repeat))


def fmt(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:8.3f} s "
    if seconds >= 1e-3:
        return f"{seconds * 1e3:8.3f} ms"
    return f"{seconds * 1e6:8.1f} us"


def report(
    name: str, loop_fn: Callable[[], object], np_fn: Callable[[], object], repeat: int
) -> None:
    t_loop = best_time(loop_fn, repeat)
    t_np = best_time(np_fn, repeat)
    print(f"{name:<34} {fmt(t_loop)}   {fmt(t_np)}   {t_loop / t_np:9.1f}x")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Python loops vs NumPy vectorization.")
    parser.add_argument("--size", type=int, default=150, help="Matrix side length (default 150).")
    parser.add_argument("--dim", type=int, default=384, help="Embedding dimension (default 384).")
    parser.add_argument("--repeat", type=int, default=5, help="Timing repeats (default 5).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    n, dim = args.size, args.dim

    # Inputs: NumPy arrays plus identical plain-list copies for the loop versions.
    vec_a, vec_b = rng.standard_normal(dim), rng.standard_normal(dim)
    queries, docs = rng.standard_normal((n // 10 or 1, dim)), rng.standard_normal((n, dim))
    logits = rng.standard_normal((n, 1000)) * 10
    mat_a, mat_b = rng.standard_normal((n, n)), rng.standard_normal((n, n))

    lists = {
        name: arr.tolist()
        for name, arr in {
            "vec_a": vec_a, "vec_b": vec_b, "queries": queries, "docs": docs,
            "logits": logits, "mat_a": mat_a, "mat_b": mat_b,
        }.items()
    }  # fmt: skip

    # 1. Correctness: loop and NumPy results must agree.
    checks = {
        "cosine (vector)": np.isclose(
            cosine_similarity_loop(lists["vec_a"], lists["vec_b"]),
            cosine_similarity_np(vec_a, vec_b),
        ),
        "cosine (matrix)": np.allclose(
            cosine_similarity_matrix_loop(lists["queries"], lists["docs"]),
            cosine_similarity_matrix_np(queries, docs),
        ),
        "softmax": np.allclose(softmax_rows_loop(lists["logits"]), softmax_np(logits)),
        "softmax rows sum to 1": np.allclose(softmax_np(logits).sum(axis=1), 1.0),
        "matmul": np.allclose(matmul_loop(lists["mat_a"], lists["mat_b"]), matmul_np(mat_a, mat_b)),
    }
    print("Correctness")
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if not all(checks.values()):
        return 1

    # 2. Timing.
    print(f"\nTiming (best of {args.repeat}, dim={dim}, size={n})")
    print(f"{'operation':<34} {'python loop':>11}   {'numpy':>11}   {'speedup':>10}")
    print("-" * 74)
    report(
        f"cosine  vector ({dim},)",
        lambda: cosine_similarity_loop(lists["vec_a"], lists["vec_b"]),
        lambda: cosine_similarity_np(vec_a, vec_b),
        args.repeat,
    )
    report(
        f"cosine  {queries.shape} x {docs.shape}",
        lambda: cosine_similarity_matrix_loop(lists["queries"], lists["docs"]),
        lambda: cosine_similarity_matrix_np(queries, docs),
        args.repeat,
    )
    report(
        f"softmax {logits.shape}",
        lambda: softmax_rows_loop(lists["logits"]),
        lambda: softmax_np(logits),
        args.repeat,
    )
    report(
        f"matmul  {mat_a.shape} @ {mat_b.shape}",
        lambda: matmul_loop(lists["mat_a"], lists["mat_b"]),
        lambda: matmul_np(mat_a, mat_b),
        args.repeat,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
