"""Compare IVFFlat build time and recall between two pgvector builds.

    python emeans_bench.py load              # create the table once
    python emeans_bench.py run <variant>     # build indexes with the installed pgvector
    python emeans_bench.py report <a> <b>    # markdown comparison of two runs

Data is clustered Gaussian; ground truth is exact search in numpy.
"""

import json
import sys
import time

import numpy as np
import psycopg

ROWS = 200_000
QUERIES = 500
DIMENSIONS = 128
CLUSTERS = 2_000
TOP_K = 10
BUILDS = 2
CONFIGS = [
    ("vector_l2_ops", 100),
    ("vector_l2_ops", 1000),
    ("vector_cosine_ops", 1000),
]
PROBES = [1, 4, 16]


def dataset():
    rng = np.random.default_rng(42)
    centers = rng.normal(size=(CLUSTERS, DIMENSIONS)).astype(np.float32)
    scales = rng.uniform(0.3, 1.0, size=CLUSTERS).astype(np.float32)
    labels = rng.integers(CLUSTERS, size=ROWS + QUERIES)
    noise = rng.normal(size=(ROWS + QUERIES, DIMENSIONS)).astype(np.float32)
    points = centers[labels] + noise * scales[labels, None]
    return points[:ROWS], points[ROWS:]


def literal(v):
    return "[" + ",".join(f"{x:.6g}" for x in v) + "]"


def connect():
    return psycopg.connect("dbname=postgres", autocommit=True)


def load():
    data, _ = dataset()
    with connect() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("DROP TABLE IF EXISTS items")
        conn.execute(f"CREATE TABLE items (id int PRIMARY KEY, embedding vector({DIMENSIONS}))")
        with conn.cursor().copy("COPY items (id, embedding) FROM STDIN") as copy:
            for i, v in enumerate(data):
                copy.write_row((i, literal(v)))
        conn.execute("VACUUM ANALYZE items")


def truth(data, queries, opclass):
    if opclass == "vector_cosine_ops":
        data = data / np.linalg.norm(data, axis=1, keepdims=True)
        scores = -(queries / np.linalg.norm(queries, axis=1, keepdims=True)) @ data.T
    else:
        scores = (data * data).sum(axis=1)[None, :] - 2 * queries @ data.T
    return np.argpartition(scores, TOP_K, axis=1)[:, :TOP_K]


def run(variant):
    data, queries = dataset()
    results = []
    with connect() as conn:
        conn.execute("SET maintenance_work_mem = '4GB'")
        conn.execute("SET max_parallel_maintenance_workers = 0")
        for opclass, lists in CONFIGS:
            operator = "<=>" if opclass == "vector_cosine_ops" else "<->"
            expected = truth(data, queries, opclass)
            seconds = []
            for _ in range(BUILDS):
                conn.execute("DROP INDEX IF EXISTS items_embedding_idx")
                start = time.perf_counter()
                conn.execute(f"CREATE INDEX items_embedding_idx ON items USING ivfflat (embedding {opclass}) WITH (lists = {lists})")
                seconds.append(time.perf_counter() - start)

            recall = {}
            for probes in PROBES:
                conn.execute(f"SET ivfflat.probes = {probes}")
                hits = 0
                for q, want in zip(queries, expected):
                    rows = conn.execute(
                        f"SELECT id FROM items ORDER BY embedding {operator} %s::vector LIMIT {TOP_K}",
                        (literal(q),),
                    ).fetchall()
                    hits += len({r[0] for r in rows} & set(want.tolist()))
                recall[probes] = hits / (QUERIES * TOP_K)

            result = {"opclass": opclass, "lists": lists, "build_seconds": min(seconds), "recall": recall}
            print(json.dumps(result), flush=True)
            results.append(result)
        conn.execute("DROP INDEX IF EXISTS items_embedding_idx")

    with open(f"{variant}.json", "w") as f:
        json.dump(results, f)


def report(before, after):
    runs = []
    for name in (before, after):
        with open(f"{name}.json") as f:
            runs.append(json.load(f))

    header = " | ".join(f"recall@{TOP_K} p={p}" for p in PROBES)
    print(f"Rows: {ROWS:,} x {DIMENSIONS} dims, {CLUSTERS:,} true clusters, {QUERIES} queries. "
          f"Build time is the best of {BUILDS}, single worker.\n")
    print(f"| index | build | {header} |")
    print("|---|---|" + "---|" * len(PROBES))
    for a, b in zip(*runs):
        label = f"{a['opclass']}, lists={a['lists']}"
        recalls = " | ".join(f"{a['recall'][str(p)]:.3f} → {b['recall'][str(p)]:.3f}" for p in PROBES)
        speedup = a["build_seconds"] / b["build_seconds"]
        print(f"| {label} | {a['build_seconds']:.1f}s → {b['build_seconds']:.1f}s ({speedup:.1f}x) | {recalls} |")
    print(f"\nEach cell is {before} → {after}.")


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "load":
        load()
    elif command == "run":
        run(sys.argv[2])
    else:
        report(sys.argv[2], sys.argv[3])
