"""Compare IVFFlat clustering between two pgvector builds.

    python emeans_bench.py load              # create the tables once
    python emeans_bench.py run <variant>     # build indexes with the installed pgvector
    python emeans_bench.py report <a> <b>    # markdown comparison of two runs

pgvector must be compiled with -DIVFFLAT_BENCH -DIVFFLAT_KMEANS_DEBUG so each
build reports its clustering time and inertia (sum of distances from every row
to its list center). Ground truth for recall is exact search in numpy.
"""

import json
import re
import statistics
import sys
import time

import numpy as np
import psycopg

ROWS = 200_000
QUERIES = 500
DIMENSIONS = 128
TOP_K = 10
BUILDS = 3
PROBES = [1, 4, 16]
CONFIGS = [
    ("vector_l2_ops", 100),
    ("vector_l2_ops", 1000),
    ("vector_l2_ops", 2000),
    ("vector_cosine_ops", 1000),
]


def clustered(rng):
    """2,000 Gaussian blobs of varying spread"""
    centers = rng.normal(size=(2_000, DIMENSIONS))
    scales = rng.uniform(0.3, 1.0, size=2_000)
    labels = rng.integers(2_000, size=ROWS + QUERIES)
    noise = rng.normal(size=(ROWS + QUERIES, DIMENSIONS))
    return centers[labels] + noise * scales[labels, None]


def embedding_like(rng):
    """No clear clusters; power-law spectrum in a random basis, like real embeddings"""
    spectrum = np.arange(1, DIMENSIONS + 1) ** -0.7
    basis, _ = np.linalg.qr(rng.normal(size=(DIMENSIONS, DIMENSIONS)))
    return (rng.normal(size=(ROWS + QUERIES, DIMENSIONS)) * spectrum) @ basis


DATASETS = {"clustered": clustered, "embedding_like": embedding_like}


def dataset(name):
    points = DATASETS[name](np.random.default_rng(42)).astype(np.float32)
    return points[:ROWS], points[ROWS:]


def literal(v):
    return "[" + ",".join(f"{x:.6g}" for x in v) + "]"


def connect():
    return psycopg.connect("dbname=postgres", autocommit=True)


def load():
    with connect() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        for name in DATASETS:
            data, _ = dataset(name)
            conn.execute(f"DROP TABLE IF EXISTS {name}")
            conn.execute(f"CREATE TABLE {name} (id int PRIMARY KEY, embedding vector({DIMENSIONS}))")
            with conn.cursor().copy(f"COPY {name} (id, embedding) FROM STDIN") as copy:
                for i, v in enumerate(data):
                    copy.write_row((i, literal(v)))
            conn.execute(f"VACUUM ANALYZE {name}")


def truth(data, queries, opclass):
    if opclass == "vector_cosine_ops":
        data = data / np.linalg.norm(data, axis=1, keepdims=True)
        scores = -(queries / np.linalg.norm(queries, axis=1, keepdims=True)) @ data.T
    else:
        scores = (data * data).sum(axis=1)[None, :] - 2 * queries @ data.T
    return np.argpartition(scores, TOP_K, axis=1)[:, :TOP_K]


def build(conn, table, opclass, lists):
    """Build the index once, returning wall time, clustering time and inertia"""
    notices = []

    def collect(diagnostic):
        notices.append(diagnostic.message_primary)

    conn.execute(f"DROP INDEX IF EXISTS {table}_idx")
    conn.add_notice_handler(collect)
    start = time.perf_counter()
    conn.execute(f"CREATE INDEX {table}_idx ON {table} USING ivfflat (embedding {opclass}) WITH (lists = {lists})")
    seconds = time.perf_counter() - start
    conn.remove_notice_handler(collect)

    text = "\n".join(notices)
    kmeans_ms = float(re.search(r"k-means: ([\d.]+) ms", text).group(1))
    inertia = float(re.search(r"inertia: ([\d.e+-]+)", text).group(1))
    return seconds, kmeans_ms / 1000, inertia


def recall(conn, table, operator, queries, expected):
    hits = 0
    for q, want in zip(queries, expected):
        rows = conn.execute(
            f"SELECT id FROM {table} ORDER BY embedding {operator} %s::vector LIMIT {TOP_K}",
            (literal(q),),
        ).fetchall()
        hits += len({r[0] for r in rows} & set(want.tolist()))
    return hits / (len(queries) * TOP_K)


def run(variant):
    results = []
    with connect() as conn:
        # Windows caps this just under 2GB
        conn.execute("SET maintenance_work_mem = '2047MB'")
        conn.execute("SET max_parallel_maintenance_workers = 0")
        conn.execute("SET client_min_messages = info")
        for table in DATASETS:
            data, queries = dataset(table)
            for opclass, lists in CONFIGS:
                operator = "<=>" if opclass == "vector_cosine_ops" else "<->"
                builds = [build(conn, table, opclass, lists) for _ in range(BUILDS)]
                expected = truth(data, queries, opclass)
                recalls = {}
                for probes in PROBES:
                    conn.execute(f"SET ivfflat.probes = {probes}")
                    recalls[probes] = recall(conn, table, operator, queries, expected)

                result = {
                    "dataset": table,
                    "opclass": opclass,
                    "lists": lists,
                    "build_seconds": statistics.median(b[0] for b in builds),
                    "kmeans_seconds": statistics.median(b[1] for b in builds),
                    "inertia": statistics.median(b[2] for b in builds),
                    "recall": recalls,
                }
                print(json.dumps(result), flush=True)
                results.append(result)
            conn.execute(f"DROP INDEX IF EXISTS {table}_idx")

    with open(f"{variant}.json", "w") as f:
        json.dump(results, f)


def report(before, after):
    runs = []
    for name in (before, after):
        with open(f"{name}.json") as f:
            runs.append(json.load(f))

    print(f"{ROWS:,} rows × {DIMENSIONS} dims per dataset, {QUERIES} queries, recall@{TOP_K}. "
          f"Times and inertia are medians of {BUILDS} builds, single worker. "
          f"Each cell is {before} → {after}; inertia change below 0 means tighter lists.\n")
    print("| dataset | index | clustering | whole build | inertia | " + " | ".join(f"recall p={p}" for p in PROBES) + " |")
    print("|---|---|---|---|---|" + "---|" * len(PROBES))
    for a, b in zip(*runs):
        recalls = " | ".join(f"{a['recall'][str(p)]:.3f} → {b['recall'][str(p)]:.3f}" for p in PROBES)
        print(
            f"| {a['dataset']} | {a['opclass'].removesuffix('_ops')}, {a['lists']} lists "
            f"| {a['kmeans_seconds']:.2f}s → {b['kmeans_seconds']:.2f}s ({a['kmeans_seconds'] / b['kmeans_seconds']:.1f}×) "
            f"| {a['build_seconds']:.1f}s → {b['build_seconds']:.1f}s "
            f"| {100 * (b['inertia'] - a['inertia']) / abs(a['inertia']):+.2f}% | {recalls} |"
        )


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "load":
        load()
    elif command == "run":
        run(sys.argv[2])
    else:
        report(sys.argv[2], sys.argv[3])
