"""Measure server-side vector search using disposable Docker containers and synthetic data."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import monotonic, perf_counter, sleep
from uuid import uuid4

import numpy as np
import psycopg
import requests


POSTGRES = "pgvector/pgvector:0.8.0-pg17@sha256:40b404964359299eefdd5f8518facf1886c562848cf4de13b6eaf91cb70c2b87"
QDRANT = "qdrant/qdrant:v1.14.1@sha256:419d72603f5346ee22ffc4606bdb7beb52fcb63077766fab678e6622ba247366"
ROWS, DIM, QUERIES, K, GROUPS, SEED = 5000, 96, 60, 10, 5, 20261202
REPEATS = 3


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


@contextmanager
def container(image, port, network, *options):
    cid = docker("run", "-d", "--rm", "--network", network, "--cpus=2", "--memory=1g",
                 "-p", f"127.0.0.1::{port}", *options, image)
    try:
        endpoint = docker("port", cid, f"{port}/tcp")
        yield int(endpoint.split(":")[-1])
    finally:
        docker("rm", "-f", "-v", cid)


def wait_until(probe, *, seconds=120):
    deadline = monotonic() + seconds
    while monotonic() < deadline:
        if result := probe():
            return result
        sleep(0.25)
    raise RuntimeError(f"Timed out waiting for {probe.__name__}")


def dataset():
    rng = np.random.default_rng(SEED)
    values = rng.standard_normal((ROWS + QUERIES, DIM), dtype=np.float32)
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    docs, queries = values[:ROWS], values[ROWS:]
    scores = queries @ docs.T
    ids = np.arange(ROWS)
    gold = {}
    for filtered in (False, True):
        for i in range(QUERIES):
            allowed = ids[ids % GROUPS == i % GROUPS] if filtered else ids
            top = np.argsort(-scores[i, allowed], kind="stable")[:K]
            gold[filtered, i] = set(allowed[top])
    return docs, queries, gold


def measure(search, queries, gold):
    results = {}
    for filtered in (False, True):
        times, recall = [], []
        for iteration in range(1 + REPEATS):
            for i, query in enumerate(queries):
                started = perf_counter()
                ids = search(query, i % GROUPS if filtered else None)
                elapsed = (perf_counter() - started) * 1000
                if len(set(ids)) != K or len(ids) != K or any(
                    not 0 <= j < ROWS or (filtered and j % GROUPS != i % GROUPS) for j in ids
                ):
                    raise ValueError(f"Invalid top-{K} for query {i}")
                if iteration:
                    times.append(elapsed)
                    recall.append(len(set(ids) & gold[filtered, i]) / K)
        results["filtered" if filtered else "unfiltered"] = {
            "recall_at_10": round(float(np.mean(recall)), 4),
            "p50_ms": round(float(np.percentile(times, 50)), 3),
            "p95_ms": round(float(np.percentile(times, 95)), 3),
            "samples": len(times),
        }
    return results


def pg_run(port, docs, queries, gold):
    def connect():
        try:
            return psycopg.connect(host="127.0.0.1", port=port, user="postgres",
                                   dbname="postgres", autocommit=True, connect_timeout=2)
        except psycopg.OperationalError:
            return None

    with wait_until(connect) as conn:
        started = perf_counter()
        conn.execute("CREATE EXTENSION vector")
        conn.execute(f"CREATE TABLE points (id integer PRIMARY KEY, grp integer, v vector({DIM}))")
        with conn.cursor().copy("COPY points (id, grp, v) FROM STDIN") as copy:
            for i, vector in enumerate(docs):
                copy.write_row((i, i % GROUPS, json.dumps(vector.tolist())))
        conn.execute("CREATE INDEX neighbors ON points USING hnsw (v vector_ip_ops) "
                     "WITH (m=16, ef_construction=100)")
        conn.execute("ANALYZE points")
        setup = perf_counter() - started
        conn.execute("SET hnsw.ef_search = 64")
        conn.execute("SET hnsw.iterative_scan = strict_order")
        conn.execute("SET enable_seqscan = off")
        def statement(query, group):
            where = "" if group is None else " WHERE grp = %s"
            args = [] if group is None else [group]
            return f"SELECT id FROM points{where} ORDER BY v <#> %s::vector LIMIT {K}", [
                *args, json.dumps(query.tolist())]

        plans = {}
        for label, group in (("unfiltered", None), ("filtered", 0)):
            sql, params = statement(queries[0], group)
            plan = "\n".join(row[0] for row in conn.execute(
                "EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF) " + sql, params))
            if "Index Scan using neighbors" not in plan:
                raise RuntimeError(plan)
            plans[label] = plan

        def search(query, group):
            return [row[0] for row in conn.execute(*statement(query, group))]

        return {"setup_and_load_s": round(setup, 3), "plans": plans,
                "postgres_version": conn.execute("SHOW server_version").fetchone()[0],
                "pgvector_version": conn.execute(
                    "SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0],
                "modes": measure(search, queries, gold)}


def qdrant_run(port, docs, queries, gold):
    base = f"http://127.0.0.1:{port}"
    with requests.Session() as session:
        session.trust_env = False
        def call(method, path, body=None):
            response = session.request(method, base + path, json=body, timeout=30)
            if not response.ok:
                raise requests.HTTPError(f"{response.status_code} {path}: {response.text[:800]}")
            return response.json()

        def ready():
            try:
                return call("GET", "/")
            except requests.RequestException:
                return None

        version = wait_until(ready)["version"]
        path = "/collections/points"
        started = perf_counter()
        call("PUT", path, {"vectors": {"size": DIM, "distance": "Dot"},
                          "optimizers_config": {"indexing_threshold": 0, "default_segment_number": 1},
                          "hnsw_config": {"m": 16, "ef_construct": 100, "full_scan_threshold": 10}})
        call("PUT", path + "/index?wait=true", {"field_name": "grp", "field_schema": "integer"})
        for start in range(0, ROWS, 250):
            batch = [{"id": i, "vector": docs[i].tolist(), "payload": {"grp": i % GROUPS}}
                     for i in range(start, min(start + 250, ROWS))]
            call("PUT", path + "/points?wait=true", {"points": batch})
        call("PATCH", path, {"optimizers_config": {"indexing_threshold": 1}})

        def indexed():
            info = call("GET", path)["result"]
            return info if (info["status"] == "green" and info["indexed_vectors_count"] == ROWS) else None

        info = wait_until(indexed)
        setup = perf_counter() - started
        def search(query, group):
            body = {"query": query.tolist(), "limit": K, "params": {"hnsw_ef": 64, "exact": False},
                    "with_payload": False, "with_vector": False}
            if group is not None:
                body["filter"] = {"must": [{"key": "grp", "match": {"value": group}}]}
            return [p["id"] for p in call("POST", path + "/points/query", body)["result"]["points"]]

        return {"setup_and_load_s": round(setup, 3), "version": version,
                "indexed_vectors": info["indexed_vectors_count"], "segments": info["segments_count"],
                "modes": measure(search, queries, gold)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    docs, queries, gold = dataset()
    result = {"seed": SEED, "rows": ROWS, "dimension": DIM, "queries": QUERIES, "k": K,
              "groups": GROUPS, "measured_passes": REPEATS, "python": platform.python_version(),
              "architecture": platform.machine(), "numpy": np.__version__, "psycopg": psycopg.__version__,
              "requests": requests.__version__, "corpus_sha256": hashlib.sha256(docs.tobytes()).hexdigest(),
              "queries_sha256": hashlib.sha256(queries.tobytes()).hexdigest(),
              "docker_vm": docker("info", "--format", "{{.ServerVersion}} {{.Architecture}} {{.NCPU}} {{.MemTotal}}")}
    network = "rag-benchmark-" + uuid4().hex
    docker("network", "create", network)
    try:
        for image, port, runner, options in [
            (POSTGRES, 5432, pg_run, ["-e", "POSTGRES_HOST_AUTH_METHOD=trust"]),
            (QDRANT, 6333, qdrant_run, ["-e", "QDRANT__TELEMETRY_DISABLED=true"]),
        ]:
            with container(image, port, network, *options) as local:
                name = image.split("@")[0]
                result[name] = runner(local, docs, queries, gold)
                result[name]["image_digest"] = docker("image", "inspect", "--format",
                                                       "{{index .RepoDigests 0}}", image)
    finally:
        docker("network", "rm", network)
    report = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
