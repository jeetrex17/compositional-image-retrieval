"""Measure warm in-memory positive top-ten retrieval for spatial indexes."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .relation_index import RelationIndex
from .relation_postings import CategoryPostings, SpatialPostings


def _run(method, idx, queries, repeats):
    strategies = {}
    report = {}
    for name, cls in (("category", CategoryPostings), ("spatial", SpatialPostings)):
        start = perf_counter_ns()
        engine = cls.build(idx, method)
        build_ms = (perf_counter_ns() - start) / 1e6
        strategies[name] = engine
        report[name] = dict(
            build_ms=build_ms,
            accelerator_bytes=engine.nbytes,
            rank_only_bytes=engine.nbytes
            + (idx.nbytes(method) if name == "category" else 0),
            with_boxes_bytes=engine.nbytes + idx.nbytes(method),
        )
    for q in queries:
        expected = idx.scores(*q, method)
        ids = np.argsort(-expected, kind="stable")
        ids = ids[expected[ids] > 0][:10]
        for engine in strategies.values():
            got, scores = engine.top(*q, 10)
            if not (np.array_equal(got, ids) and np.array_equal(scores, expected[ids])):
                raise ValueError(f"Top ten differs from the reference scorer for {q}")
    samples = {k: [] for k in strategies}
    rng = np.random.default_rng(2026)
    conditions = [(k, q) for k in strategies for q in queries]
    for _ in range(repeats):
        for i in rng.permutation(len(conditions)):
            k, q = conditions[i]
            start = perf_counter_ns()
            ids, scores = strategies[k].top(*q, 10)
            # Materialize owned IDs and scores equally on both paths.
            ids.copy()
            scores.copy()
            samples[k].append((perf_counter_ns() - start) / 1000)
    for k, values in samples.items():
        report[k].update(
            median_us=float(np.median(values)),
            p95_us=float(np.percentile(values, 95)),
            calls=len(values),
        )
    report["p95_speedup"] = report["category"]["p95_us"] / report["spatial"]["p95_us"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.output.exists():
        parser.error("A positive repeat count and a new output file are required.")
    idx = RelationIndex.load(args.index)
    lines = args.queries.read_bytes()
    queries = [
        tuple(q[k] for k in ("subject", "relation", "object"))
        for q in (json.loads(line) for line in lines.splitlines())
    ]
    if not queries:
        parser.error("Supply at least one query.")
    report = dict(
        images=len(idx.image_ids),
        queries=len(queries),
        repeats=args.repeats,
        query_sha256=hashlib.sha256(lines).hexdigest(),
        numpy=np.__version__,
        platform=platform.platform(),
        python=platform.python_version(),
        seed=2026,
        timing="Randomly interleaved warm calls; includes copied positive top-ten IDs and scores. Excludes image I/O, boxes and HTTP.",
        storage="Numeric serving arrays; shared gallery identifiers, label dictionaries, runtime and build scratch excluded.",
        methods={m: _run(m, idx, queries, args.repeats) for m in ("regions", "pairs")},
    )
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report["methods"], indent=2))


if __name__ == "__main__":
    main()
