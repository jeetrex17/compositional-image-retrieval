"""Time identical exact scene searches across gallery sizes on a fixed CPU workload."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np

from .scene_index import SceneIndex, SceneQuery


def _chain(labels, directions):
    names = "abcd"[: len(labels)]
    return dict(
        objects=dict(zip(names, labels, strict=True)),
        relations=[[names[i], d, names[i + 1]] for i, d in enumerate(directions)],
    )


def _between(center, anchor):
    return dict(
        objects={"m": center, "a": anchor, "b": anchor},
        relations=[["m", "between", "a", "b"]],
    )


# Fixed before running the expanded-gallery evaluation. These are example scenes,
# not a sample from user traffic. Cover repeated and distinct roles, horizontal
# and vertical directions, the demo queries and one four-variable query.
CASES = (
    _chain(("dog", "person", "bicycle"), ("left", "left")),
    _between("cup", "bottle"),
    _between("person", "car"),
    _chain(("chair", "person", "dining table"), ("left", "above")),
    _chain(("bottle", "cup", "bowl"), ("right", "below")),
    _chain(("umbrella", "person", "handbag"), ("above", "left")),
    _chain(("car", "person", "car"), ("left", "above")),
    _chain(("dog", "person", "chair", "dining table"), ("right", "above", "left")),
)


def _response(index, query, exhaustive):
    hits = index.search(query, limit=10, exhaustive=exhaustive)
    # Both paths serialize identical IDs, float scores and indexed witness boxes.
    return json.dumps([asdict(h) for h in hits], separators=(",", ":")).encode()


def _summary(samples):
    return dict(
        n=len(samples),
        median_ms=float(np.median(samples)),
        p95_ms=float(np.percentile(samples, 95)),
    )


def _memory(index, path):
    string_containers = (index.image_ids, index.labels)
    strings = [v for group in string_containers for v in group]
    return dict(
        region_bytes=index.region_nbytes,
        posting_bytes=index.posting_nbytes,
        id_and_label_utf8_bytes=sum(len(v.encode()) for v in strings),
        python_string_headers_and_payload_bytes=sum(sys.getsizeof(v) for v in strings),
        archive_bytes=path.stat().st_size,
    )


def _measure(index, repeats):
    queries = [SceneQuery.from_dict(s) for s in CASES]
    expected = [_response(index, q, True) for q in queries]
    for q, reference in zip(queries, expected, strict=True):
        if _response(index, q, False) != reference:
            raise ValueError("The indexed top ten differed from the exhaustive search.")
    times = np.empty((2, len(queries), repeats))
    rng = np.random.default_rng(2026)
    for repeat in range(repeats):
        for method, q in rng.permutation(
            [(m, i) for m in range(2) for i in range(len(queries))]
        ):
            start = perf_counter_ns()
            response = _response(index, queries[q], bool(method))
            times[method, q, repeat] = (perf_counter_ns() - start) / 1e6
            if response != expected[q]:
                raise ValueError("Query result changed during the timed runs.")
    methods = ("pruned", "exhaustive")
    per_query = []
    for i, payload in enumerate(expected):
        results = json.loads(payload)
        per_query.append(
            dict(
                query=CASES[i],
                hits=len(results),
                top_ids=[r["image_id"] for r in results],
                response_sha256=hashlib.sha256(payload).hexdigest(),
                timings={m: _summary(times[j, i]) for j, m in enumerate(methods)},
            )
        )
    return per_query, {m: _summary(times[j].ravel()) for j, m in enumerate(methods)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=12)
    args = p.parse_args(argv)
    if args.repeats < 1 or args.output.exists():
        p.error("Require a positive number of repeats and a fresh output path.")
    start = perf_counter_ns()
    index = SceneIndex.load(args.index)
    load_ms = (perf_counter_ns() - start) / 1e6
    queries, metrics = _measure(index, args.repeats)
    with args.index.open("rb") as stream:
        file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(
        images=len(index.image_ids),
        index_sha256=file_hash,
        protocol="Warm in-process CPU calls including Python hit and JSON construction, excluding HTTP, JPEG delivery, parsing free text and disk I/O. Methods shuffled together within each repeat. Exact agreement with exhaustive enumeration checked on IDs, scores and witness boxes for every call.",
        seed=2026,
        repeats=args.repeats,
        load_ms=load_ms,
        storage=_memory(index, args.index),
        platform=platform.platform(),
        numpy=np.__version__,
        python=platform.python_version(),
        queries=queries,
        timings=metrics,
    )
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            dict(images=report["images"], timings=metrics, storage=report["storage"])
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
