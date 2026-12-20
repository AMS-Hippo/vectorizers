"""Compare causal graph encoding before and after count-breakpoint projection.

Run in a vectorizers checkout containing CausalWassersteinVectorizer, with its
dependencies installed. Example (from the root of the extracted methods bundle):

    OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2 python new/causal/benchmarks/benchmark_causal_pass2.py \
        --baseline new/causal/benchmarks/baseline/causal_pass1.py

Median warm timings use identical preconstructed catalogues; input generation
and statistics are excluded. The first call is also recorded, but it may load
Numba disk caches and is NOT a clean cold-compilation measurement. No pairs of
graphs or clouds are formed. Outputs are written as JSON and CSV under results/ beside this
script unless --output is specified. Private helpers are used to isolate the
encoding stages, so this script is tied to these two implementation snapshots.
"""

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter

import numba
import numpy as np
import scipy.sparse as sp

import vectorizers.causal_wasserstein_vectorizer as current


def load_baseline(path):
    name = "vectorizers._causal_pass1"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def make_dag(labels, edges):
    rows, cols = np.asarray(edges, dtype=np.int64).reshape(-1, 2).T
    adjacency = sp.csr_matrix(
        (np.ones(rows.size), (rows, cols)), shape=(len(labels), len(labels))
    )
    return adjacency, labels


def catalogue_workloads():
    rng = np.random.RandomState(723)
    alphabet = np.asarray(list("ABCDEFGH"))
    prefixes = ["".join(rng.choice(alphabet, 48)) for _ in range(32)]
    words = [prefixes[i % 32] + "".join(rng.choice(alphabet, 16)) for i in range(2000)]
    paths = [make_dag(list(word), [(j, j + 1) for j in range(len(word) - 1)]) for word in words]
    forks = []
    for i in range(300):
        arms = 256 + i
        labels = ["root"] + ["cmd"] * arms + ["read"] * arms + ["write"] * arms
        edges = [(0, 1 + j) for j in range(arms)]
        edges += [(1 + j, 1 + arms + j) for j in range(arms)]
        edges += [(1 + j, 1 + 2 * arms + j) for j in range(arms)]
        forks.append(make_dag(labels, edges))
    diverse = []
    for _ in range(400):
        n = 96
        labels = rng.randint(0, 12, size=n).tolist()
        edges = set()
        for v in range(1, n):
            # Predominantly one- and two-parent joins, always acyclic.
            degree = min(v, 1 + int(rng.uniform() < 0.65))
            for u in rng.choice(v, degree, replace=False):
                edges.add((int(u), v))
        diverse.append(make_dag(labels, sorted(edges)))
    return [
        ("native_strings", "strings", words, paths),
        ("path_dags", "dag", paths, paths),
        ("repeated_forks", "dag", forks, forks),
        ("diverse_sparse_dags", "dag", diverse, diverse),
    ]


def graph_statistics(graphs):
    blocks, mapping = current._unique_histograms(current._dag_histograms(graphs, 0.5))
    unit_width, groups, shared_groups, private_features = 0, 0, 0, 0
    private_rows = np.zeros(blocks[0][0].shape[0], dtype=bool)
    for hist, _ in blocks:
        csc = hist.tocsc()
        for j in range(csc.shape[1]):
            counts = csc.data[csc.indptr[j]:csc.indptr[j + 1]]
            if counts.size:
                unit_width += int(counts.max())
                count_levels = int(np.unique(counts).size)
                groups += count_levels
                if counts.size == 1:
                    private_features += 1
                    private_rows[csc.indices[csc.indptr[j]]] = True
                else:
                    shared_groups += count_levels
    return {
        "catalogue_size": len(graphs),
        "unique_classes": int(max(mapping) + 1),
        "vertices": sum(len(g[1]) for g in graphs),
        "edges": sum(g[0].nnz for g in graphs),
        "histogram_nnz": sum(hist.nnz for hist, _ in blocks),
        "count_groups": groups,
        "unit_threshold_width": unit_width,
        "private_features": private_features,
        "private_coordinates": int(private_rows.sum()),
        "compressed_coordinates": shared_groups + int(private_rows.sum()),
    }, blocks


def measure_pair(before, after, repeats):
    initial, observations = {}, {"pass1": [], "pass2": []}
    functions = {"pass1": before, "pass2": after}
    for name, function in functions.items():
        gc.collect()
        start = perf_counter()
        result = function()
        initial[name] = perf_counter() - start
        del result
    for repeat in range(repeats):
        # Alternate order to reduce persistent first/second timing bias.
        names = ("pass1", "pass2") if repeat % 2 == 0 else ("pass2", "pass1")
        for name in names:
            gc.collect()
            start = perf_counter()
            result = functions[name]()
            observations[name].append(perf_counter() - start)
            del result
    medians = {name: statistics.median(times) for name, times in observations.items()}
    return {
        "initial_seconds": initial,
        "warm_seconds": observations,
        "median_seconds": medians,
        "speedup": medians["pass1"] / medians["pass2"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results" / "causal_local_runtime")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--dimension", type=int, default=128)
    args = parser.parse_args()
    old = load_baseline(args.baseline.resolve())
    budget = 2**28
    records = []

    def encode(module, graphs, kind):
        return module._graph_embedding(
            graphs, kind, None, 0.5, args.dimension, np.random.RandomState(42), budget
        )

    for name, kind, graphs, dag_graphs in catalogue_workloads():
        print("Benchmarking", name, flush=True)
        full = measure_pair(lambda: encode(old, graphs, kind),
                            lambda: encode(current, graphs, kind), args.repeats)
        stats, blocks = graph_statistics(dag_graphs)
        record = {"name": name, "input_type": kind, **stats, "encode": full}
        if kind == "dag":
            record["histogram"] = measure_pair(
                lambda: old._dag_histograms(graphs, 0.5),
                lambda: current._dag_histograms(graphs, 0.5), args.repeats,
            )
            record["projection"] = measure_pair(
                lambda: old._project_features(old._threshold_embedding(blocks), args.dimension,
                                              np.random.RandomState(42), budget),
                lambda: current._histogram_embedding(blocks, args.dimension,
                                                      np.random.RandomState(42), budget),
                args.repeats,
            )
        else:
            parents, weights, supported, _ = current._string_tree(graphs, None, 0.5)
            record["compressed_tree_nodes"] = int(parents.size)
            record["tree"] = measure_pair(
                lambda: old._string_tree(graphs, None, 0.5),
                lambda: current._string_tree(graphs, None, 0.5), args.repeats,
            )
        records.append(record)
        print(json.dumps(record), flush=True)

    metadata = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("numpy", "scipy", "scikit-learn", "numba", "pynndescent", "vectorizers")},
        "numba_threads": numba.get_num_threads(),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "dimension": args.dimension,
        "eta": 0.5,
        "repeats": args.repeats,
        "budget_bytes": budget,
        "baseline": str(args.baseline.resolve()),
        "current": current.__file__,
        "source_sha256": {
            "pass1": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
            "pass2": hashlib.sha256(Path(current.__file__).read_bytes()).hexdigest(),
        },
        "arguments": sys.argv[1:],
        "notes": [
            "Warm per-stage timings; input construction and statistics are excluded.",
            "No all-pairs distances, cloud transport, or end-to-end LOT timing is included.",
            "First-call timings may load Numba disk caches and are not clean compilation timings.",
            "H and B count both active histogram blocks after exact support-class coalescing.",
            "Compressed coordinates retain shared count levels and one coordinate per graph with private features.",
            "For native strings H and B describe equivalent path DAGs; native code uses the compact trie.",
            "Fixed random seeds define each implementation; their Gaussian realizations need not agree.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps({"metadata": metadata, "workloads": records}, indent=2))
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        names = ["name", "stage", "catalogue_size", "unique_classes", "vertices", "edges",
                 "histogram_nnz", "count_groups", "unit_threshold_width", "compressed_coordinates",
                 "private_features", "private_coordinates", "pass1_seconds",
                 "pass2_seconds", "speedup"]
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        for record in records:
            for stage in ("encode", "histogram", "projection", "tree"):
                if stage in record:
                    row = {name: record[name] for name in names if name in record}
                    row.update(stage=stage, pass1_seconds=record[stage]["median_seconds"]["pass1"],
                               pass2_seconds=record[stage]["median_seconds"]["pass2"],
                               speedup=record[stage]["speedup"])
                    writer.writerow(row)
    print("Saved", args.output.with_suffix(".json"), args.output.with_suffix(".csv"), flush=True)


if __name__ == "__main__":
    main()
