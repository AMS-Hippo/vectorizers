"""Small warm LOT benchmark using unchanged native-string graph coordinates.

Run with OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2 and the same --baseline
argument as benchmark_causal_pass2.py. This deliberately holds graph vectors,
reference selection, cloud weights and the numerical transport kernel fixed.
It detects wrapper regressions and separates graph fitting from outer transport;
it does not claim a transport-solver speedup or exact cloud distances.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import vectorizers.causal_wasserstein_vectorizer as current
from benchmark_causal_pass2 import load_baseline, measure_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results" / "causal_outer_local_runtime.json")
    args = parser.parse_args()
    old = load_baseline(args.baseline.resolve())
    rng = np.random.RandomState(381)
    graphs = ["execution/" + "".join(rng.choice(list("ABCDEFGH"), 32)) for _ in range(2000)]
    n_clouds, support_size = 200, 64
    columns = np.concatenate([rng.choice(len(graphs), support_size, replace=False) for _ in range(n_clouds)])
    weights = rng.uniform(0.1, 1.0, size=columns.size)
    X = sp.csr_matrix((weights, columns, np.arange(n_clouds + 1) * support_size), shape=(n_clouds, len(graphs)))
    parameters = dict(input_type="strings", eta=0.5, graph_dimension=128,
                      reference_size=32, n_components=None, random_state=917)
    before = old.CausalWassersteinVectorizer(**parameters).fit(X, graphs=graphs)
    after = current.CausalWassersteinVectorizer(**parameters).fit(X, graphs=graphs)
    np.testing.assert_array_equal(before.graph_vectors_, after.graph_vectors_)
    np.testing.assert_array_equal(before.reference_vectors_, after.reference_vectors_)
    times = measure_pair(lambda: before.transform(X), lambda: after.transform(X), 5)
    np.testing.assert_allclose(before.transform(X), after.transform(X), rtol=1e-12, atol=1e-12)
    fit_times = measure_pair(
        lambda: old.CausalWassersteinVectorizer(**parameters).fit(X, graphs=graphs),
        lambda: current.CausalWassersteinVectorizer(**parameters).fit(X, graphs=graphs), 5,
    )
    report = {
        "catalogue_size": len(graphs), "clouds": n_clouds, "support_per_cloud": support_size,
        "parameters": parameters, "transform": times, "fit_without_transports": fit_times,
        "output_shape": [n_clouds, after.n_features_out_],
        "coordinate_agreement": "exact graph/reference vectors; LOT outputs agree to 1e-12",
        "source_sha256": {
            "pass1": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
            "pass2": hashlib.sha256(Path(current.__file__).read_bytes()).hexdigest(),
        },
        "notes": ["Warm medians of five alternating-order runs.",
                  "First-call timing includes any required backend compilation; do not compare it as throughput.",
                  "No all-pairs graph or cloud distances were formed.",
                  "The same existing transport solver is used in both versions."],
    }
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
