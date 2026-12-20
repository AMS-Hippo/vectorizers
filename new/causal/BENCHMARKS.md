# Reproducible runtime experiments

These measurements are preserved from the earlier implementation pass, not rerun during assembly of the two ZIPs. Install the combined patch using the [bundle root README](../../README.md).

Warm medians of five alternating-order repetitions, with Gaussian dimension 128, eta=0.5, Numba using two threads, and OpenBLAS using one. Catalogue construction and statistics collection are excluded. These are synthetic benchmarks of catalogue encoding, not a quality study or timings for full all-pairs Wasserstein calculations.

| Catalogue | Graphs | Total vertices | Pass 1 | Pass 2 | Speedup |
|---|---:|---:|---:|---:|---:|
| Native strings, length 64 | 2,000 | 128,000 | 18.34 ms | 16.80 ms | Unchanged algorithm |
| The same strings as path DAGs | 2,000 | 128,000 | 333.03 ms | 169.77 ms | 1.96x |
| Repeated-type forks | 300 | 365,250 | 245.46 ms | 139.52 ms | 1.76x |
| Diverse sparse DAGs | 400 | 38,400 | 250.07 ms | 61.16 ms | 4.09x |

The native-string timing difference is ordinary measurement variation; its numerical algorithm did not change. The generic path-DAG route is still roughly ten times slower than the native-string route in this experiment. It does more input adaptation and history indexing, and retains more coordinates before projection. Use the native interface for actual strings.

## Projection and exact storage

| Catalogue | Projection before | Projection after | Exact width before | Exact width after |
|---|---:|---:|---:|---:|
| The same strings as path DAGs | 178.47 ms | 36.12 ms | 63,772 | 6,808 |
| Repeated-type forks | 40.95 ms | 5.60 ms | 3,631 | 2,101 |
| Diverse sparse DAGs | 201.67 ms | 4.19 ms | 75,238 | 978 |

Projection includes construction of the old threshold features or new grouped-count representation. The projection speedup is larger than the overall encoding speedup because graph parsing, history interning, and histogram building are still necessary. Stage medians are timed separately and need not add to the full-encoding median.

On the diverse-DAG fixture, exact dense graph features require 400 x 75,238 x 8 = 240,761,600 bytes before compression, versus 400 x 978 x 8 = 3,129,600 bytes afterwards (about 241 MB versus 3.13 MB). These are calculated array sizes, not measured peak RSS. Default 128-dimensional output has the same K x 128 shape in both versions.

`histogram_nnz` counts occupied histogram entries after class coalescing. `count_groups` counts distinct positive levels before private-feature aggregation; `compressed_coordinates` is the final exact DAG feature width. For native strings those histogram statistics describe the equivalent path DAGs; the native implementation instead uses a compressed augmented trie with 2,901 nodes.

## Cloud transport

A separate real-backend example uses 2,000 native strings and 200 clouds, each supported on 64 catalogue atoms, with reference size 32 and graph dimension 128. The raw output is 200 x 4096. Warm transforms took about 55-73 ms and fitting without training transports about 19 ms. Graph/reference vectors agreed exactly between versions; cloud outputs agreed to 1e-12.

The cloud-transform code was unchanged. Its measurements drifted during the run, so the differing medians are not evidence of a regression or speedup. The JSON preserves the actual measured source hash and explicitly records that these string/transport timings preceded the final DAG-only private-feature aggregation; they were not relabelled as a new measurement.

## Reproduce

After applying a patch and installing the edited package, run these commands from the root of the extracted methods bundle:

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2 python new/causal/benchmarks/benchmark_causal_pass2.py --baseline new/causal/benchmarks/baseline/causal_pass1.py --output /tmp/causal_runtime
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2 python new/causal/benchmarks/benchmark_causal_outer.py --baseline new/causal/benchmarks/baseline/causal_pass1.py --output /tmp/causal_outer.json
```

The scripts use private helpers to isolate stages and are tied to these source snapshots. The untouched pass-1 source is included only as a benchmark baseline. First-call times are recorded but may load Numba caches; they are not clean cold-compilation measurements. The transport kernel may also compile on its first use. No compilation-time improvement is claimed.

Complete repeat timings, package versions, thread settings, source hashes, and data-generation code are included in `new/causal/benchmarks/`; the supplied measurements are in its `results/` subdirectory. The graph benchmark source hash was checked against the delivered production file:

```text
e95024d0e1b913ad22dc38091c073e7587386cfd1593ee96798aed100e6e0507
```
