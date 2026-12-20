# Causal Wasserstein method notes

The causal count / Euclidean / fixed-reference LOT method runs alongside the exact depth-prefix `WassersteinDagVectorizer`. It supports labelled DAGs with repeated labels and histories, typed edges, native strings, and pretokenized sequences. It requires no new dependencies beyond those already used by vectorizers.

For installation and the current two-patch workflow, follow the [bundle root README](../../README.md). These are explanatory and experimental notes, outside the merge patch. The implementation was tested in a complete, editable installation of vectorizers, with its actual transport backend. This is a working experimental-branch contribution; the timing experiments are synthetic and do not establish scientific effectiveness on provenance data.

## Public interface

```python
CausalWassersteinVectorizer(
    input_type="dag", eta=0.5, graph_dimension=128,
    reference_size=32, n_components=None, normalize=True,
    memory_size="2G", random_state=None, split_on=None,
)
```

`fit(X, graphs=catalogue)`, `fit_transform(X, graphs=catalogue)`, `transform(X)`, and `get_feature_names_out()` follow the estimator conventions already used by the prefix implementation. Rows of `X` are clouds; columns are weights on the fixed catalogue. `transform` accepts new cloud weights in that same column order. New support graphs require refitting.

The main choices are:

- `eta=0` counts complete incoming histories; `eta>0` also counts one outgoing refinement, with weights `1-eta` and `eta`. Repeated histories are allowed. There is no injectivity requirement for this graph pseudometric.
- `graph_dimension=None` retains an exact Euclidean representation of the chosen graph cost on the catalogue. A positive integer uses Gaussian projection; 128 is an empirical default, not a universal distortion guarantee.
- `reference_size` controls the maximum number of equally weighted reference atoms, sampled from distinct classes with positive training mass.
- `n_components=None` retains raw LOT coordinates. A smaller positive integer adds an uncentered SVD. Raw `fit` selects the catalogue representation and reference without solving training transports.
- `split_on=None` uses the dedicated native-character path. A delimiter list uses literal splitting, and pretokenized sequences are also supported.

Compare output rows with **squared Euclidean distance**. These cloud distances remain a LOT approximation even with `graph_dimension=None` and `n_components=None`.

### DAG example

```python
import numpy as np
from scipy.sparse import csr_matrix
from vectorizers import CausalWassersteinVectorizer

def dag(labels, edges):
    rows, columns = zip(*edges)
    adjacency = csr_matrix(
        (np.ones(len(edges)), (rows, columns)),
        shape=(len(labels), len(labels)),
    )
    return adjacency, labels

labels = ["root", "cmd", "cmd", "read", "write"]
catalogue = [
    dag(labels, [(0, 1), (0, 2), (1, 3), (1, 4)]),
    dag(labels, [(0, 1), (0, 2), (1, 3), (2, 4)]),
    dag(["root", "cmd", "read"], [(0, 1), (1, 2)]),
]
X = np.array([[2, 0, 1], [0, 2, 1], [1, 1, 1]])

model = CausalWassersteinVectorizer(
    eta=0.5, graph_dimension=64, reference_size=3, random_state=42
)
U = model.fit_transform(X, graphs=catalogue)
V = model.transform([[1, 2, 0]])
approximate_distance = np.sum((U[0] - V[0]) ** 2)
```

A graph is `(adjacency, labels)` or `(csr_adjacency, labels, edge_types)`. Nonzero entry `(u, v)` means `u -> v`. Types align with the input CSR stored entries, before sorting; types at stored zero entries are ignored. Original edges, including transitive edges, are retained. No timestamps, graph matching, or NetworkX conversion are required.

For strings, supply a string catalogue and `input_type="strings"`. For example, `split_on=["."]` treats `"AB.CD.EF"` as three tokens. Use this native interface for strings; explicitly constructing path DAGs has more indexing work even though their exact graph costs agree.

## Optimizations in the supplied implementation

1. **Project directly from observed count levels.** DAG projection no longer materializes a unit-threshold sparse feature matrix. A compiled scan generates the same joint Gaussian projection law using increments at the positive count levels actually present.
2. **Combine features private to one graph.** Features appearing in only one distinct catalogue graph contribute only to that row's diagonal Gram entry. They are combined into one weighted coordinate for that graph, across both histogram blocks. This especially benefits graphs with many distinct histories.
3. **Use both compressions in exact mode.** They preserve all graph inner products, norms, and ground costs on the fixed catalogue. Thus exact mode can require much less space too.
4. **Avoid sorting arrays for outgoing degree at most two.** Leaves, path interiors, and binary forks have a small compiled path; stored zeros and edge types remain supported.
5. **Tighten the existing string allocation check.** The check now accounts for the whole compressed-tree array rather than only its supported nodes. There are no new public knobs or validation passes.

The native string algorithm, reference transport solver, and cloud transform algorithm are unchanged. New numerical kernels are compiled lazily and use Numba disk caching; fitting and transforming still incur first-use compilation where an applicable cache is absent. No import-time warm-up was added.

Refitting DAG data with the same seed can produce different coordinates than pass 1, because the Gaussian factorization has changed. Use one fitted estimator for all cloud vectors to be compared. The fixed-catalogue contract is what makes the additional exact compressions valid.

## Why the compressions are exact

For a feature with observed positive counts `c1 < ... < ct`, set `c0=0`. Replace unit-threshold coordinates by

`sqrt(weight * (cj - c(j-1))) * 1{count >= cj}`.

The inner product between counts `a` and `b` is still `weight * min(a,b)`. For example, the catalogue counts 1, 1,000, and 100,000 need three coordinates instead of 100,000.

If that feature is present in only row `i`, its entire Gram contribution is `weight * count_i` at entry `(i,i)`. Sum those contributions into `private_i`, then use one coordinate `sqrt(private_i)` in row `i`. Drawing independent Gaussian increments for the remaining count intervals and private row coordinates gives the same distribution as projecting the original expanded feature matrix.

Writing `K` for distinct graph classes, `H` for occupied histogram entries, and `r` for the requested projection dimension, the projection uses count sorting followed by work proportional to `r` times the remaining shared histogram entries and private rows. It never constructs a `K x K` graph-distance matrix. Transport subsequently compares each cloud only with the fixed reference, whose size defaults to at most 32; it does not compare all pairs of clouds.

## Validation from the implementation pass

**159 relevant test cases passed, with no skipped cases:**

| Suite | Passed |
|---|---:|
| Causal estimator | 16 |
| Existing prefix DAG estimator | 68 |
| Lean LOT regression tests | 18 |
| Existing Wasserstein-related library tests | 57 |

The causal case count remains 16. Existing cases were strengthened to test the real backend instead of substituting an LP kernel. Checks cover an independent histogram oracle, native strings versus path DAGs, repeated counts, typed unsorted CSR with stored zeros, exact private-feature compression, seeded implicit projection versus matrix multiplication across chunk boundaries, mixed-cloud transport versus an independent SciPy LP, SVD consistency, cloning, pickling, duplicate support masses, and support larger than the backend's usual 256-point truncation limit.

The validation environment was Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, Numba 0.68.1, and pynndescent 0.8.1. Tests used normal package imports in a complete editable checkout. This is the relevant test subset, not a claim that the entire repository's suite or every supported dependency version was tested. See the assembly validation report supplied alongside the core patch and `BENCHMARKS.md`.

## Limits that remain

- This is a graph **pseudometric**, not a graph-isomorphism test or general graph-edit metric. The regression suite retains a concrete collision: a bipartite 8-cycle incidence graph and two disjoint `K2,2` graphs, with four identically labelled sources and four identically labelled sinks, have identical incoming/refined histograms.
- Full incoming histories can change throughout descendants when an early event changes. Runtime results do not establish that this weighting is appropriate for a particular provenance task.
- LOT adds another approximation and can itself identify different clouds. With one reference atom, it retains only their mean graph vector. Gaussian projection and optional SVD add separate approximations.
- `memory_size` bounds the individual dense arrays checked by this implementation, not peak process memory. Training SVD is in memory; out-of-core SVD and reference-cost caching were not added.
- The inherited network-simplex path stores costs in float32, although graph features and barycentric calculations use float64. Near-tied costs can select a different plan from a full-double oracle.

For exact prefix-tree Wasserstein distances, the earlier `WassersteinDagVectorizer` remains the baseline. The causal estimator addresses a different, more flexible graph geometry and uses a reference transport solve per cloud.

## Credit

The hierarchy/count construction uses the histogram-intersection framework of [Kriege, Giscard, and Wilson (2016), *On Valid Optimal Assignment Kernels and Applications to Graph Classification*](https://proceedings.neurips.cc/paper/2016/hash/0efe32849d230d7f53049ddc4a4b0c60-Abstract.html). The causal incoming-history/outgoing-refinement choice is an application of that framework, not a claim that their paper introduced this exact DAG model.

The cloud representation uses [Wang, Slepcev, Basu, Ozolek, and Rohde (2013), *A Linear Optimal Transportation Framework for Quantifying and Visualizing Variations in Sets of Images*](https://pmc.ncbi.nlm.nih.gov/articles/PMC3667970/) and reuses the existing vectorizers numerical solver. The finite-catalogue compressions above are algebraic reductions of the same embedding; they do not introduce a new distance or transport algorithm.
