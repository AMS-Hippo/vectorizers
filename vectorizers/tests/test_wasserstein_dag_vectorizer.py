"""Independent mathematical and estimator-contract tests for DAG transport."""

from itertools import permutations
import pickle

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linprog
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from vectorizers.wasserstein_dag_vectorizer import WassersteinDagVectorizer


def _dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def _l1_distances(matrix):
    values = _dense(matrix)
    return np.abs(values[:, None, :] - values[None, :, :]).sum(axis=2)


def _transport(cost, left, right):
    """Solve the ordinary transport LP, independently of the tree algorithm."""
    n, m = cost.shape
    row_constraints = np.kron(np.eye(n), np.ones((1, m)))
    col_constraints = np.kron(np.ones((1, n)), np.eye(m))
    solution = linprog(
        cost.ravel(),
        A_eq=np.vstack([row_constraints, col_constraints]),
        b_eq=np.r_[left, right],
        bounds=(0, None),
        method="highs",
    )
    assert solution.success, solution.message
    return solution.fun


def _word_cost(left, right, metric, rho, p):
    if tuple(left) == tuple(right):
        return 0.0
    common = 0
    for a, b in zip(left, right):
        if a != b:
            break
        common += 1
    if metric == "additive":
        return float(len(left) + len(right) - 2 * common)
    return rho ** (p * common)


def _graph(labels, edges, edge_types=None):
    """Make a simple typed graph with explicit CSR/type-array alignment."""
    if edge_types is None:
        edge_types = ["flow"] * len(edges)
    records = sorted(zip(edges, edge_types), key=lambda item: item[0])
    indptr = np.zeros(len(labels) + 1, dtype=np.int64)
    indices = []
    types = []
    for (u, v), kind in records:
        indptr[u + 1] += 1
        indices.append(v)
        types.append(kind)
    np.cumsum(indptr, out=indptr)
    adjacency = sparse.csr_matrix(
        (np.ones(len(indices)), np.asarray(indices, dtype=np.int64), indptr),
        shape=(len(labels), len(labels)),
    )
    return adjacency, list(labels), types


def _edge_records(graph):
    adjacency, labels, types = graph
    records = []
    for u in range(len(labels)):
        for j in range(adjacency.indptr[u], adjacency.indptr[u + 1]):
            records.append((u, int(adjacency.indices[j]), types[j]))
    return records


def _permute_graph(graph, order):
    _, labels, _ = graph
    inverse = {old: new for new, old in enumerate(order)}
    records = _edge_records(graph)
    return _graph(
        [labels[i] for i in order],
        [(inverse[u], inverse[v]) for u, v, _ in records],
        [kind for _, _, kind in records],
    )


def _prefix_signatures(graph):
    """Brute-force canonical forms, without incoming-history codes or tries."""
    _, labels, _ = graph
    edges = _edge_records(graph)
    depth = np.ones(len(labels), dtype=np.int64)
    # Fixtures are DAGs; repeated relaxation computes longest-path depth.
    for _ in labels:
        for u, v, _ in edges:
            depth[v] = max(depth[v], depth[u] + 1)
    result = []
    for k in range(int(depth.max()) + 1 if len(depth) else 1):
        vertices = [i for i in range(len(labels)) if depth[i] <= k]
        candidates = []
        for ordering in permutations(vertices):
            position = {v: i for i, v in enumerate(ordering)}
            retained_edges = tuple(
                sorted(
                    (position[u], position[v], kind)
                    for u, v, kind in edges
                    if u in position and v in position
                )
            )
            candidates.append((tuple(labels[v] for v in ordering), retained_edges))
        result.append(min(candidates))
    return result


def _dag_cost_from_signatures(left, right, metric, rho, p):
    if left[-1] == right[-1]:
        return 0.0
    common = 0
    for k in range(1, max(len(left), len(right))):
        a = left[min(k, len(left) - 1)]
        b = right[min(k, len(right) - 1)]
        if a != b:
            break
        common = k
    if metric == "ultrametric":
        return rho ** (p * common)
    common_size = len(left[min(common, len(left) - 1)][0])
    return len(left[-1][0]) + len(right[-1][0]) - 2 * common_size


@pytest.mark.parametrize(
    "metric,rho,p",
    [("additive", 0.5, 1), ("ultrametric", 0.5, 1),
     ("ultrametric", 0.8, 1.5), ("ultrametric", 0.5, 2)],
)
def test_string_vectors_match_ground_costs_and_transport_lp(metric, rho, p):
    words = ["", "A", "AA", "ABA", "ABC", "ABD", "BA"]
    cost = np.array([
        [_word_cost(x, y, metric, rho, p) for y in words] for x in words
    ])
    model = WassersteinDagVectorizer(
        input_type="strings", metric=metric, rho=rho, p=p,
    )
    points = model.fit_transform(sparse.eye(len(words), format="csr"), graphs=words)
    np.testing.assert_allclose(_l1_distances(points), cost, atol=1e-12)
    counts = np.array([
        [1, 1, 0, 0, 2, 1, 0],
        [0, 0, 2, 1, 0, 0, 1],
        [1, 0, 0, 0, 0, 0, 0],
    ], dtype=float)
    probabilities = counts / counts.sum(axis=1, keepdims=True)
    observed = _l1_distances(model.transform(counts))
    for i in range(len(counts)):
        for j in range(i):
            expected = _transport(cost, probabilities[i], probabilities[j])
            assert observed[i, j] == pytest.approx(expected, abs=1e-11)


@pytest.mark.parametrize("metric", ["additive", "ultrametric"])
def test_occurrence_path_dags_have_string_distances(metric):
    words = ["", "A", "AA", "ABA", "ABC", "ABD", "éλ", "é🙂", "🙂🙂"]
    graphs = [
        _graph(list(word), [(i, i + 1) for i in range(len(word) - 1)])
        for word in words
    ]
    weights = sparse.eye(len(words), format="csr")
    strings = WassersteinDagVectorizer(input_type="strings", metric=metric)
    dags = WassersteinDagVectorizer(
        input_type="dag", metric=metric, check_injective=True,
    )
    np.testing.assert_allclose(
        _l1_distances(strings.fit_transform(weights, graphs=words)),
        _l1_distances(dags.fit_transform(weights, graphs=graphs)),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "metric,p", [("additive", 1), ("ultrametric", 1), ("ultrametric", 2)],
)
def test_dags_match_bruteforce_prefix_isomorphism_and_transport(metric, p):
    diamond = _graph(["R", "A", "B", "C"], [(0, 1), (0, 2), (1, 3), (2, 3)])
    graphs = [
        _graph([], []),
        _graph(["R"], []),
        _graph(["R", "A"], [(0, 1)]),
        diamond,
        _graph(["R", "A", "B", "C"], [(0, 1), (0, 2), (0, 3), (1, 3), (2, 3)]),
        _graph(["R", "A", "B", "C"], [(0, 1), (0, 2), (1, 3), (2, 3)],
               ["read", "flow", "flow", "flow"]),
        _graph(["R", "cmd", "cmd"], [(0, 1), (1, 2)]),
        _graph(["A", "B"], []),
        _permute_graph(diamond, [3, 1, 0, 2]),
        # Its first layer properly extends the singleton R layer as a code list.
        _graph(["R", "S"], []),
    ]
    signatures = [_prefix_signatures(graph) for graph in graphs]
    cost = np.array([
        [_dag_cost_from_signatures(a, b, metric, 0.6, p) for b in signatures]
        for a in signatures
    ])
    model = WassersteinDagVectorizer(
        metric=metric, rho=0.6, p=p, check_injective=True,
    )
    encoded = model.fit_transform(sparse.eye(len(graphs), format="csr"), graphs=graphs)
    np.testing.assert_allclose(_l1_distances(encoded), cost, atol=1e-12)
    counts = np.array([
        [2, 0, 1, 0, 3, 0, 0, 0, 1, 2],
        [0, 1, 0, 2, 0, 0, 1, 1, 0, 1],
        [1, 0, 1, 1, 0, 2, 0, 0, 0, 0],
    ], dtype=float)
    probabilities = counts / counts.sum(axis=1, keepdims=True)
    observed = _l1_distances(model.transform(sparse.csr_matrix(counts)))
    for i in range(len(counts)):
        for j in range(i):
            assert observed[i, j] == pytest.approx(
                _transport(cost, probabilities[i], probabilities[j]), abs=1e-11
            )


@pytest.mark.parametrize("metric", ["additive", "ultrametric"])
def test_duplicate_catalogue_atoms_accumulate_weights(metric):
    model = WassersteinDagVectorizer(input_type="strings", metric=metric)
    counts = np.array([[1, 0, 1, 0], [0, 1, 1, 0], [0, 0, 0, 1]], dtype=float)
    result = model.fit_transform(counts, graphs=["AB", "AB", "AC", ""])
    np.testing.assert_allclose(_dense(result)[0], _dense(result)[1])
    merged = WassersteinDagVectorizer(input_type="strings", metric=metric)
    merged_counts = np.column_stack([counts[:, 0] + counts[:, 1], counts[:, 2], counts[:, 3]])
    expected = merged.fit_transform(merged_counts, graphs=["AB", "AC", ""])
    np.testing.assert_allclose(_l1_distances(result), _l1_distances(expected))


@pytest.mark.parametrize("sparse_output", [False, True])
def test_estimator_roundtrips_and_dense_sparse_equivalence(sparse_output):
    model = WassersteinDagVectorizer(
        input_type="strings", metric="ultrametric", p=2,
        sparse_output=sparse_output, split_on=["."],
    )
    counts = np.array([[2, 1, 0], [0, 1, 3]], dtype=float)
    original = counts.copy()
    graphs = ["AB.CD", "AB.EF", ""]
    encoded = model.fit_transform(counts, graphs=graphs)
    assert sparse.isspmatrix_csr(encoded) if sparse_output else isinstance(encoded, np.ndarray)
    np.testing.assert_array_equal(counts, original)
    np.testing.assert_allclose(_dense(encoded), _dense(model.transform(counts)))
    np.testing.assert_allclose(_dense(encoded), _dense(model.transform(sparse.csr_matrix(counts))))
    copied = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(_dense(encoded), _dense(copied.transform(counts)))
    unfitted = clone(model)
    assert unfitted.get_params()["split_on"] == ["."]
    with pytest.raises(NotFittedError):
        unfitted.transform(counts)
    np.testing.assert_allclose(
        _dense(encoded), _dense(unfitted.fit(counts, graphs=graphs).transform(counts))
    )


@pytest.mark.parametrize("metric", ["additive", "ultrametric"])
def test_split_on_periods_matches_explicit_token_paths(metric):
    words = ["AB.CD.EF", "AB.CX", ".AB", "AB..CD", "AB.", "", "AB"]
    tokens = [["AB", "CD", "EF"], ["AB", "CX"], ["", "AB"],
              ["AB", "", "CD"], ["AB", ""], [], ["AB"]]
    counts = np.eye(len(words))
    split = WassersteinDagVectorizer(input_type="strings", metric=metric, split_on=["."])
    tokenized = WassersteinDagVectorizer(input_type="strings", metric=metric)
    np.testing.assert_allclose(
        _l1_distances(split.fit_transform(counts, graphs=words)),
        _l1_distances(tokenized.fit_transform(counts, graphs=tokens)),
    )


def test_split_on_literals_longest_matches_and_empty_delimiter_list():
    words = ["AB::CD.EF", "AB:CD.EF", "AB...EF", "AB|CD+EF"]
    tokens = [["AB", "CD", "EF"], ["AB", "CD", "EF"],
              ["AB", "", "", "EF"], ["AB", "CD", "EF"]]
    split = WassersteinDagVectorizer(
        input_type="strings", split_on=[":", "::", ".", "|", "+"],
    )
    direct = WassersteinDagVectorizer(input_type="strings")
    np.testing.assert_allclose(
        _l1_distances(split.fit_transform(np.eye(4), graphs=words)),
        _l1_distances(direct.fit_transform(np.eye(4), graphs=tokens)),
    )
    whole = WassersteinDagVectorizer(input_type="strings", split_on=[])
    result = _l1_distances(whole.fit_transform(np.eye(3), graphs=["AB", "ABC", ""]))
    np.testing.assert_allclose(result, [[0, 2, 1], [2, 0, 1], [1, 1, 0]])


def test_none_split_preserves_unicode_and_integer_token_sequences():
    words = ["éλ", "é🙂", "🙂🙂", ""]
    model = WassersteinDagVectorizer(input_type="strings", split_on=None)
    cost = [[_word_cost(a, b, "additive", 0.5, 1) for b in words] for a in words]
    np.testing.assert_allclose(_l1_distances(model.fit_transform(np.eye(4), graphs=words)), cost)
    tokens = [(1, 2, 3), (1, 2, 4), (), (1,)]
    cost = [[_word_cost(a, b, "additive", 0.5, 1) for b in tokens] for a in tokens]
    np.testing.assert_allclose(_l1_distances(model.fit_transform(np.eye(4), graphs=tokens)), cost)


@pytest.mark.parametrize("bad_split", [".", (".",), [""], [1]])
def test_split_on_rejects_ambiguous_or_invalid_delimiters(bad_split):
    with pytest.raises((TypeError, ValueError)):
        WassersteinDagVectorizer(input_type="strings", split_on=bad_split).fit(
            np.eye(1), graphs=["AB.CD"]
        )


def test_split_on_requires_raw_string_input():
    with pytest.raises((TypeError, ValueError)):
        WassersteinDagVectorizer(input_type="strings", split_on=["."]).fit(
            np.eye(1), graphs=[["AB", "CD"]]
        )


@pytest.mark.parametrize("metric", ["additive", "ultrametric"])
def test_injectivity_check_detects_the_known_sharing_collision(metric):
    labels = ["R", "P", "P", "C", "D"]
    shared = _graph(labels, [(0, 1), (0, 2), (1, 3), (1, 4)])
    separate = _graph(labels, [(0, 1), (0, 2), (1, 3), (2, 4)])
    unchecked = WassersteinDagVectorizer(metric=metric, check_injective=False)
    result = unchecked.fit_transform(np.eye(2), graphs=[shared, separate])
    assert _l1_distances(result)[0, 1] == 0
    with pytest.raises(ValueError, match="(?i)inject|incoming|duplicate"):
        WassersteinDagVectorizer(metric=metric, check_injective=True).fit(
            np.eye(2), graphs=[shared, separate]
        )


def test_typed_unsorted_csr_alignment_and_input_preservation():
    unsorted = sparse.csr_matrix((np.ones(2), [2, 1], [0, 2, 2, 2]), shape=(3, 3))
    indices_before = unsorted.indices.copy()
    first = (unsorted, ["R", "A", "B"], ["write", "read"])
    second = _graph(["R", "A", "B"], [(0, 1), (0, 2)], ["read", "write"])
    result = WassersteinDagVectorizer(check_injective=True).fit_transform(
        np.eye(2), graphs=[first, second]
    )
    assert _l1_distances(result)[0, 1] == 0
    np.testing.assert_array_equal(unsorted.indices, indices_before)


@pytest.mark.parametrize("metric", ["additive", "ultrametric"])
def test_empty_graph_is_a_valid_atom_but_zero_mass_cloud_is_not(metric):
    model = WassersteinDagVectorizer(metric=metric)
    result = model.fit_transform([[1]], graphs=[_graph([], [])])
    assert result.shape[0] == 1
    assert np.isfinite(_dense(result)).all()
    with pytest.raises(ValueError):
        model.transform([[0]])


@pytest.mark.parametrize("check_injective", [False, True])
def test_cycles_are_rejected_even_when_hypothesis_check_is_disabled(check_injective):
    model = WassersteinDagVectorizer(check_injective=check_injective)
    with pytest.raises(ValueError):
        model.fit([[1]], graphs=[_graph(["A", "B"], [(0, 1), (1, 0)])])


@pytest.mark.parametrize("bad_weights", [[[-1, 2]], [[np.nan, 1]], [[np.inf, 1]], [[0, 0]]])
def test_invalid_cloud_weights_raise(bad_weights):
    with pytest.raises(ValueError):
        WassersteinDagVectorizer(input_type="strings").fit_transform(
            bad_weights, graphs=["A", "B"]
        )


def test_normalization_option_and_fixed_catalogue_columns():
    model = WassersteinDagVectorizer(input_type="strings", normalize=False)
    with pytest.raises(ValueError):
        model.fit_transform([[1, 1]], graphs=["A", "B"])
    model.fit([[0.5, 0.5]], graphs=["A", "B"])
    with pytest.raises(ValueError):
        model.transform([[1, 0, 0]])
    with pytest.raises(ValueError):
        model.fit([[1, 0]], graphs=["A"])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_large_normalized_row_is_accepted_without_renormalizing(dtype):
    # Sequential summation can drift outside the unit-mass tolerance here.
    n = 10000
    weights = np.full((1, n), 1.0 / n, dtype=dtype)
    original = weights.copy()
    model = WassersteinDagVectorizer(
        input_type="strings", normalize=False, dtype=dtype,
    ).fit(weights, graphs=["A"] * n)
    assert model.n_features_in_ == n
    np.testing.assert_array_equal(weights, original)


@pytest.mark.parametrize(
    "kwargs",
    [dict(metric="unknown"), dict(input_type="unknown"), dict(p=2),
     dict(metric="ultrametric", p=0.5), dict(metric="ultrametric", p=np.inf),
     dict(metric="ultrametric", rho=0), dict(metric="ultrametric", rho=1),
     dict(metric="ultrametric", rho=np.nan), dict(dtype=np.int64)],
)
def test_invalid_configuration_raises(kwargs):
    params = dict(input_type="strings")
    params.update(kwargs)
    with pytest.raises((TypeError, ValueError)):
        WassersteinDagVectorizer(**params).fit([[1]], graphs=["A"])


def test_malformed_graph_shapes_and_type_lengths_raise():
    bad_graphs = [
        (sparse.csr_matrix((2, 3)), ["A", "B"]),
        (sparse.csr_matrix((2, 2)), ["A"]),
        (sparse.csr_matrix([[0, 1], [0, 0]]), ["A", "B"], []),
    ]
    for graph in bad_graphs:
        with pytest.raises(ValueError):
            WassersteinDagVectorizer().fit([[1]], graphs=[graph])


@pytest.mark.parametrize("metric", ["additive", "ultrametric"])
def test_float32_dense_and_csr_outputs_agree(metric):
    words = ["", "AB", "ABC", "ABD", "BA"]
    counts = np.array([[3, 1, 0, 2, 0], [0, 1, 2, 0, 4]], dtype=np.float64)
    options = dict(input_type="strings", metric=metric, rho=0.7, dtype=np.float32)
    dense = WassersteinDagVectorizer(sparse_output=False, **options).fit_transform(
        counts, graphs=words
    )
    csr = WassersteinDagVectorizer(sparse_output=True, **options).fit_transform(
        sparse.csr_matrix(counts), graphs=words
    )
    assert dense.dtype == np.float32
    assert csr.dtype == np.float32
    np.testing.assert_allclose(dense, csr.toarray(), rtol=2e-6, atol=1e-7)
    reference = WassersteinDagVectorizer(
        input_type="strings", metric=metric, rho=0.7, dtype=np.float64,
    ).fit_transform(counts, graphs=words)
    np.testing.assert_allclose(
        _l1_distances(csr), _l1_distances(reference), rtol=2e-6, atol=1e-7
    )


@pytest.mark.parametrize("metric", ["additive", "ultrametric"])
@pytest.mark.parametrize("sparse_output", [False, True])
def test_empty_batch_has_zero_rows_and_preserves_fitted_columns(metric, sparse_output):
    words = ["", "AB", "ABC"]
    model = WassersteinDagVectorizer(
        input_type="strings", metric=metric, sparse_output=sparse_output,
    ).fit([[1, 1, 0]], graphs=words)
    expected_shape = (0, model.n_features_out_)
    for empty in [np.empty((0, 3)), sparse.csr_matrix((0, 3))]:
        encoded = model.transform(empty)
        assert encoded.shape == expected_shape
        assert _dense(encoded).size == 0
        assert sparse.isspmatrix_csr(encoded) if sparse_output else isinstance(encoded, np.ndarray)
    fresh = clone(model)
    encoded = fresh.fit_transform(sparse.csr_matrix((0, 3)), graphs=words)
    assert encoded.shape == expected_shape


@pytest.mark.parametrize("metric", ["additive", "ultrametric"])
@pytest.mark.parametrize("nested_prefixes", [False, True])
def test_compressed_node_count_depends_on_support_not_string_length(metric, nested_prefixes):
    if nested_prefixes:
        words = ["A" * (64 * i) for i in range(40)]
    else:
        words = ["A" * 4096 + chr(66 + i) + "tail" for i in range(24)]
    model = WassersteinDagVectorizer(input_type="strings", metric=metric, rho=0.999)
    model.fit(sparse.csr_matrix(np.ones((1, len(words)))), graphs=words)
    # Root, supported positions, and branching nodes; the ultrametric adds terminals.
    factor = 2 if metric == "additive" else 3
    assert model.parents_.size <= factor * len(words) + 1
    assert model.n_features_out_ == model.parents_.size - 1
    assert model.parents_.size < max(map(len, words))
    counts = sparse.csr_matrix(
        ([1.0, 1.0], ([0, 1], [len(words) - 2, len(words) - 1])),
        shape=(2, len(words)),
    )
    observed = _l1_distances(model.transform(counts))[0, 1]
    expected = _word_cost(words[-2], words[-1], metric, 0.999, 1)
    assert observed == pytest.approx(expected, abs=1e-12)


def test_ultrametric_has_no_redundant_terminal_segments():
    words = ["ABC", "ABD", "AX", "BCD", "ABC"]
    weights = sparse.eye(len(words), format="csr")
    additive = WassersteinDagVectorizer(input_type="strings").fit(
        weights, graphs=words,
    )
    ultra = WassersteinDagVectorizer(
        input_type="strings", metric="ultrametric", rho=0.7, p=2,
    )
    encoded = ultra.fit_transform(weights, graphs=words)
    # No word is a strict prefix here, so terminals need no extra coordinates.
    assert ultra.n_features_out_ == additive.n_features_out_
    children = np.bincount(ultra.parents_[1:], minlength=ultra.parents_.size)
    assert not np.any(children[1:] == 1)
    expected = [
        [_word_cost(a, b, "ultrametric", 0.7, 2) for b in words]
        for a in words
    ]
    np.testing.assert_allclose(_l1_distances(encoded), expected, atol=1e-12)


def test_malformed_sparse_cloud_indices_raise_before_numeric_kernels():
    invalid = sparse.csr_matrix(([1.0], [2], [0, 1]), shape=(1, 2))
    with pytest.raises(ValueError):
        WassersteinDagVectorizer(input_type="strings").fit_transform(
            invalid, graphs=["A", "B"]
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "metric,p", [("additive", 1), ("ultrametric", 1), ("ultrametric", 2)],
)
def test_sparse_clouds_match_transport_and_are_batch_invariant(dtype, metric, p):
    # Empty/internal atoms, duplicate supports, and many unused branches.
    active_words = ["", "A", "AA", "AB", "ABC", "AC", "BA", "AB"]
    words = active_words + [f"Z{i:03x}" for i in range(256)]
    rng = np.random.default_rng(824)
    counts = np.zeros((6, len(active_words)))
    counts[0, 0] = 1
    counts[1, [1, 4, 7]] = [2, 5, 1]
    for row in range(2, len(counts)):
        columns = rng.choice(len(active_words), size=row - 1, replace=False)
        counts[row, columns] = rng.integers(1, 8, size=len(columns))

    # Noncanonical CSR input exercises normalization without mutating the caller.
    data, indices, indptr = [], [], [0]
    for row in counts:
        entries = [(len(words) - 1, 0.0)]
        for col in np.flatnonzero(row):
            entries.extend([(int(col), row[col] / 2), (int(col), row[col] / 2)])
        rng.shuffle(entries)
        indices.extend(col for col, _ in entries)
        data.extend(value for _, value in entries)
        indptr.append(len(data))
    X = sparse.csr_matrix(
        (np.asarray(data, dtype=dtype), indices, indptr),
        shape=(len(counts), len(words)),
    )
    original = (X.data.copy(), X.indices.copy(), X.indptr.copy())
    model = WassersteinDagVectorizer(
        input_type="strings", metric=metric, rho=0.7, p=p, dtype=dtype,
    ).fit(sparse.csr_matrix((0, len(words))), graphs=words)
    encoded = model.transform(X)
    assert encoded.has_canonical_format
    assert encoded.has_sorted_indices
    assert np.all(encoded.data > 0)
    for actual, before in zip((X.data, X.indices, X.indptr), original):
        np.testing.assert_array_equal(actual, before)

    # Reordering or splitting calls must not leak working masses between rows.
    order = [5, 0, 3, 1, 4, 2]
    reordered = model.transform(X[order])
    separate = sparse.vstack([model.transform(X[i:i + 1]) for i in range(len(counts))])
    tolerance = 3e-6 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(_dense(reordered), _dense(encoded)[order], atol=tolerance)
    np.testing.assert_allclose(_dense(separate), _dense(encoded), atol=tolerance)
    np.testing.assert_allclose(_dense(model.transform(X)), _dense(encoded), atol=tolerance)

    cost = np.asarray([
        [_word_cost(a, b, metric, 0.7, p) for b in active_words]
        for a in active_words
    ])
    probabilities = counts / counts.sum(axis=1, keepdims=True)
    observed = _l1_distances(encoded)
    for i, j in [(0, 1), (1, 3), (2, 4), (3, 5)]:
        assert observed[i, j] == pytest.approx(
            _transport(cost, probabilities[i], probabilities[j]),
            rel=tolerance, abs=tolerance,
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_underflowed_ultrametric_cuts_preserve_finite_ancestor_masses(dtype):
    long_prefix = "A" * 256
    words = ["", "A", long_prefix, long_prefix + "B", long_prefix + "C"]
    options = dict(
        input_type="strings", metric="ultrametric", rho=0.5, p=8, dtype=dtype,
    )
    model = WassersteinDagVectorizer(**options)
    encoded = model.fit_transform(sparse.eye(len(words), format="csr"), graphs=words)
    expected = np.asarray([
        [_word_cost(a, b, "ultrametric", 0.5, 8) for b in words]
        for a in words
    ])
    assert np.isfinite(encoded.data).all()
    assert np.all(encoded.data > 0)
    assert encoded.has_canonical_format
    np.testing.assert_allclose(_l1_distances(encoded), expected, rtol=2e-6, atol=1e-12)
    counts = sparse.csr_matrix([[0, 1, 2, 0, 3], [1, 0, 0, 0, 0]])
    dense_model = WassersteinDagVectorizer(sparse_output=False, **options)
    dense = dense_model.fit_transform(counts, graphs=words)
    np.testing.assert_allclose(_dense(model.transform(counts)), dense, rtol=2e-6, atol=1e-12)


@pytest.mark.parametrize("metric", ["additive", "ultrametric"])
def test_high_indegree_typed_histories_preserve_permutations_and_late_edits(metric):
    n_parents = 129
    labels = ["cmd"] * n_parents + ["join"]
    path_edges = [(i, i + 1) for i in range(n_parents - 1)]
    join_edges = [(i, n_parents) for i in range(n_parents)]
    types = ["flow"] * len(path_edges) + [
        "flow" if i % 2 == 0 else "audit" for i in range(n_parents)
    ]
    graph = _graph(labels, path_edges + join_edges, types)
    permutation = np.random.default_rng(751).permutation(len(labels))
    renamed = _permute_graph(graph, permutation)
    edited_types = types.copy()
    edited_types[-1] = "audit"
    edited = _graph(labels, path_edges + join_edges, edited_types)
    encoded = WassersteinDagVectorizer(
        metric=metric, rho=0.99, check_injective=True,
    ).fit_transform(np.eye(3), graphs=[graph, renamed, edited])
    # The entire 129-vertex path agrees; only its final join differs.
    distance = 2.0 if metric == "additive" else 0.99 ** n_parents
    np.testing.assert_allclose(
        _l1_distances(encoded),
        [[0, 0, distance], [0, 0, distance], [distance, distance, 0]],
        rtol=1e-12, atol=1e-12,
    )
