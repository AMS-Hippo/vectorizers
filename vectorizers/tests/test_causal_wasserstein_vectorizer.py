"""Causal graph geometry and fixed-reference cloud representations."""

from collections import Counter
import pickle

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from sklearn.base import clone

import vectorizers.causal_wasserstein_vectorizer as causal
from vectorizers.causal_wasserstein_vectorizer import CausalWassersteinVectorizer


def _dag(labels, edges, edge_types=None):
    records = sorted(zip(edges, edge_types or [None] * len(edges)))
    rows = [e[0][0] for e in records]
    cols = [e[0][1] for e in records]
    adjacency = sp.csr_matrix((np.ones(len(rows)), (rows, cols)),
                              shape=(len(labels), len(labels)))
    if edge_types is None:
        return adjacency, labels
    return adjacency, labels, [e[1] for e in records]


def _path(word):
    return _dag(list(word), [(i, i + 1) for i in range(len(word) - 1)])


def _encode(graphs, eta, input_type="dag", dimension=None, split_on=None):
    return causal._graph_embedding(
        graphs, input_type, split_on, eta, dimension, np.random.RandomState(42), 2**26
    )


def _distances(vectors, mapping):
    return cdist(vectors[mapping], vectors[mapping], metric="sqeuclidean")


def _histograms(graph):
    """Slow independent recursive tuple encoding for tiny fixtures."""
    adjacency, labels = graph[:2]
    incoming, outgoing = [[] for _ in labels], [[] for _ in labels]
    kinds = graph[2] if len(graph) == 3 else [None] * adjacency.nnz
    for u in range(len(labels)):
        for j in range(adjacency.indptr[u], adjacency.indptr[u + 1]):
            if adjacency.data[j]:
                v = adjacency.indices[j]
                incoming[v].append((kinds[j], u))
                outgoing[u].append((kinds[j], v))
    codes = {}

    def history(v):
        if v not in codes:
            codes[v] = (labels[v], frozenset(Counter(
                (kind, history(u)) for kind, u in incoming[v]
            ).items()))
        return codes[v]

    return Counter(history(v) for v in range(len(labels))), Counter(
        (history(v), frozenset(Counter(
            (kind, history(w)) for kind, w in outgoing[v]
        ).items())) for v in range(len(labels))
    )


def _l1(a, b):
    return sum(abs(a[k] - b[k]) for k in a.keys() | b.keys())


@pytest.mark.parametrize("eta", [0.0, 0.3, 1.0])
def test_dag_features_match_independent_histograms(eta):
    graphs = [
        _dag([], []), _dag(["P"] * 3, []), _dag(["P"], []),
        _dag(list("RPPCD"), [(0, 1), (0, 2), (1, 3), (1, 4)]),
        _dag(list("RPPCD"), [(0, 1), (0, 2), (1, 3), (2, 4)]),
        _dag(list("ABC"), [(0, 1), (1, 2), (0, 2)], ["a", "b", "a"]),
        _dag(list("CBA"), [(2, 1), (1, 0), (2, 0)], ["a", "b", "a"]),
        _dag(list("ABC"), [(0, 1), (1, 2)], ["a", "b"]),
        _dag(list("ABC"), [(0, 1), (1, 2), (0, 2)], ["a", "b", "b"]),
        _dag(["R"] + ["P"] * 5 + ["Q"], [(0, i) for i in range(1, 6)] + [(i, 6) for i in range(1, 6)]),
        (
            sp.csr_matrix(
                ([1, 1, 0, 1, 1, 0], [2, 1, 3, 4, 4, 3], [0, 2, 4, 6, 6, 6]),
                shape=(5, 5),
            ),
            list("RPQST"), ["b", "a", "ignored", "a", "b", "ignored"],
        ),
        _dag(list("RPQST"), [(0, 1), (0, 2), (1, 4), (2, 4)], ["a", "b", "a", "b"]),
    ]
    vectors, mapping = _encode(graphs, eta)
    hist = [_histograms(g) for g in graphs]
    expected = np.array([[(1 - eta) * _l1(a[0], b[0]) + eta * _l1(a[1], b[1])
                          for b in hist] for a in hist])
    np.testing.assert_allclose(_distances(vectors, mapping), expected, atol=1e-12)
    np.testing.assert_allclose((vectors[mapping] ** 2).sum(axis=1), [len(g[1]) for g in graphs])
    assert mapping[5] == mapping[6]
    assert mapping[-2] == mapping[-1]
    assert (mapping[3] == mapping[4]) == (eta == 0)
    assert np.isclose(expected[3, 4], 4 * eta)


@pytest.mark.parametrize("eta", [0.0, 0.5, 1.0])
def test_native_string_tree_matches_path_dags(eta):
    words = ["", "A", "AB", "ABC", "ABA", "B", "BB", "AB", "𐀀", "𐀀B"]
    native, mapping = _encode(words, eta, "strings")
    dags, dag_mapping = _encode([_path(w) for w in words], eta)
    expected = np.zeros((len(words), len(words)))
    for i, x in enumerate(words):
        for j, y in enumerate(words):
            lcp = 0
            for a, b in zip(x, y):
                if a != b:
                    break
                lcp += 1
            if x != y:
                expected[i, j] = len(x) + len(y) - 2*lcp + 2*eta*(lcp > 0)
    np.testing.assert_allclose(_distances(native, mapping), expected, atol=1e-12)
    np.testing.assert_allclose(_distances(dags, dag_mapping), expected, atol=1e-12)
    np.testing.assert_allclose((native[mapping]**2).sum(axis=1), list(map(len, words)))


def test_delimiters_match_pretokenized_paths():
    words = ["AB.CD.EF", "AB.CD", "AB..EF", "", "AB.CD"]
    vectors, mapping = _encode(words, 0.3, "strings", split_on=["."])
    direct, direct_mapping = _encode([s.split(".") if s else [] for s in words], 0.3, "strings")
    np.testing.assert_allclose(_distances(vectors, mapping), _distances(direct, direct_mapping))


def test_regular_incidence_collision_is_deliberate():
    labels = ["A"]*4 + ["B"]*4
    cycle = [(i, 4+i) for i in range(4)] + [(i, 4+(i+1)%4) for i in range(4)]
    squares = [(i, 4+j) for i in range(4) for j in range(4) if i//2 == j//2]
    vectors, mapping = _encode([_dag(labels, cycle), _dag(labels, squares)], 0.5)
    assert vectors.shape[0] == 1
    np.testing.assert_array_equal(mapping, [0, 0])


@pytest.mark.parametrize("input_type", ["strings", "dag"])
def test_projection_repeatability_and_small_fixture_geometry(input_type):
    words = ["", "A", "AB", "ABA", "ABB", "AB", "B"]
    counts = [(0, 0), (1, 0), (7, 0), (7, 2), (70, 3), (7, 2)]
    graphs = words if input_type == "strings" else [
        _dag(["P"] * p + ["Q"] * q + (["R", "S"] if p == 70 else []), [])
        for p, q in counts
    ]
    exact, mapping = _encode(graphs, 0.5, input_type)
    projected, mapped = _encode(graphs, 0.5, input_type, 2048)
    repeat, repeat_mapping = _encode(graphs, 0.5, input_type, 2048)
    np.testing.assert_array_equal(mapped, mapping)
    np.testing.assert_array_equal(repeat_mapping, mapping)
    np.testing.assert_array_equal(projected, repeat)
    # A fixed-seed sanity check, not a universal projection guarantee.
    np.testing.assert_allclose(_distances(projected, mapping), _distances(exact, mapping), rtol=0.15, atol=1e-12)
    if input_type == "dag":
        # Include private features; one increment per chunk checks count carry.
        dimension = 7
        budget = exact.shape[0] * dimension * 8
        chunked, chunked_mapping = causal._graph_embedding(
            graphs, "dag", None, 0.5, dimension, np.random.RandomState(42), budget
        )
        projection = np.random.RandomState(42).standard_normal(
            (exact.shape[1], dimension)
        ) / np.sqrt(dimension)
        np.testing.assert_array_equal(chunked_mapping, mapping)
        np.testing.assert_allclose(chunked, exact @ projection, atol=1e-12)


def _lp_displacements(X, vectors, reference, distribution):
    """Independent oracle for unweighted reference displacements."""
    result = []
    for row in range(X.shape[0]):
        start, stop = X.indptr[row:row+2]
        points = vectors[X.indices[start:stop]]
        weights = X.data[start:stop]
        weights = weights / weights.sum()
        cost = cdist(reference, points, metric="sqeuclidean")
        r, s = cost.shape
        A = np.vstack((np.kron(np.eye(r), np.ones((1, s))), np.tile(np.eye(s), (1, r))))
        solve = linprog(cost.ravel(), A_eq=A, b_eq=np.r_[distribution, weights], bounds=(0, None), method="highs")
        assert solve.success
        b = (solve.x.reshape(r, s) @ points) / distribution[:, None]
        result.append((b - reference).ravel())
    return np.asarray(result)


def test_raw_lot_singletons_and_fixed_catalogue():
    graphs = ["", "ABC", "AB", "ABC", "ZZ", "never in train"]
    X = sp.eye(6, format="csr")[:5]
    model = CausalWassersteinVectorizer(input_type="strings", graph_dimension=None, reference_size=4, random_state=42)
    result = model.fit_transform(X, graphs=graphs)
    expected = model.graph_vectors_[model.catalogue_to_unique_[:5]]
    np.testing.assert_allclose(cdist(result, result, "sqeuclidean"), cdist(expected, expected, "sqeuclidean"), atol=1e-12)
    np.testing.assert_allclose(model.transform(X), result)
    assert model.catalogue_to_unique_[-1] not in model.reference_indices_
    new = np.array([[1, 0, 2, 3, 0, 1]])
    np.testing.assert_allclose(model.transform(new), model.transform(2*new))
    np.testing.assert_allclose(pickle.loads(pickle.dumps(model)).transform(new), model.transform(new))
    assert clone(model).get_params() == model.get_params()
    assert model.transform(sp.csr_matrix((0, 6))).shape == (0, result.shape[1])
    with pytest.raises(ValueError, match="columns"):
        model.transform([[1, 0]])
    with pytest.raises(ValueError, match="positive"):
        model.transform([[0]*6])


def test_svd_fit_transform_and_duplicate_cloud_masses():
    X = np.array([[1, 2, 0, 0], [0, 0, 1, 2], [0, 1, 1, 0], [1, 0, 1, 0]])
    model = CausalWassersteinVectorizer(input_type="strings", n_components=2, graph_dimension=8, random_state=13)
    result = model.fit_transform(X, graphs=["A", "A", "AB", "BB"])
    np.testing.assert_allclose(model.transform(X), result, atol=1e-12)
    refit = clone(model).fit(X, graphs=["A", "A", "AB", "BB"])
    np.testing.assert_allclose(refit.transform(X), result, atol=1e-12)
    assert result.shape == (4, 2)
    np.testing.assert_allclose(model.transform([[2, 1, 1, 0]]), model.transform([[3, 0, 1, 0]]), atol=1e-12)


def test_empty_graphs_cycle_and_memory():
    vectors, mapping = _encode([_path(""), _path("")], 0.5)
    assert vectors.shape == (1, 1)
    assert not vectors.any()
    np.testing.assert_array_equal(mapping, [0, 0])
    with pytest.raises(ValueError, match="cycle"):
        _encode([_dag(["A", "B"], [(0, 1), (1, 0)])], 0.5)
    with pytest.raises(MemoryError, match="Exact dense"):
        causal._graph_embedding([_path("AB")], "dag", None, 0.5, None, np.random.RandomState(1), 1)
    with pytest.raises(MemoryError, match="Projected"):
        causal._graph_embedding(
            ["AB", "AC"], "strings", None, 0.5, 7, np.random.RandomState(1), 2 * 7 * 8
        )
    counts = np.array([1, 1000, 100000])
    vectors, mapping = _encode([_dag(["P"] * n, []) for n in counts], 0.0)
    assert vectors.shape == (3, 3)
    np.testing.assert_allclose(_distances(vectors, mapping), abs(counts[:, None] - counts))


def test_real_lot_backend_against_independent_lp():
    graphs = ["", "A", "AB", "ABA", "ABC", "BCD", "XYQ", "XX", "XX"]
    X = np.random.RandomState(27).uniform(0.1, 2, size=(7, len(graphs)))
    X[0, [0, 2, 7]] = 0
    X[2, [0, 1, 3, 8]] = 0
    model = CausalWassersteinVectorizer(
        input_type="strings", graph_dimension=8, reference_size=3, random_state=67
    )
    result = model.fit_transform(X, graphs=graphs)
    weights = np.zeros((X.shape[0], model.graph_vectors_.shape[0]))
    for column, unique in enumerate(model.catalogue_to_unique_):
        weights[:, unique] += X[:, column]
    expected = _lp_displacements(
        sp.csr_matrix(weights), model.graph_vectors_, model.reference_vectors_,
        model.reference_distribution_,
    ) * np.sqrt(model.reference_distribution_[0])
    np.testing.assert_allclose(result, expected, atol=1e-10)
    np.testing.assert_allclose(model.transform(X), expected, atol=1e-10)


def test_raw_fit_does_not_solve_training_transports(monkeypatch):
    def unexpected(*args):
        pytest.fail("fit without SVD should not solve training transports")

    monkeypatch.setattr(causal, "_lot_displacements", unexpected)
    model = CausalWassersteinVectorizer(input_type="strings", random_state=7)
    model.fit([[1, 1]], graphs=["A", "B"])
    assert model.n_features_out_ == 2 * model.graph_dimension


def test_real_backend_does_not_truncate_large_support():
    graphs = [(str(i),) for i in range(260)]
    model = CausalWassersteinVectorizer(
        input_type="strings", graph_dimension=8, reference_size=1, random_state=7
    )
    X = np.arange(1, 261, dtype=float)[None, :]
    result = model.fit_transform(X, graphs=graphs)
    points = model.graph_vectors_[model.catalogue_to_unique_]
    expected = (X / X.sum()) @ points - model.reference_vectors_
    np.testing.assert_allclose(result, expected, atol=1e-10)
    np.testing.assert_allclose(model.transform(X), expected, atol=1e-10)
