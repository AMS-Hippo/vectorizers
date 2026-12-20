"""Causal graph features and fixed-reference Wasserstein vectorization.

Incoming histories and one outgoing refinement define a hierarchy of
vertex features. Its count geometry uses the histogram construction of
Kriege, Giscard and Wilson (2016); the cloud representation uses linear
optimal transportation (Wang et al., 2013).
"""

import numba
import numpy as np
import scipy.sparse as sp
from numba import types
from numba.typed import Dict
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd
from sklearn.utils.validation import check_is_fitted

from .wasserstein_dag_vectorizer import (
    _TRIPLE,
    _build_trie,
    _compress_trie,
    _dag_history_codes,
    _dag_inputs,
    _dag_order_and_parents,
    _prepare_cloud_weights,
    _sort_layers,
    _sparse_vectors,
    _string_records,
)


@numba.njit(nogil=True, cache=True)
def _outgoing_codes(indptr, indices, active, codes, edge_types, dictionary):
    result = np.empty(codes.size, dtype=np.int64)
    for v in range(codes.size):
        state = dictionary.setdefault(
            (np.int64(-1), np.int64(-1), codes[v]), np.int64(len(dictionary))
        )
        start, stop = indptr[v], indptr[v + 1]
        if stop - start <= 2:
            # Paths and binary forks need no filtering or sorting arrays.
            first, second = start, stop - 1
            if stop - start == 2 and active[first] and active[second]:
                first_key = (edge_types[first], codes[indices[first]])
                second_key = (edge_types[second], codes[indices[second]])
                if second_key < first_key:
                    first, second = second, first
            for j in range(stop - start):
                entry = first if j == 0 else second
                if active[entry]:
                    state = dictionary.setdefault(
                        (state, edge_types[entry], codes[indices[entry]]),
                        np.int64(len(dictionary)),
                    )
            result[v] = state
            continue
        children = indices[start:stop][active[start:stop]]
        child_types = edge_types[start:stop][active[start:stop]]
        child_codes = codes[children]
        by_code = child_codes.argsort(kind="mergesort")
        by_type = child_types[by_code].argsort(kind="mergesort")
        for i in by_type:
            j = by_code[i]
            state = dictionary.setdefault(
                (state, child_types[j], child_codes[j]), np.int64(len(dictionary))
            )
        result[v] = state
    return result


@numba.njit(nogil=True, cache=True)
def _count_sorted(codes, offsets):
    indices = np.empty(codes.size, dtype=np.int64)
    counts = np.empty(codes.size, dtype=np.int64)
    indptr = np.zeros(offsets.size, dtype=np.int64)
    used = 0
    for row in range(offsets.size - 1):
        start = offsets[row]
        for j in range(start, offsets[row + 1]):
            if j == start or codes[j] != codes[j - 1]:
                indices[used] = codes[j]
                counts[used] = 1
                used += 1
            else:
                counts[used - 1] += 1
        indptr[row + 1] = used
    return counts[:used], indices[:used], indptr


def _histogram(codes, sizes, n_codes):
    groups = np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)
    sorted_codes, offsets, _ = _sort_layers(
        np.concatenate(codes), groups, n_codes, len(sizes), False
    )
    data, indices, indptr = _count_sorted(sorted_codes, offsets)
    return sp.csr_matrix((data, indices, indptr), shape=(len(sizes), n_codes))


def _dag_histograms(graphs, eta):
    incoming_dict = Dict.empty(key_type=_TRIPLE, value_type=types.int64)
    if eta > 0:
        outgoing_dict = Dict.empty(key_type=_TRIPLE, value_type=types.int64)
    incoming_codes, outgoing_codes, sizes = [], [], []
    for i, (adjacency, active, labels, edge_types) in enumerate(_dag_inputs(graphs)):
        order, _, incoming, parents, entries = _dag_order_and_parents(
            adjacency.indptr, adjacency.indices, active
        )
        if order.size != labels.size:
            raise ValueError(f"DAG {i} contains a directed cycle.")
        codes = _dag_history_codes(
            order, incoming, parents, entries, labels, edge_types, incoming_dict
        )
        sizes.append(codes.size)
        if eta < 1:
            incoming_codes.append(codes)
        if eta > 0:
            outgoing_codes.append(_outgoing_codes(
                adjacency.indptr, adjacency.indices, active, codes, edge_types,
                outgoing_dict,
            ))
    blocks = []
    if eta < 1:
        blocks.append((_histogram(incoming_codes, sizes, len(incoming_dict)), 1 - eta))
    if eta > 0:
        blocks.append((_histogram(outgoing_codes, sizes, len(outgoing_dict)), eta))
    return blocks


def _unique_histograms(blocks):
    # The refined histogram determines the incoming histogram when eta > 0.
    hist = blocks[-1][0]
    lookup, unique = {}, []
    mapping = np.empty(hist.shape[0], dtype=np.int64)
    for row in range(hist.shape[0]):
        start, stop = hist.indptr[row:row + 2]
        key = (hist.indices[start:stop].tobytes(), hist.data[start:stop].tobytes())
        index = lookup.get(key)
        if index is None:
            index = len(unique)
            lookup[key] = index
            unique.append(row)
        mapping[row] = index
    return [(hist[unique], weight) for hist, weight in blocks], mapping


@numba.njit(nogil=True, cache=True)
def _count_groups(indptr, indices, counts, n_rows):
    """Group CSC entries by feature and observed positive count."""
    rows = np.empty(counts.size, dtype=np.int64)
    offsets = np.empty(counts.size + 1, dtype=np.int64)
    gaps = np.empty(counts.size, dtype=np.int64)
    resets = np.empty(counts.size, dtype=np.bool_)
    private = np.zeros(n_rows, dtype=np.int64)
    used, cursor = 0, 0
    for feature in range(indptr.size - 1):
        start, stop = indptr[feature], indptr[feature + 1]
        if start == stop:
            continue
        if stop - start == 1:
            # Features seen in just one graph affect only its squared norm.
            private[indices[start]] += counts[start]
            continue
        order = counts[start:stop].argsort(kind="mergesort")
        previous = 0
        for j in range(order.size):
            entry = start + order[j]
            count = counts[entry]
            if count != previous:
                offsets[used] = cursor + j
                gaps[used] = count - previous
                resets[used] = previous == 0
                used += 1
                previous = count
            rows[cursor + j] = indices[entry]
        cursor += stop - start
    offsets[used] = cursor
    return rows[:cursor], offsets[:used + 1], gaps[:used], resets[:used], private


@numba.njit(nogil=True, cache=True)
def _exact_counts(rows, offsets, gaps, resets, weight, column, result):
    values = np.sqrt(weight * gaps)
    first = 0
    for group in range(gaps.size):
        if resets[group]:
            first = group
        for j in range(offsets[group], offsets[group + 1]):
            result[rows[j], column + first:column + group + 1] = values[first:group + 1]


@numba.njit(nogil=True, cache=True)
def _project_counts(rows, offsets, gaps, resets, start, normal, scale, current, result):
    for i in range(normal.shape[0]):
        group = start + i
        if resets[group]:
            current[:] = 0
        current += np.sqrt(gaps[group]) * scale * normal[i]
        for j in range(offsets[group], offsets[group + 1]):
            result[rows[j]] += current


def _histogram_embedding(blocks, dimension, rng, budget):
    n = blocks[0][0].shape[0]
    private = np.zeros(n)
    groups = []
    for hist, weight in blocks:
        csc = hist.tocsc()
        group = _count_groups(csc.indptr, csc.indices, csc.data, n)
        private += weight * group[-1]
        groups.append((group[:-1], weight))
    private_rows = np.flatnonzero(private)
    exact = dimension is None
    width = (
        max(1, sum(group[2].size for group, _ in groups) + private_rows.size)
        if exact else dimension
    )
    if n * width * 8 > budget:
        kind = "Exact dense" if exact else "Projected"
        raise MemoryError(f"{kind} graph vectors exceed memory_size; use a smaller graph_dimension.")
    result = np.zeros((n, width))
    column = 0
    block = max(1, min(4096, budget // (8 * width) - n))
    for group, weight in groups:
        rows, offsets, gaps, resets = group
        if exact:
            _exact_counts(rows, offsets, gaps, resets, weight, column, result)
            column += gaps.size
        else:
            current = np.zeros(width)
            # Bound Gaussian scratch space and preserve state across chunks.
            for start in range(0, gaps.size, block):
                stop = min(gaps.size, start + block)
                normal = rng.standard_normal((stop - start, width))
                _project_counts(
                    rows, offsets, gaps, resets, start, normal,
                    np.sqrt(weight / width), current, result,
                )
    if exact:
        result[private_rows, column + np.arange(private_rows.size)] = np.sqrt(private[private_rows])
    else:
        for start in range(0, private_rows.size, block):
            rows = private_rows[start:start + block]
            result[rows] += rng.standard_normal((rows.size, width)) * np.sqrt(private[rows, None] / width)
    return result


@numba.njit(nogil=True, cache=True)
def _unique_atom_nodes(atom_nodes, n_nodes):
    lookup = np.full(n_nodes, -1, dtype=np.int64)
    supported = np.empty(atom_nodes.size, dtype=np.int64)
    mapping = np.empty(atom_nodes.size, dtype=np.int64)
    used = 0
    for i, node in enumerate(atom_nodes):
        if lookup[node] < 0:
            lookup[node] = used
            supported[used] = node
            used += 1
        mapping[i] = lookup[node]
    return supported[:used], mapping


def _string_tree(graphs, split_on, eta):
    tokens, offsets = _string_records(graphs, split_on)
    parents, weights, atom_nodes = _compress_trie(
        _build_trie(tokens, offsets, None), "additive", 0.5, 1, np.float64
    )
    weights[parents == 0] -= eta
    supported, mapping = _unique_atom_nodes(atom_nodes, parents.size)
    # Merge terminal edges into ordinary leaf edges, but not internal cuts.
    if eta > 0:
        has_children = np.zeros(parents.size, dtype=bool)
        has_children[parents[1:]] = True
        leaves = supported[(supported != 0) & ~has_children[supported]]
        weights[leaves] += eta
        internal = np.flatnonzero((supported != 0) & has_children[supported])
        nodes = supported[internal].copy()
        supported[internal] = parents.size + np.arange(nodes.size)
        parents = np.r_[parents, nodes]
        weights = np.r_[weights, np.full(nodes.size, eta)]
    return parents, weights, supported, mapping


def _tree_embedding(parents, weights, supported):
    n = supported.size
    indices = np.arange(n, dtype=np.int64)
    data, columns, indptr = _sparse_vectors(
        np.arange(n + 1, dtype=np.int64), indices, np.ones(n), supported,
        parents, np.sqrt(weights),
    )
    return sp.csr_matrix((data, columns, indptr), shape=(n, parents.size - 1))


@numba.njit(nogil=True, cache=True)
def _accumulate_tree(parents, vectors):
    for node in range(1, parents.size):
        vectors[node] += vectors[parents[node]]
    return vectors


def _graph_embedding(graphs, input_type, split_on, eta, dimension, rng, budget):
    if input_type == "dag":
        blocks, mapping = _unique_histograms(_dag_histograms(graphs, eta))
        return _histogram_embedding(blocks, dimension, rng, budget), mapping
    parents, weights, supported, mapping = _string_tree(graphs, split_on, eta)
    if dimension is not None:
        if parents.size * dimension * 8 > budget:
            raise MemoryError("Projected graph vectors exceed memory_size.")
        vectors = rng.standard_normal((parents.size, dimension))
        vectors *= np.sqrt(weights[:, None] / dimension)
        return np.ascontiguousarray(_accumulate_tree(parents, vectors)[supported]), mapping
    # All-empty catalogues need one zero dimension for the transport backend.
    width = max(1, parents.size - 1)
    if supported.size * width * 8 > budget:
        raise MemoryError("Exact dense graph vectors exceed memory_size; use graph_dimension.")
    if parents.size == 1:
        return np.zeros((supported.size, 1)), mapping
    features = _tree_embedding(parents, weights, supported)
    return features.toarray(), mapping


def _coalesce_weights(X, mapping, n_unique):
    # Both encoders retain the first occurrence of each support class.
    if n_unique == mapping.size:
        return X
    result = sp.csr_matrix(
        (X.data, mapping[X.indices], X.indptr.copy()), shape=(X.shape[0], n_unique)
    )
    result.sum_duplicates()
    return result


def _lot_displacements(X, vectors, reference, distribution):
    # Reuse the library kernel rather than another transport solver.
    from pynndescent.distances import named_distances
    from .linear_optimal_transport import lot_vectors_sparse_internal

    return lot_vectors_sparse_internal(
        X.indptr, X.indices, X.data, vectors, reference, distribution,
        metric=named_distances["sqeuclidean"],
        max_distribution_size=vectors.shape[0], spherical_vectors=False,
    )


def _raw_lot(X, vectors, reference, distribution):
    result = _lot_displacements(X, vectors, reference, distribution)
    # Uniform reference: aLOT uses sqrt(reference mass) for each block.
    result *= np.sqrt(distribution[0])
    return result


def _memory_bytes(memory_size):
    from .utils import str_to_bytes

    return str_to_bytes(memory_size)


class CausalWassersteinVectorizer(TransformerMixin, BaseEstimator):
    """Approximate Wasserstein vectors for clouds of labelled DAGs or strings.

    The graph ground cost is the weighted L1 distance between incoming
    history counts and outgoing-refined history counts. Its exact graph
    embedding has squared Euclidean distances. Gaussian projection, when
    requested, approximates these costs. Cloud vectors use fixed-reference
    LOT: their squared Euclidean distances approximate W1 under the graph
    cost, even when graph_dimension and n_components are None.

    Parameters
    ----------
    input_type : {"dag", "strings"}, default="dag"
        A DAG is (adjacency, labels) or (csr_adjacency, labels, edge_types).
        Nonzero adjacency entry (u, v) is an edge u -> v. Edge types align
        with the input CSR stored entries; explicitly zero entries are
        ignored. Labels and edge types are hashable. Strings may also be
        pretokenized hashable sequences. Original edges are preserved.
    eta : float, default=0.5
        Weight of outgoing-refined history counts, between zero and one.
        Zero skips the outgoing pass. Repeated histories are allowed.
    graph_dimension : int or None, default=128
        Gaussian graph projection dimension; None uses exact graph features
        compressed to observed count levels. Features private to one graph
        are combined into one coordinate for that graph. Both compressions
        preserve all graph costs on the fitted catalogue.
    reference_size : int, default=32
        Maximum number of distinct training support classes in the uniform
        reference, sampled without replacement.
    n_components : int or None, default=None
        Optional uncentered SVD of the raw LOT vectors; None retains all
        reference displacement coordinates. A requested dimension at least
        the raw width skips SVD. Fit without SVD selects the reference but
        does not solve the training transports.
    normalize : bool, default=True
        Normalize positive cloud rows; otherwise require unit row mass.
    memory_size : str, default="2G"
        Budget for individual dense graph and training LOT arrays. This is
        not a bound on peak process memory. Out-of-core SVD is not yet used.
    random_state : int, RandomState or None, default=None
        Random seed for graph projection, reference selection and SVD.
    split_on : list of str or None, default=None
        Literal nonempty delimiters for strings, with longer matches first.
        None uses the native character path; an empty list keeps each whole
        nonempty string as a token. Empty strings have no tokens.

    Attributes
    ----------
    graph_vectors_ : ndarray
        One graph vector per distinct causal feature class.
    catalogue_to_unique_ : ndarray
        Row of graph_vectors_ for each original catalogue column.
    reference_vectors_, reference_distribution_ : ndarray
        Fitted reference vectors and their uniform probability weights.
    components_ : ndarray or None
        Optional final SVD basis.

    Notes
    -----
    Rows of X are probability clouds; graphs= supplies the fixed catalogue
    during fitting. Transform accepts new weights, not new support graphs.
    Graph counts are not normalized by graph size. Repeated-history collisions
    can identify nonisomorphic DAGs; the distance is a pseudometric in general.
    Output comparisons use squared Euclidean distance, not cosine or L1.
    Reference transports use the library's network-simplex solver. The LOT
    cloud representation remains an approximation, including when the graph
    features are exact; reference_size=1 retains only the mean graph vector.

    References
    ----------
    .. [1] Kriege, N. M., Giscard, P.-L., and Wilson, R. C. (2016).
           On Valid Optimal Assignment Kernels and Applications to Graph
           Classification. Advances in Neural Information Processing Systems 29.
    .. [2] Wang, W., Slepcev, D., Basu, S., Ozolek, J. A., and Rohde, G. K.
           (2013). A Linear Optimal Transportation Framework for Quantifying
           and Visualizing Variations in Sets of Images. International Journal
           of Computer Vision 101, 254-269.
    """

    def __init__(
        self, input_type="dag", eta=0.5, graph_dimension=128,
        reference_size=32, n_components=None, normalize=True,
        memory_size="2G", random_state=None, split_on=None,
    ):
        self.input_type = input_type
        self.eta = eta
        self.graph_dimension = graph_dimension
        self.reference_size = reference_size
        self.n_components = n_components
        self.normalize = normalize
        self.memory_size = memory_size
        self.random_state = random_state
        self.split_on = split_on

    def _validate_parameters(self):
        if self.input_type not in ("dag", "strings"):
            raise ValueError("input_type must be 'dag' or 'strings'.")
        if not np.isscalar(self.eta) or not np.isfinite(self.eta) or not 0 <= self.eta <= 1:
            raise ValueError("eta must be between zero and one.")
        for name in ("graph_dimension", "reference_size", "n_components"):
            value = getattr(self, name)
            if value is None and name != "reference_size":
                continue
            if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.split_on is not None:
            if self.input_type != "strings" or not isinstance(self.split_on, list):
                raise ValueError("split_on must be a list and is only valid for strings.")
            if any(not isinstance(x, str) or not x for x in self.split_on):
                raise ValueError("split_on must contain nonempty literal strings.")
        if not isinstance(self.normalize, (bool, np.bool_)):
            raise ValueError("normalize must be a boolean.")

    def _fit_transform(self, X, graphs, return_embedding):
        self._validate_parameters()
        if graphs is None:
            raise ValueError("Supply the fixed support catalogue using graphs=.")
        graphs = list(graphs)
        if not graphs:
            raise ValueError("The support catalogue must contain at least one atom.")
        weights = _prepare_cloud_weights(X, len(graphs), np.float64, self.normalize)
        if weights.shape[0] == 0:
            raise ValueError("At least one training cloud is required to fit a reference.")
        budget = _memory_bytes(self.memory_size)
        if budget <= 0:
            raise ValueError("memory_size must be positive.")
        rng = check_random_state(self.random_state)
        seeds = rng.randint(np.iinfo(np.int32).max, size=3)
        vectors, mapping = _graph_embedding(
            graphs, self.input_type, self.split_on, float(self.eta),
            self.graph_dimension, check_random_state(seeds[0]), budget,
        )
        weights = _coalesce_weights(weights, mapping, vectors.shape[0])
        support = np.unique(weights.indices)
        size = min(self.reference_size, support.size)
        indices = check_random_state(seeds[1]).choice(support, size, replace=False)
        reference = np.ascontiguousarray(vectors[indices])
        distribution = np.full(size, 1.0 / size)
        dimension = reference.size
        compress = self.n_components is not None and self.n_components < dimension
        components, raw = None, None
        if compress and self.n_components > weights.shape[0]:
            raise ValueError("n_components exceeds the number of training clouds.")
        if return_embedding or compress:
            if weights.shape[0] * dimension * 8 > budget:
                raise MemoryError("Raw training LOT vectors exceed memory_size.")
            raw = _raw_lot(weights, vectors, reference, distribution)
            if compress:
                _, _, components = randomized_svd(
                    raw, n_components=self.n_components, random_state=int(seeds[2])
                )
                dimension = components.shape[0]
                if return_embedding:
                    raw = raw @ components.T
        self.graph_vectors_, self.catalogue_to_unique_ = vectors, mapping
        self.reference_vectors_, self.reference_distribution_ = reference, distribution
        self.reference_indices_ = indices
        self.components_ = components
        self.n_features_in_ = len(graphs)
        self.n_features_out_ = dimension
        self.metric_ = "sqeuclidean"
        return raw

    def fit(self, X, y=None, graphs=None, **fit_params):
        """Fit the fixed support catalogue and reference.

        Parameters
        ----------
        X : array-like or sparse matrix of shape (n_clouds, n_graphs)
            Nonnegative weights on the support catalogue, one cloud per row.
        y : ignored
        graphs : sequence of length n_graphs
            Fixed catalogue, in the format selected by input_type.

        Returns
        -------
        self : CausalWassersteinVectorizer
            Fitted estimator.
        """
        self._fit_transform(X, graphs, False)
        return self

    def fit_transform(self, X, y=None, graphs=None, **fit_params):
        """Fit the catalogue and return training cloud vectors.

        Accepts the same parameters as fit. Returns an ndarray of shape
        (n_clouds, n_features_out_) for squared Euclidean comparisons.
        """
        return self._fit_transform(X, graphs, True)

    def transform(self, X):
        """Vectorize new weights over the fitted catalogue.

        Parameters
        ----------
        X : array-like or sparse matrix of shape (n_clouds, n_graphs)
            Nonnegative cloud weights, with columns in fitted catalogue order.

        Returns
        -------
        vectors : ndarray of shape (n_clouds, n_features_out_)
            LOT coordinates, optionally compressed by the fitted SVD.
        """
        check_is_fitted(self, ["graph_vectors_", "catalogue_to_unique_", "reference_vectors_"])
        weights = _prepare_cloud_weights(X, self.n_features_in_, np.float64, self.normalize)
        weights = _coalesce_weights(weights, self.catalogue_to_unique_, self.graph_vectors_.shape[0])
        budget = _memory_bytes(self.memory_size)
        if weights.shape[0] * self.n_features_out_ * 8 > budget:
            raise MemoryError("Output cloud vectors exceed memory_size.")
        block = max(1, budget // (8 * self.reference_vectors_.size))
        output = np.empty((weights.shape[0], self.n_features_out_))
        for start in range(0, weights.shape[0], block):
            stop = min(weights.shape[0], start + block)
            raw = _raw_lot(
                weights[start:stop], self.graph_vectors_, self.reference_vectors_,
                self.reference_distribution_,
            )
            output[start:stop] = raw if self.components_ is None else raw @ self.components_.T
        return output

    def get_feature_names_out(self, input_features=None):
        """Return names for the fitted LOT coordinates."""
        check_is_fitted(self, ["n_features_out_"])
        if input_features is not None and len(input_features) != self.n_features_in_:
            raise ValueError("input_features must match the catalogue column count.")
        return np.asarray([f"lot_{i}" for i in range(self.n_features_out_)], dtype=object)
