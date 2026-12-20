"""Exact tree-Wasserstein vectors for clouds of strings or labelled DAGs.

Coordinates are weighted subtree masses. Manhattan distance is the tree
transport cost (Evans and Matsen, 2012; Mathey-Prevot and Valette, 2023).
Powered exponential heights give the ultrametric construction discussed
by Kloeckner (2015).
The support catalogue and output coordinates are fixed at fit time.
"""

import re

import numba
import numpy as np
import scipy.sparse as sp
from numba import types
from numba.typed import Dict
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted


_PAIR = types.UniTuple(types.int64, 2)
_TRIPLE = types.UniTuple(types.int64, 3)


@numba.njit(nogil=True, cache=True)
def _build_trie(tokens, offsets, record_sizes):
    children = Dict.empty(key_type=_PAIR, value_type=types.int64)
    parents = np.empty(tokens.size + 1, dtype=np.int64)
    depths = np.empty(tokens.size + 1, dtype=np.int64)
    sizes = np.empty(tokens.size + 1, dtype=np.int64)
    child_counts = np.zeros(tokens.size + 1, dtype=np.int64)
    positions = np.empty(offsets.size - 1, dtype=np.int64)
    parents[0], depths[0], sizes[0] = -1, 0, 0
    used = 1
    for i in range(positions.size):
        node = 0
        for j in range(offsets[i], offsets[i + 1]):
            token = np.int64(tokens[j])
            key = (np.int64(node), token)
            child = children.setdefault(key, np.int64(used))
            if child == used:
                used += 1
                parents[child] = node
                depths[child] = depths[node] + 1
                step = 1
                if record_sizes is not None:
                    step = record_sizes[token]
                sizes[child] = sizes[node] + step
                child_counts[node] += 1
            node = child
        positions[i] = node
    return (
        parents[:used], depths[:used], sizes[:used],
        child_counts[:used], positions,
    )


@numba.njit(nogil=True, cache=True)
def _dag_order_and_parents(indptr, indices, active):
    n = indptr.size - 1
    incoming = np.zeros(n + 1, dtype=np.int64)
    for j in range(indices.size):
        if active[j]:
            incoming[indices[j] + 1] += 1
    for v in range(n):
        incoming[v + 1] += incoming[v]
    parent_vertices = np.empty(incoming[-1], dtype=np.int64)
    parent_entries = np.empty(incoming[-1], dtype=np.int64)
    cursor = incoming[:-1].copy()
    for u in range(n):
        for j in range(indptr[u], indptr[u + 1]):
            if active[j]:
                v = indices[j]
                parent_vertices[cursor[v]] = u
                parent_entries[cursor[v]] = j
                cursor[v] += 1
    remaining = np.empty(n, dtype=np.int64)
    for v in range(n):
        remaining[v] = incoming[v + 1] - incoming[v]
    depths = np.zeros(n, dtype=np.int64)
    order = np.empty(n, dtype=np.int64)
    end = 0
    for v in range(n):
        if remaining[v] == 0:
            order[end] = v
            depths[v] = 1
            end += 1
    head = 0
    while head < end:
        u = order[head]
        head += 1
        for j in range(indptr[u], indptr[u + 1]):
            if active[j]:
                v = indices[j]
                depths[v] = max(depths[v], depths[u] + 1)
                remaining[v] -= 1
                if remaining[v] == 0:
                    order[end] = v
                    end += 1
    return order[:end], depths, incoming, parent_vertices, parent_entries


@numba.njit(nogil=True, cache=True)
def _dag_history_codes(
    order, incoming, parent_vertices, parent_entries, labels, edge_types,
    dictionary,
):
    """Intern exact history signatures as paths of three-integer keys."""
    codes = np.empty(order.size, dtype=np.int64)
    for v in order:
        # Negative markers separate label starts from nonnegative transitions.
        state = dictionary.setdefault(
            (np.int64(-1), np.int64(-1), labels[v]), np.int64(len(dictionary))
        )
        start, stop = incoming[v], incoming[v + 1]
        if stop - start == 2:
            first, second = start, start + 1
            first_key = (edge_types[parent_entries[first]], codes[parent_vertices[first]])
            second_key = (edge_types[parent_entries[second]], codes[parent_vertices[second]])
            if second_key < first_key:
                first, second = second, first
            # A two-parent join needs one comparison and no sorting arrays.
            for j in (first, second):
                state = dictionary.setdefault(
                    (state, edge_types[parent_entries[j]],
                     codes[parent_vertices[j]]),
                    np.int64(len(dictionary)),
                )
        elif stop - start > 2:
            parent_codes = codes[parent_vertices[start:stop]]
            parent_types = edge_types[parent_entries[start:stop]]
            # Stable sorts give lexicographic order and an O(d log d) bound.
            by_code = parent_codes.argsort(kind="mergesort")
            by_type = parent_types[by_code].argsort(kind="mergesort")
            for i in by_type:
                j = by_code[i]
                state = dictionary.setdefault(
                    (state, parent_types[j], parent_codes[j]),
                    np.int64(len(dictionary)),
                )
        else:
            # Paths and sources need no temporary list or sort.
            for j in range(start, stop):
                state = dictionary.setdefault(
                    (state, edge_types[parent_entries[j]],
                     codes[parent_vertices[j]]),
                    np.int64(len(dictionary)),
                )
        codes[v] = state
    return codes


@numba.njit(nogil=True, cache=True)
def _sort_layers(codes, groups, n_codes, n_groups, check_injective):
    """Stable counting sorts by code, then group; check during final write."""
    code_starts = np.zeros(n_codes + 1, dtype=np.int64)
    group_starts = np.zeros(n_groups + 1, dtype=np.int64)
    for i in range(codes.size):
        code_starts[codes[i] + 1] += 1
        group_starts[groups[i] + 1] += 1
    for i in range(n_codes):
        code_starts[i + 1] += code_starts[i]
    for i in range(n_groups):
        group_starts[i + 1] += group_starts[i]
    cursor = code_starts[:-1].copy()
    by_code = np.empty(codes.size, dtype=np.int64)
    for i in range(codes.size):
        c = codes[i]
        by_code[cursor[c]] = i
        cursor[c] += 1
    cursor = group_starts[:-1].copy()
    result = np.empty(codes.size, dtype=np.int64)
    invalid_group = -1
    for j in range(by_code.size):
        i = by_code[j]
        g, c = groups[i], codes[i]
        pos = cursor[g]
        if check_injective and pos > group_starts[g]:
            if result[pos - 1] == c and invalid_group < 0:
                invalid_group = g
        result[pos] = c
        cursor[g] += 1
    return result, group_starts, invalid_group


@numba.njit(nogil=True, cache=True)
def _subtree_mass(indptr, indices, data, row, atom_nodes, parents, mass):
    mass[:] = 0
    for j in range(indptr[row], indptr[row + 1]):
        mass[atom_nodes[indices[j]]] += data[j]
    for node in range(parents.size - 1, 0, -1):
        mass[parents[node]] += mass[node]
    return mass


@numba.njit(nogil=True, cache=True)
def _dense_vectors(indptr, indices, data, atom_nodes, parents, weights):
    result = np.empty((indptr.size - 1, parents.size - 1), dtype=data.dtype)
    mass = np.empty(parents.size, dtype=data.dtype)
    for row in range(indptr.size - 1):
        _subtree_mass(indptr, indices, data, row, atom_nodes, parents, mass)
        for node in range(1, parents.size):
            result[row, node - 1] = mass[node] * weights[node]
    return result


@numba.njit(nogil=True, cache=True)
def _mark_paths(indptr, indices, data, row, atom_nodes, parents,
                seen, stamp, touched, limit):
    count = 0
    for j in range(indptr[row], indptr[row + 1]):
        if data[j] == 0:
            continue
        node = atom_nodes[indices[j]]
        while node > 0 and seen[node] != stamp:
            seen[node] = stamp
            touched[count] = node
            count += 1
            if count >= limit:
                return -1
            node = parents[node]
    return count


@numba.njit(nogil=True, cache=True)
def _sparse_vectors(indptr, indices, data, atom_nodes, parents, weights):
    n_rows, n_nodes = indptr.size - 1, parents.size
    seen = np.zeros(n_nodes, dtype=np.int64)
    touched = np.empty(n_nodes, dtype=np.int64)
    mass = np.empty(n_nodes, dtype=data.dtype)
    full_rows = np.zeros(n_rows, dtype=np.bool_)
    out_indptr = np.zeros(indptr.size, dtype=np.int64)
    bits, size = 0, n_nodes
    while size:
        bits += 1
        size //= 2
    # Bound both discovery overhead and active-node sorting by O(n_nodes).
    limit = max(32, n_nodes // max(16, bits))
    for row in range(n_rows):
        active = -1
        if indptr[row + 1] - indptr[row] < limit:
            active = _mark_paths(
                indptr, indices, data, row, atom_nodes, parents,
                seen, row + 1, touched, limit,
            )
        count = 0
        if active < 0:
            full_rows[row] = True
            _subtree_mass(indptr, indices, data, row, atom_nodes, parents, mass)
            for node in range(1, n_nodes):
                if mass[node] != 0 and weights[node] != 0:
                    count += 1
        else:
            for j in range(active):
                if weights[touched[j]] != 0:
                    count += 1
        out_indptr[row + 1] = out_indptr[row] + count

    out_indices = np.empty(out_indptr[-1], dtype=np.int64)
    out_data = np.empty(out_indptr[-1], dtype=data.dtype)
    for row in range(n_rows):
        cursor = out_indptr[row]
        if full_rows[row]:
            _subtree_mass(indptr, indices, data, row, atom_nodes, parents, mass)
            for node in range(1, n_nodes):
                if mass[node] != 0 and weights[node] != 0:
                    out_indices[cursor] = node - 1
                    out_data[cursor] = mass[node] * weights[node]
                    cursor += 1
            continue
        active = _mark_paths(
            indptr, indices, data, row, atom_nodes, parents,
            seen, n_rows + row + 1, touched, n_nodes,
        )
        nodes = touched[:active]
        nodes = nodes[nodes.argsort(kind="mergesort")]
        for node in nodes:
            mass[node] = 0
        for j in range(indptr[row], indptr[row + 1]):
            if data[j] == 0:
                continue
            node = atom_nodes[indices[j]]
            if node > 0:
                mass[node] += data[j]
        # Parent IDs precede child IDs; retain the full-scan summation order.
        for j in range(active - 1, -1, -1):
            node = nodes[j]
            parent = parents[node]
            if parent > 0:
                mass[parent] += mass[node]
        for node in nodes:
            if weights[node] != 0:
                out_indices[cursor] = node - 1
                out_data[cursor] = mass[node] * weights[node]
                cursor += 1
    return out_data, out_indices, out_indptr


@numba.njit(nogil=True, cache=True)
def _prepare_row_weights(indptr, data, normalize, tolerance):
    """Return 0, or an error code for negative, invalid, or nonunit mass."""
    for row in range(indptr.size - 1):
        total, correction = 0.0, 0.0
        start, stop = indptr[row], indptr[row + 1]
        for j in range(start, stop):
            value = np.float64(data[j])
            if value < 0:
                return 1
            # Compensated totals keep large normalized rows within tolerance.
            adjusted = value - correction
            updated = total + adjusted
            correction = (updated - total) - adjusted
            total = updated
        if total <= 0 or not np.isfinite(total):
            return 2
        if normalize:
            for j in range(start, stop):
                data[j] /= total
        elif abs(total - 1.0) > tolerance:
            return 3
    return 0


def _intern(dictionary, key):
    try:
        value = dictionary.get(key)
        if value is None:
            value = len(dictionary)
            dictionary[key] = value
        return value
    except TypeError as exc:
        raise ValueError("Vertex labels, edge types, and tokens must be hashable.") from exc


def _string_records(graphs, split_on):
    # The default all-string path never constructs a delimiter parser or DAG.
    if split_on is None and all(isinstance(text, str) for text in graphs):
        lengths = np.fromiter((len(text) for text in graphs), dtype=np.int64)
        offsets = np.concatenate((np.zeros(1, dtype=np.int64), lengths.cumsum()))
        packed = "".join(graphs).encode("utf-32-le", errors="surrogatepass")
        return np.frombuffer(packed, dtype="<u4"), offsets
    splitter, separator = None, None
    if split_on:
        delimiters = sorted(set(split_on), key=lambda x: (-len(x), x))
        if len(delimiters) == 1:
            separator = delimiters[0]
        else:
            splitter = re.compile("|".join(re.escape(x) for x in delimiters))
    dictionary, tokens, offsets = {}, [], [0]
    for graph in graphs:
        if split_on is not None:
            if not isinstance(graph, str):
                raise ValueError("split_on requires strings, not pretokenized sequences.")
            if graph == "":
                sequence = ()
            elif separator is not None:
                sequence = graph.split(separator)
            elif splitter is not None:
                sequence = splitter.split(graph)
            else:
                sequence = (graph,)
        else:
            sequence = graph
        try:
            for token in sequence:
                tokens.append(_intern(dictionary, token))
        except TypeError as exc:
            raise ValueError("Each string support atom must be a string or token sequence.") from exc
        offsets.append(len(tokens))
    return np.asarray(tokens, dtype=np.int64), np.asarray(offsets, dtype=np.int64)


def _dag_inputs(graphs):
    label_dictionary, type_dictionary = {}, {}
    for graph in graphs:
        if not isinstance(graph, (tuple, list)) or len(graph) not in (2, 3):
            raise ValueError("Each DAG must be (adjacency, labels[, edge_types]).")
        adjacency, labels = graph[:2]
        typed = len(graph) == 3
        if typed and not (
            sp.issparse(adjacency) and adjacency.format == "csr"
        ):
            raise ValueError("Typed DAGs require CSR adjacency to align edge_types.")
        adjacency = sp.csr_matrix(adjacency, copy=False)
        adjacency.check_format(full_check=True)
        n = adjacency.shape[0]
        if adjacency.shape != (n, n) or len(labels) != n:
            raise ValueError("DAG adjacency must be square and match the vertex labels.")
        active = np.asarray(adjacency.data != 0)
        if not adjacency.has_canonical_format:
            for u in range(n):
                start, stop = adjacency.indptr[u:u + 2]
                targets = adjacency.indices[start:stop][active[start:stop]]
                if len(set(targets)) != targets.size:
                    raise ValueError("DAG adjacency contains duplicate directed edges.")
        label_ids = np.asarray(
            [_intern(label_dictionary, label) for label in labels], dtype=np.int64
        )
        edge_types = np.zeros(adjacency.nnz, dtype=np.int64)
        if typed:
            raw_types = graph[2]
            if len(raw_types) != adjacency.nnz:
                raise ValueError("edge_types must align with the CSR stored entries.")
            for j in range(adjacency.nnz):
                if active[j]:
                    edge_types[j] = 1 + _intern(type_dictionary, raw_types[j])
        yield adjacency, active, label_ids, edge_types


def _dag_records(graphs, check_injective):
    code_dictionary = Dict.empty(key_type=_TRIPLE, value_type=types.int64)
    all_codes, all_groups, graph_offsets = [], [], [0]
    for graph_index, (adjacency, active, label_ids, edge_types) in enumerate(
        _dag_inputs(graphs)
    ):
        n = adjacency.shape[0]
        order, depths, incoming, parents, entries = _dag_order_and_parents(
            adjacency.indptr, adjacency.indices, active
        )
        if order.size != n:
            raise ValueError(f"DAG {graph_index} contains a directed cycle.")
        codes = _dag_history_codes(
            order, incoming, parents, entries, label_ids, edge_types,
            code_dictionary,
        )
        height = int(depths.max(initial=0))
        all_codes.append(codes)
        all_groups.append(depths + graph_offsets[-1] - 1)
        graph_offsets.append(graph_offsets[-1] + height)
    codes = np.concatenate(all_codes)
    groups = np.concatenate(all_groups)
    graph_offsets = np.asarray(graph_offsets, dtype=np.int64)
    sorted_codes, layer_offsets, invalid = _sort_layers(
        codes, groups, len(code_dictionary), int(graph_offsets[-1]),
        check_injective,
    )
    if invalid >= 0:
        graph_index = int(np.searchsorted(graph_offsets, invalid, side="right") - 1)
        depth = int(invalid - graph_offsets[graph_index] + 1)
        raise ValueError(
            f"Incoming-history codes are not injective in DAG {graph_index} "
            f"at depth {depth}."
        )
    # A terminal ID denotes an entire layer, including its cardinality.
    # Reuse the compiled trie; its path sizes are the layer vertex counts.
    layer_trie = _build_trie(sorted_codes, layer_offsets, None)
    return layer_trie[4], graph_offsets, layer_trie[2]


@numba.njit(nogil=True, cache=True)
def _compact_parents(parents, keep, mapping, n_retained):
    # Complete mapping with the nearest retained ancestor of discarded nodes.
    compact_parents = np.empty(n_retained, dtype=np.int64)
    compact_parents[0] = -1
    for node in range(1, parents.size):
        parent = mapping[parents[node]]
        if keep[node]:
            compact_parents[mapping[node]] = parent
        else:
            mapping[node] = parent
    return compact_parents


def _compress_trie(raw, metric, rho, p, dtype):
    parents, depths, sizes, child_counts, atom_nodes = raw
    keep = child_counts != 1
    keep[atom_nodes] = True
    if metric == "ultrametric":
        # A supported ordinary leaf will become its terminal directly.
        keep &= child_counts > 0
    keep[0] = True
    retained = np.flatnonzero(keep)
    mapping = np.full(parents.size, -1, dtype=np.int64)
    mapping[retained] = np.arange(retained.size)
    compact_parents = _compact_parents(parents, keep, mapping, retained.size)
    weights = np.zeros(retained.size, dtype=np.float64)
    if metric == "additive":
        counts = sizes[retained]
        weights[1:] = counts[1:] - counts[compact_parents[1:]]
        return compact_parents, weights.astype(dtype), mapping[atom_nodes]
    with np.errstate(over="ignore", under="ignore"):
        heights = 0.5 * np.power(rho, p * depths[retained].astype(np.float64))
    weights[1:] = heights[compact_parents[1:]] - heights[1:]
    supported_mask = np.zeros(parents.size, dtype=bool)
    supported_mask[atom_nodes] = True
    supported = np.flatnonzero(supported_mask)
    terminal_parents = mapping[supported]
    terminal_nodes = retained.size + np.arange(supported.size, dtype=np.int64)
    # Original support IDs distinguish terminals sharing the same parent.
    mapping[supported] = terminal_nodes
    return (
        np.concatenate((compact_parents, terminal_parents)),
        np.concatenate((weights, heights[terminal_parents])).astype(dtype),
        mapping[atom_nodes],
    )


def _prepare_cloud_weights(X, n_columns, dtype, normalize):
    X = check_array(
        X, accept_sparse="csr", dtype=dtype, copy=True,
        ensure_min_samples=0, ensure_min_features=0,
    )
    X = sp.csr_matrix(X, copy=False)
    X.check_format(full_check=True)
    if X.shape[1] != n_columns:
        raise ValueError(
            f"X has {X.shape[1]} columns; the fixed catalogue has {n_columns}."
        )
    if X.shape[0] == 0:
        return X
    X.sum_duplicates()
    X.eliminate_zeros()
    status = _prepare_row_weights(
        X.indptr, X.data, normalize,
        float(16 * np.finfo(dtype).eps),
    )
    if status == 1:
        raise ValueError("Cloud weights must be nonnegative.")
    if status == 2:
        raise ValueError("Each cloud must have positive finite total mass.")
    if status == 3:
        raise ValueError("Cloud rows must sum to one when normalize=False.")
    return X


class WassersteinDagVectorizer(TransformerMixin, BaseEstimator):
    """Vectorize probability clouds on a fixed string or DAG catalogue.

    Manhattan distance between output rows is exact tree Wasserstein
    transport, subject to floating-point precision and the DAG indexing
    condition. No graph-pair cost matrix or transport solver is used.

    Parameters
    ----------
    input_type : {"dag", "strings"}, default="dag"
        Format of support atoms supplied through graphs at fit time.
        A DAG is (adjacency, labels) or (csr_adjacency, labels, edge_types).
        Nonzero adjacency entry (u, v) is an edge u -> v. Edge types align
        with the input CSR stored entries, before any sorting; values at
        explicitly zero entries are ignored. Untyped edges have one common
        type. Original edges and isolated vertices are preserved. Strings
        may also be pretokenized hashable sequences.
    metric : {"additive", "ultrametric"}, default="additive"
        Additive distance counts vertices outside the common complete
        depth prefix. Ultrametric distance is rho ** common_depth for
        distinct atoms, and zero for equal atoms.
    rho : float, default=0.5
        Ultrametric decay, strictly between zero and one.
    p : float, default=1
        Wasserstein exponent. Additive mode requires p=1. In ultrametric
        mode, Manhattan distance gives W_p ** p; take its p-th root for W_p.
    check_injective : bool, default=False
        Raise when two vertices in one DAG share an incoming-history code.
        The check is fused into layer sorting. With checking disabled,
        violating inputs yield the layer-record pseudometric, which need
        not equal the exact depth-prefix DAG metric. Strings always satisfy
        this condition. Cycles and malformed inputs are still rejected.
    normalize : bool, default=True
        Normalize each positive-total row of X to a probability measure.
        If False, rows must already sum to one. Zero-total rows are invalid;
        the empty string or empty DAG is nevertheless a valid support atom.
    sparse_output : bool, default=True
        Return a SciPy CSR matrix; otherwise return a dense NumPy array.
    dtype : numpy dtype, default=np.float64
        Float32 or float64 output and mass-accumulation precision. Very deep
        exponential prefixes can underflow in either floating-point type.
    split_on : list of str or None, default=None
        For strings only. None uses characters, with a separate packed
        Unicode path. Otherwise split on literal nonempty delimiters,
        preferring longer matches, and discard the delimiters. Empty
        fields are retained; the wholly empty string is the empty atom.
        An empty list treats each nonempty string as one token.
        Pretokenized sequences require split_on=None.

    Attributes
    ----------
    n_features_in_ : int
        Number of catalogue columns, including duplicate atoms.
    n_features_out_ : int
        Number of retained tree cuts.
    atom_to_node_ : ndarray
        Fitted tree position of each catalogue column.
    parents_, edge_weights_ : ndarray
        Compact tree arrays, including its zero-weight root.
    metric_ : str
        "manhattan", the output comparison metric.

    Notes
    -----
    Rows of X are clouds; columns refer to the fitted catalogue in fixed
    order. transform accepts new weights, not new support atoms.
    Duplicate catalogue atoms share a tree position and their masses add.
    Extending the catalogue requires refitting and recomputing its vectors.

    Numerical kernels compile automatically on first use and use Numba's
    on-disk cache in later processes. Different dtypes or input layouts can
    require another specialization; changing catalogue size does not.

    For K catalogue columns the compressed tree has O(K) nodes. With
    prepared CSR weights, transforming C clouds takes at worst
    O(C K + nnz(X)) work and O(K + C) scratch memory, plus output storage.
    Input validation also copies X: O(nnz(X) + C) additional storage for
    sparse input, or O(C K) for dense input. Noncanonical sparse inputs may
    require sorting and duplicate coalescing.

    Ultrametric construction contracts redundant ordinary-leaf/terminal
    paths. Internal supported prefixes retain their stop branches. New
    fits can therefore use fewer coordinates than earlier implementations,
    while all fitted-catalogue transport distances are preserved.

    CSR output visits active ancestor paths, then sorts their IDs for
    canonical columns. A sparse row with q support entries and A active
    cuts takes O(q + A log(A + 1)) work. Discovery stops at a threshold
    and switches to a full linear scan; the threshold also bounds
    sorting by O(K). Scratch arrays are reused across rows. CSR emission
    uses two passes, then removes numerical zeros, and never forms a dense
    cloud-by-cut or atom-by-cut intermediate. Sparse input need not yield
    sparse output when mass activates many ancestral cuts.

    With S total vertices plus edges and d_v the indegree of vertex v,
    DAG batch indexing takes expected O(S + K + sum_v d_v log(d_v + 1))
    time and O(S + K) space with exact dictionary interning, after label
    encoding. Layer records use linear counting sorts. String indexing
    takes expected O(S + K) time for S total tokens.
    """

    def __init__(
        self,
        input_type="dag",
        metric="additive",
        rho=0.5,
        p=1,
        check_injective=False,
        normalize=True,
        sparse_output=True,
        dtype=np.float64,
        split_on=None,
    ):
        self.input_type = input_type
        self.metric = metric
        self.rho = rho
        self.p = p
        self.check_injective = check_injective
        self.normalize = normalize
        self.sparse_output = sparse_output
        self.dtype = dtype
        self.split_on = split_on

    def _validate_parameters(self):
        if self.input_type not in ("dag", "strings"):
            raise ValueError("input_type must be 'dag' or 'strings'.")
        if self.metric not in ("additive", "ultrametric"):
            raise ValueError("metric must be 'additive' or 'ultrametric'.")
        if not np.isscalar(self.p) or not np.isfinite(self.p) or self.p < 1:
            raise ValueError("p must be finite and at least one.")
        if self.metric == "additive" and self.p != 1:
            raise ValueError("Additive tree transport requires p=1.")
        if not np.isscalar(self.rho) or not np.isfinite(self.rho) or not 0 < self.rho < 1:
            raise ValueError("rho must be finite and strictly between zero and one.")
        dtype = np.dtype(self.dtype)
        if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("dtype must be float32 or float64.")
        for name in ("check_injective", "normalize", "sparse_output"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be a boolean.")
        if self.split_on is not None:
            if self.input_type != "strings" or not isinstance(self.split_on, list):
                raise ValueError("split_on must be a list and is only valid for strings.")
            if any(not isinstance(x, str) or not x for x in self.split_on):
                raise ValueError("split_on must contain nonempty literal strings.")
        self._dtype = dtype

    def _prepare_weights(self, X, n_columns):
        return _prepare_cloud_weights(X, n_columns, self._dtype, self.normalize)

    def _fit(self, X, graphs):
        self._validate_parameters()
        if graphs is None:
            raise ValueError("Supply the fixed support catalogue using graphs=.")
        graphs = list(graphs)
        if not graphs:
            raise ValueError("The support catalogue must contain at least one atom.")
        weights = self._prepare_weights(X, len(graphs))
        if self.input_type == "strings":
            records, offsets = _string_records(graphs, self.split_on)
            raw = _build_trie(records, offsets, None)
        else:
            records, offsets, sizes = _dag_records(graphs, self.check_injective)
            raw = _build_trie(records, offsets, sizes)
        self.parents_, self.edge_weights_, self.atom_to_node_ = _compress_trie(
            raw, self.metric, float(self.rho), float(self.p), self._dtype,
        )
        self.n_features_in_ = len(graphs)
        self.n_features_out_ = self.parents_.size - 1
        self.metric_ = "manhattan"
        return weights

    def fit(self, X, y=None, graphs=None, **fit_params):
        """Fit the shared catalogue; X has one cloud per row and atom per column."""
        self._fit(X, graphs)
        return self

    def fit_transform(self, X, y=None, graphs=None, **fit_params):
        """Fit once and return training cloud vectors without caching a copy."""
        return self._transform_weights(self._fit(X, graphs))

    def transform(self, X):
        """Vectorize new cloud weights over the same fitted catalogue columns."""
        check_is_fitted(self, ["parents_", "edge_weights_", "atom_to_node_"])
        return self._transform_weights(self._prepare_weights(X, self.n_features_in_))

    def _transform_weights(self, X):
        args = (
            X.indptr, X.indices, X.data, self.atom_to_node_,
            self.parents_, self.edge_weights_,
        )
        if self.sparse_output:
            values, columns, offsets = _sparse_vectors(*args)
            result = sp.csr_matrix(
                (values, columns, offsets),
                shape=(X.shape[0], self.n_features_out_),
            )
            # Candidate cuts can round to zero after applying edge weights.
            result.eliminate_zeros()
            return result
        return _dense_vectors(*args)

    def get_feature_names_out(self, input_features=None):
        """Return stable names for the fitted cut coordinates."""
        check_is_fitted(self, ["n_features_out_"])
        if input_features is not None and len(input_features) != self.n_features_in_:
            raise ValueError("input_features must match the catalogue column count.")
        return np.asarray(
            [f"cut_{i}" for i in range(self.n_features_out_)], dtype=object,
        )
