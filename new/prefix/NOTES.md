# Prefix tutorial and runtime experiments

Follow the [bundle root README](../../README.md) to install both estimators. This notebook remains outside the merge patch and is not linked from the Sphinx documentation index.

`wasserstein_dag_tutorial.ipynb` contains 27 cells, including 14 code cells, with the earlier executed outputs and three figures preserved. The saved runtime numbers and printed environment are from that earlier run, not fresh measurements from this packaging pass. All inputs are generated locally and no downloads are needed.

The notebook covers additive and ultrametric prefix distances, fixed catalogues, delimiter tokenization, repeated labels and original DAG edges, a detectable loss of parent-sharing information, generic exact-transport checks, warm fitting/transform/vector reuse timings, and a small heldout comparison with existing library methods. It uses the installed `WassersteinDagVectorizer`, so it does not depend on residing in the library's `doc/` directory.

Choose the Python environment containing the edited library as the notebook kernel. Optional tools are Jupyter and matplotlib; they are not new library runtime dependencies. `QUICK=True` keeps the examples small. Set `RUN_EXISTING_METHODS=False` to skip the optional LOT/Sinkhorn comparison. The notebook prints the actual imported package path and dependency versions, and limits BLAS/Numba threads to one for these small experiments.

The exact prefix output is compared with Manhattan distance. In ultrametric mode that L1 distance represents W_p^p, so take the p-th root for W_p. For DAGs, inspect `check_injective=True` failures before accepting the unchecked pseudometric. This notebook does not validate the causal method's separate graph geometry; see the adjacent causal notes and benchmarks for that method.
