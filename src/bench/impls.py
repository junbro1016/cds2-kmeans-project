from functools import partial

import cupy as cp

from src.gpu.fused_kmeans import prepare_fused

# Use the smallest practical tolerance and check actual iterations in the harness.
TOL = 1e-300

_cuvs_resources = None


def _cuvs_res():
    """One cuVS Resources handle per process (stream, cuBLAS handle, ...).

    Without it, cuvs.cluster.kmeans.fit creates and destroys these on every
    call, which adds a noisy fixed cost a real application would not pay.
    """
    global _cuvs_resources
    if _cuvs_resources is None:
        from cuvs.common import Resources
        _cuvs_resources = Resources()
    return _cuvs_resources


def prepare_cuvs(X, C0, max_iter):
    """cuVS Python API: cuvs.cluster.kmeans.fit (the C++ kmeans::fit directly)."""
    from cuvs.cluster import kmeans as cuvs_kmeans

    params = cuvs_kmeans.KMeansParams(
        n_clusters=C0.shape[0], init_method="Array", max_iter=max_iter, tol=TOL)
    centroids = C0.copy()  # fit uses it as the initial value and writes the result into it
    res = _cuvs_res()

    def run():
        c, _inertia, n_iter = cuvs_kmeans.fit(params, X, centroids, resources=res)
        res.sync()  # with explicit resources, fit does not synchronize by itself
        return cp.asarray(c), int(n_iter)

    return run


prepare_bounds_all = partial(prepare_fused, source_name="bounds_all.cu")

IMPLS = {
    "cuvs": prepare_cuvs,
    "fused": prepare_fused,
    "bounds_all": prepare_bounds_all,
    "prefix64": partial(prepare_bounds_all, mnist_bound_length=64),
    "prefix384": partial(prepare_bounds_all, mnist_bound_length=384),
    "prefix392": partial(prepare_bounds_all, mnist_bound_length=392),
}
REFERENCE = "cuvs"
DEFAULT_IMPLS = (REFERENCE, "fused")
