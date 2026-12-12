"""Check fused Lloyd iterations on an allocated GPU with CUDA on PATH."""

import cupy as cp
import numpy as np

from src.bench.impls import IMPLS
from src.bench.run import setup_rmm


SHAPES = (
    (8, 8), (8, 32), (8, 128), (32, 8), (32, 32), (32, 128),
    (128, 8), (128, 32), (128, 128), (784, 10),
    (1, 1), (1, 1541), (7, 2), (7, 37), (15, 17), (29, 33), (37, 13), (33, 257),
    (767, 3), (768, 3), (769, 3),
    (3071, 1), (3072, 1), (3073, 4),
)


def reference(X, C0, iterations):
    X = X.astype(np.float64)
    C = C0.astype(np.float64)
    for _ in range(iterations):
        labels = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        for cluster in range(len(C)):
            members = X[labels == cluster]
            if members.size:
                C[cluster] = members.mean(axis=0)
    return C


def check_fit(X, C0, iterations):
    X_gpu, C0_gpu = cp.asarray(X), cp.asarray(C0)
    run = IMPLS["fused"](X_gpu, C0_gpu, iterations)
    centroids, n_iter = run()
    assert n_iter == iterations
    np.testing.assert_allclose(cp.asnumpy(centroids), reference(X, C0, iterations),
                               rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(cp.asnumpy(C0_gpu), C0)
    np.testing.assert_array_equal(cp.asnumpy(X_gpu), X)


def main():
    setup_rmm("pool")
    rng = np.random.default_rng(7)
    with cp.cuda.Stream(non_blocking=True):
        for d, k in SHAPES:
            # Cross block boundaries and leave a short tail. Exercise the last cluster index.
            X = rng.uniform(-5, 5, size=(521, d)).astype(np.float32)
            C0 = np.full((k, d), 50, dtype=np.float32)
            active = min(3, k)
            C0[np.linspace(0, k - 1, active, dtype=int)] = X[:active]
            for iterations in (1, 4):
                check_fit(X, C0, iterations)

        for d, k in ((8, 8), (8, 128), (32, 128), (128, 32), (128, 128),
                     (784, 10), (37, 13), (3073, 4)):
            # One point ties between the first two centroids in a partly active block.
            X = np.zeros((1, d), dtype=np.float32)
            C0 = np.full((k, d), 10, dtype=np.float32)
            C0[:2] = 0
            C0[:2, -1] = (-1, 1)
            check_fit(X, C0, 1)

    print("Fused Lloyd checks passed for all tested shapes")


if __name__ == "__main__":
    main()
