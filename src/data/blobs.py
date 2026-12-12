"""Generate and load the synthetic k-means evaluation data.

One large make_blobs dataset is generated per K (centers = K, cluster_std = 1.0)
at the maximum size (N_MAX rows, D_MAX features). Smaller configurations are
taken from it instead of being generated separately:

* fewer points  -> the first N rows. make_blobs shuffles its rows, so a prefix
  is a random sample with every cluster represented.
* fewer features -> the first d columns. Each coordinate of make_blobs is drawn
  independently, so the first d columns are distributed exactly like a
  make_blobs dataset generated with d features.

Initial centroids C0 are K rows drawn (fixed seed) from the first N_MIN rows,
so the same C0 is valid for every N >= N_MIN; for d features use C0[:, :d].

Rows are generated in chunks around fixed centers, so memory stays small even
for N_MAX = 1e7 (5.1 GB per K as float32).

Layout (data/ is a symlink to the shared /data/dataset/kmeans):
    data/blobs/K{K}_seed{seed}/X.npy        float32, C order, N_MAX x D_MAX
    data/blobs/K{K}_seed{seed}/labels.npy   int32, true cluster of each row
    data/blobs/K{K}_seed{seed}/centers.npy  float32, K x D_MAX
    data/blobs/K{K}_seed{seed}/C0.npy       float32, K x D_MAX initial centroids
    data/blobs/K{K}_seed{seed}/meta.json    generation parameters

Usage:
    python -m src.data.blobs generate --K 8 32 128 1024
    python -c "from src.data.blobs import load; X, C0 = load(N=100000, d=32, K=32)"
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import make_blobs

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data" / "blobs"

N_MAX = 10_000_000
D_MAX = 128
N_MIN = 10_000            # C0 is drawn from the first N_MIN rows
CLUSTER_STD = 1.0
CENTER_BOX = (-10.0, 10.0)  # make_blobs default
CHUNK = 1_000_000


def dataset_dir(K: int, seed: int = 0) -> Path:
    return DATA_ROOT / f"K{K}_seed{seed}"


def generate(K: int, seed: int = 0, n_max: int = N_MAX, d_max: int = D_MAX,
             overwrite: bool = False) -> Path:
    out = dataset_dir(K, seed)
    if (out / "meta.json").exists() and not overwrite:
        print(f"[skip] {out} already exists")
        return out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    rng = np.random.default_rng(seed)
    centers = rng.uniform(*CENTER_BOX, size=(K, d_max))

    X = np.lib.format.open_memmap(out / "X.npy", mode="w+", dtype=np.float32,
                                  shape=(n_max, d_max))
    labels = np.lib.format.open_memmap(out / "labels.npy", mode="w+",
                                       dtype=np.int32, shape=(n_max,))
    for i, start in enumerate(range(0, n_max, CHUNK)):
        n = min(CHUNK, n_max - start)
        # Same fixed centers for every chunk; a different seed per chunk.
        Xc, yc = make_blobs(n_samples=n, centers=centers, cluster_std=CLUSTER_STD,
                            shuffle=True, random_state=seed * 1000 + i + 1)
        X[start:start + n] = Xc.astype(np.float32)
        labels[start:start + n] = yc.astype(np.int32)
    X.flush()
    labels.flush()

    c0_idx = rng.choice(N_MIN, size=K, replace=False)
    C0 = np.array(X[np.sort(c0_idx)], dtype=np.float32)
    np.save(out / "centers.npy", centers.astype(np.float32))
    np.save(out / "C0.npy", C0)

    meta = {
        "generator": "sklearn.datasets.make_blobs (chunked, fixed centers)",
        "K": K, "seed": seed, "n_max": n_max, "d_max": d_max,
        "cluster_std": CLUSTER_STD, "center_box": CENTER_BOX,
        "chunk_rows": CHUNK, "c0_from_first_rows": N_MIN,
        "c0_row_indices": sorted(int(i) for i in c0_idx),
        "dtype": "float32", "order": "C",
        "numpy": np.__version__, "scikit-learn": sklearn.__version__,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[done] {out}  ({time.time() - t0:.1f} s)")
    return out


def load(N: int, d: int, K: int, seed: int = 0):
    """Return (X, C0) for a configuration: X is N x d, C0 is K x d.

    Both are C-contiguous float32 copies, ready to pass to any implementation.
    """
    path = dataset_dir(K, seed)
    meta = json.loads((path / "meta.json").read_text())
    if not (N_MIN <= N <= meta["n_max"]):
        raise ValueError(f"N must be in [{N_MIN}, {meta['n_max']}]")
    if not (1 <= d <= meta["d_max"]):
        raise ValueError(f"d must be in [1, {meta['d_max']}]")
    X_full = np.load(path / "X.npy", mmap_mode="r")
    X = np.ascontiguousarray(X_full[:N, :d])
    C0 = np.ascontiguousarray(np.load(path / "C0.npy")[:, :d])
    return X, C0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--K", type=int, nargs="+", required=True)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--n-max", type=int, default=N_MAX)
    g.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    os.umask(0o002)  # group-writable files for the shared directory
    for K in args.K:
        generate(K, seed=args.seed, n_max=args.n_max, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
