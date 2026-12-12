"""Download MNIST and store it in the project's dataset format.

Proposal setting: the 60,000 training images, flattened to 784-dimensional
vectors, pixel values scaled to [0, 1], K = 10.

Source: OpenML dataset 554 ("mnist_784"), whose first 60,000 rows are the
standard MNIST training set. Initial centroids C0 are 10 rows drawn with a
fixed seed, as for the synthetic data.

Output (data/ is a symlink to the shared /data/dataset/kmeans):
    data/mnist/X.npy        float32, C order, 60000 x 784, values in [0, 1]
    data/mnist/labels.npy   int32, digit label of each row
    data/mnist/C0.npy       float32, 10 x 784 initial centroids
    data/mnist/meta.json    source and parameters

Usage (from the repository root):
    python -m src.data.mnist
"""
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import fetch_openml

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = REPO_ROOT / "data" / "mnist"
N_TRAIN, K, SEED = 60_000, 10, 0


def main():
    os.umask(0o002)  # group-writable files for the shared directory
    if (OUT / "meta.json").exists():
        print(f"[skip] {OUT} already exists")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "openml_cache"

    X, y = fetch_openml(data_id=554, as_frame=False, parser="liac-arff",
                        data_home=str(cache), return_X_y=True)
    X = np.ascontiguousarray(X[:N_TRAIN], dtype=np.float32) / np.float32(255.0)
    y = y[:N_TRAIN].astype(np.int32)

    rng = np.random.default_rng(SEED)
    c0_idx = np.sort(rng.choice(N_TRAIN, size=K, replace=False))
    np.save(OUT / "X.npy", X)
    np.save(OUT / "labels.npy", y)
    np.save(OUT / "C0.npy", np.ascontiguousarray(X[c0_idx]))
    meta = {
        "source": "OpenML data_id=554 (mnist_784), first 60000 rows = MNIST training set",
        "n": int(X.shape[0]), "d": int(X.shape[1]), "K": K, "seed": SEED,
        "scaling": "pixel / 255 -> [0, 1]", "dtype": "float32", "order": "C",
        "c0_row_indices": [int(i) for i in c0_idx],
        "label_counts": np.bincount(y, minlength=10).tolist(),
        "numpy": np.__version__, "scikit-learn": sklearn.__version__,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    shutil.rmtree(cache, ignore_errors=True)
    print(f"[done] {OUT}: X {X.shape}, range [{X.min()}, {X.max()}], labels {meta['label_counts']}")


if __name__ == "__main__":
    main()
