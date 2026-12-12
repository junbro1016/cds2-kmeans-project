"""Independent float64 Lloyd reference for two selected final benchmark rows."""

import argparse
import csv
from pathlib import Path

import numpy as np


def independent_lloyd(x, centers, m):
    n, d = x.shape
    k = len(centers)
    for _ in range(m):
        sums = np.zeros((k, d), dtype=np.float64)
        counts = np.zeros(k, dtype=np.int64)
        norm = (centers * centers).sum(axis=1)
        for first in range(0, n, 32768):
            block = x[first : first + 32768, :d].astype(np.float64)
            labels = (norm - 2 * (block @ centers.T)).argmin(axis=1)
            counts += np.bincount(labels, minlength=k)
            if d <= 32:
                for f in range(d):
                    sums[:, f] += np.bincount(labels, weights=block[:, f], minlength=k)
            else:
                weights = np.eye(k, dtype=np.float64)[labels]
                sums += weights.T @ block
        valid = counts != 0
        centers[valid] = sums[valid] / counts[valid, None]
    cost = 0.0
    norm = (centers * centers).sum(axis=1)
    for first in range(0, n, 32768):
        block = x[first : first + 32768, :d].astype(np.float64)
        labels = (norm - 2 * (block @ centers.T)).argmin(axis=1)
        delta = block - centers[labels]
        cost += float(np.einsum("ij,ij->", delta, delta))
    return cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="summary.csv from the overall benchmark")
    parser.add_argument("output", type=Path, help="output CSV")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    with args.summary.open() as stream:
        measurements = {
            (r["dataset"], int(r["N"]), int(r["d"]), int(r["K"]), r["impl"]): r
            for r in csv.DictReader(stream)
        }
    rows = []
    for dataset, n, d, k in (("blobs", 1_000_000, 8, 32), ("mnist", 60_000, 784, 10)):
        data = root / "data" / ("mnist" if dataset == "mnist" else f"blobs/K{k}_seed0")
        x = np.load(data / "X.npy", mmap_mode="r")[:n, :d]
        centers = np.load(data / "C0.npy")[:, :d].astype(np.float64)
        fused = measurements[(dataset, n, d, k, "fused")]
        cuvs = measurements[(dataset, n, d, k, "cuvs")]
        assert int(fused["M"]) == int(cuvs["M"])
        m = int(fused["M"])
        reference = independent_lloyd(x, centers, m)
        row = dict(dataset=dataset, N=n, d=d, K=k, M=m, float64_sse=reference)
        for name, r in (("fused", fused), ("cuvs", cuvs)):
            observed = float(r["sse"])
            row[f"{name}_sse"] = observed
            row[f"{name}_relative_vs_float64"] = (observed - reference) / reference
        print(row, flush=True)
        rows.append(row)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
