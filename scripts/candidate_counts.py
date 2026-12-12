from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
points = np.load(root / "data/mnist/X.npy", mmap_mode="r")
centers = np.load(root / "data/mnist/C0.npy").astype(np.float64)
prefixes = (64, 384, 392)

def squared_distances(x, c):
    return np.maximum((x*x).sum(axis=1)[:, None] + (c*c).sum(axis=1) - 2*x@c.T, 0)

counts = {prefix: [] for prefix in prefixes}
for start in range(0, len(points), 4096):
    x = points[start:start+4096].astype(np.float64)
    distances = squared_distances(x, centers)
    best = distances.min(axis=1)
    threshold = best + 1e-5*np.maximum(1.0, best)
    for prefix in prefixes:
        lower = squared_distances(x[:, :prefix], centers[:, :prefix])
        counts[prefix].append((lower <= threshold[:, None]).sum(axis=1))

print("coordinates,points,mean_candidates,all_centers_retained_fraction")
for prefix, batches in counts.items():
    remaining = np.concatenate(batches)
    print(prefix, len(remaining), f"{remaining.mean():.8f}", f"{(remaining==len(centers)).mean():.8f}", sep=",")
