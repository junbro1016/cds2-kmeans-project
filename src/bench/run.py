"""Benchmark harness: time k-means implementations under the same conditions.

For each configuration (dataset, N, d, K) and each implementation in
src/bench/impls.py:

1. Load X and the shared initial centroids C0, copy them to the GPU once.
2. Choose M: cuVS can stop early once k-means has converged
   (tol cannot be set to 0), so M is halved from --M until every probe run of
   every implementation completes exactly 2M iterations. All implementations
   on a configuration use the same M.
   Warm-up run with max_iter=M (not timed). Its result is used for the
   correctness check: n_iter == M, SSE of the final centroids, and the
   difference to the reference implementation (cuVS).
3. `repeats` pairs of timed runs with max_iter=M and max_iter=2M. Each run is
   bracketed by a device synchronize and timed with a host clock, so it
   includes every kernel, allocation and host sync inside the call.
4. Per-iteration time = median over pairs of (t_2M - t_M) / M. This cancels
   the fixed cost of a call (input checks, allocations, init, final labels
   pass), which is reported separately as fixed = median(t_M) - M * per_iter.

Output directory results/bench/<tag>/:
- summary.csv: one row per (config, implementation) with the derived numbers
- raw.csv:     one row per run (warm-up and every timed run), for re-analysis: seconds, max_iter, n_iter, SSE of the warm-up run
- env.json:    node, GPU, driver, library versions, RMM resource, arguments

Usage on a GPU node (or via sbatch scripts/run.sbatch):
    python -m src.bench.run --preset quick
    python -m src.bench.run --N 100000 1000000 --d 32 --K 32 128 --M 20 --repeats 5
    python -m src.bench.run --preset grid --rmm default
"""
import argparse
import csv
import itertools
import json
import os
import platform
import socket
import statistics
import time
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MNIST_DIR = REPO_ROOT / "data" / "mnist"

# Configuration presets. Each entry: (dataset, N, d, K).
REF = (100_000, 32, 32)
N_VALUES, D_VALUES, K_VALUES = [10_000, 100_000, 1_000_000], [8, 32, 128], [8, 32, 128]
MNIST = ("mnist", 60_000, 784, 10)
GRID = [("blobs", N, d, K) for N, d, K in itertools.product(N_VALUES, D_VALUES, K_VALUES)] + [MNIST]
PRESETS = {
    "quick": [("blobs", *REF)],
    "grid": GRID,
    "mnist": [MNIST],
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, default=None,
                   help="configuration set (default: quick, unless --N/--d/--K given)")
    p.add_argument("--N", type=int, nargs="+", help="blobs grid: numbers of points")
    p.add_argument("--d", type=int, nargs="+", help="blobs grid: dimensions")
    p.add_argument("--K", type=int, nargs="+", help="blobs grid: numbers of clusters")
    p.add_argument("--mnist", action="store_true", help="also run MNIST (60000 x 784, K=10)")
    p.add_argument("--impls", nargs="+", default=None,
                   help="implementations to run (default: cuvs fused)")
    p.add_argument("--M", type=int, default=20, help="iterations of the short run (long run: 2M)")
    p.add_argument("--repeats", type=int, default=5, help="timed (M, 2M) pairs per config")
    p.add_argument("--rmm", choices=["default", "pool"], default="pool",
                   help="RMM memory resource: pool shared with cupy (baseline setting), or the library default (plain cudaMalloc)")
    p.add_argument("--tag", default=None, help="output file name (default: bench-<jobid or time>)")
    return p.parse_args()


def build_configs(args):
    configs = []
    if args.N or args.d or args.K:
        if not (args.N and args.d and args.K):
            raise SystemExit("--N, --d and --K must be given together")
        configs += [("blobs", N, d, K) for N, d, K in itertools.product(args.N, args.d, args.K)]
    if args.preset or not configs:
        configs += PRESETS[args.preset or "quick"]
    if args.mnist and not any(c[0] == "mnist" for c in configs):
        configs.append(("mnist", 60_000, 784, 10))
    return configs


def setup_rmm(mode):
    """Select the RMM memory resource before anything is allocated on the GPU.

    default: whatever cuML/cuVS get without configuration (recorded in the JSON).
    pool:    a pool memory resource, also used by cupy, so per-call allocations
             inside cuVS do not reach cudaMalloc.
    """
    import rmm
    if mode == "pool":
        import cupy as cp
        from rmm.allocators.cupy import rmm_cupy_allocator
        rmm.reinitialize(pool_allocator=True)  # initial size: RMM default (half of free memory)
        cp.cuda.set_allocator(rmm_cupy_allocator)
    return type(rmm.mr.get_current_device_resource()).__name__


def load_config(dataset, N, d, K):
    """Return host arrays (X, C0) as C-contiguous float32."""
    if dataset == "blobs":
        from src.data.blobs import load
        return load(N=N, d=d, K=K)
    if dataset == "mnist":
        X = np.load(MNIST_DIR / "X.npy")
        C0 = np.load(MNIST_DIR / "C0.npy")
        return np.ascontiguousarray(X, np.float32), np.ascontiguousarray(C0, np.float32)
    raise ValueError(dataset)


def sse(X, C):
    """Sum of squared distances from each point to its nearest centroid.

    Computed independently of the implementations, in float64, in row chunks
    so the chunk x K distance matrix stays below ~512 MB. Not timed.
    """
    import cupy as cp
    C64 = C.astype(cp.float64)
    c2 = (C64 * C64).sum(axis=1)
    chunk = max(1, (1 << 26) // C.shape[0])
    total = 0.0
    for s in range(0, X.shape[0], chunk):
        x = X[s:s + chunk].astype(cp.float64)
        dist = (x * x).sum(axis=1, keepdims=True) - 2.0 * x @ C64.T + c2
        total += float(cp.maximum(dist.min(axis=1), 0.0).sum())
    return total


def timed_run(prepare, X, C0, max_iter):
    """One timed call. Returns (seconds, centroids, n_iter)."""
    import cupy as cp
    run = prepare(X, C0, max_iter)
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    C, n_iter = run()
    cp.cuda.Device().synchronize()
    return time.perf_counter() - t0, C, n_iter


def probe_fixed_iterations(names, impls, X, C0, max_iter, runs=3):
    """True if every implementation runs exactly max_iter iterations `runs` times.

    cuVS 26.10 cannot be forced to a fixed iteration count: tol must be > 0 and
    is cast to float, so tol=1e-300 becomes 0 and check_convergence
    (kmeans_common.cuh) stops as soon as the cost does not decrease. Before
    convergence the cost always decreases, so runs are fixed-length; after
    convergence, atomic-order noise in the cost stops the run at a random
    iteration. The harness therefore keeps M and 2M below convergence.
    """
    for name in names:
        for _ in range(runs):
            _, _, n = timed_run(impls[name], X, C0, max_iter)
            if n != max_iter:
                return False
    return True


def measure_impl(cfg, name, prepare, X, C0, M, R, ref):
    """Warm-up + correctness check, then R interleaved (M, 2M) timed pairs."""
    import cupy as cp
    base = {**cfg, "impl": name, "M": M}
    raw_rows = []
    t_w, C, n_iter = timed_run(prepare, X, C0, M)
    n_iter_ok = n_iter == M
    s = sse(X, C)
    ref_sse, ref_C = ref if ref else (s, C)
    rel = (s - ref_sse) / ref_sse
    cdiff = float(cp.abs(C - ref_C).max())
    raw_rows.append({**base, "kind": "warmup", "pair": "", "max_iter": M,
                     "n_iter": n_iter, "seconds": t_w, "sse": s})
    # Timed pairs, interleaved so slow drift affects M and 2M alike.
    t_M, t_2M = [], []
    for pair in range(R):
        for it, ts in ((M, t_M), (2 * M, t_2M)):
            t, _, n = timed_run(prepare, X, C0, it)
            raw_rows.append({**base, "kind": "timed", "pair": pair, "max_iter": it,
                             "n_iter": n, "seconds": t, "sse": ""})
            n_iter_ok &= (n == it)
            ts.append(t)
    per_pair = [(b - a) / M for a, b in zip(t_M, t_2M)]
    per_iter = statistics.median(per_pair)
    spread = (max(per_pair) - min(per_pair)) / per_iter * 100 if per_iter > 0 else float("nan")
    tM = statistics.median(t_M)
    row = {**base, "repeats": R,
           "per_iter_ms": per_iter * 1e3, "per_iter_spread_pct": spread,
           "t_M_ms": tM * 1e3, "t_2M_ms": statistics.median(t_2M) * 1e3,
           "fixed_ms": (tM - M * per_iter) * 1e3,
           "n_iter_ok": n_iter_ok, "sse": s, "sse_rel_vs_ref": rel,
           "centroid_maxdiff_vs_ref": cdiff}
    return row, raw_rows, (s, C)


def measure_config(cfg, names, impls, X, C0, M_req, R_req):
    """Measure all implementations on one configuration at a common M.

    Starts at M_req and halves M until every run of every implementation
    completes exactly max_iter iterations (see probe_fixed_iterations). The
    number of timed pairs grows as M shrinks (R = R_req * M_req / M) to keep
    the total timed iterations, and so the timing noise, roughly constant.
    """
    M = M_req
    while True:
        if M > 1 and not probe_fixed_iterations(names, impls, X, C0, 2 * M):
            print(f"  {cfg['dataset']} N={cfg['N']} d={cfg['d']} K={cfg['K']}: converges before "
                  f"{2 * M} iterations, retry with M={M // 2}", flush=True)
            M //= 2
            continue
        R = R_req * max(1, M_req // M)
        rows, raw_rows, ref = [], [], None
        for name in names:
            row, rr, result = measure_impl(cfg, name, impls[name], X, C0, M, R, ref)
            row["M_requested"] = M_req
            ref = ref or result  # first implementation (cuVS) is the reference
            rows.append(row)
            raw_rows += rr
        if all(r["n_iter_ok"] for r in rows) or M == 1:
            return rows, raw_rows
        print(f"  early stop during timing, retry with M={M // 2}", flush=True)
        M //= 2


def environment(args, rmm_resource):
    import cupy as cp
    import cuvs
    props = cp.cuda.runtime.getDeviceProperties(0)
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "node": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": props["name"].decode(),
        "compute_capability": f"{props['major']}.{props['minor']}",
        "driver": cp.cuda.runtime.driverGetVersion(),
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "python": platform.python_version(),
        "cuvs": cuvs.__version__,
        "cupy": cp.__version__,
        "rmm_mode": args.rmm,
        "rmm_resource": rmm_resource,
        "args": vars(args),
    }


def main():
    args = parse_args()

    import cupy as cp
    from src.bench.impls import DEFAULT_IMPLS, IMPLS, REFERENCE

    names = args.impls or list(DEFAULT_IMPLS)
    unknown = set(names) - set(IMPLS)
    if unknown:
        raise SystemExit(f"unknown implementations: {sorted(unknown)}; known: {list(IMPLS)}")
    if REFERENCE in names:  # run the reference first so the others can be compared to it
        names.remove(REFERENCE)
        names.insert(0, REFERENCE)

    configs = build_configs(args)

    rmm_resource = setup_rmm(args.rmm)  # must come before any GPU allocation
    env = environment(args, rmm_resource)
    tag = args.tag or f"bench-{env['slurm_job_id'] or datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir = REPO_ROOT / "results" / "bench" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "env.json").write_text(json.dumps(env, indent=2) + "\n")
    print(json.dumps({k: v for k, v in env.items() if k != "args"}))

    raw_fields = ["dataset", "N", "d", "K", "impl", "rmm", "M", "kind", "pair", "max_iter",
                  "n_iter", "seconds", "sse"]
    fields = ["dataset", "N", "d", "K", "impl", "rmm", "M_requested", "M",
              "repeats", "per_iter_ms", "per_iter_spread_pct", "t_M_ms", "t_2M_ms", "fixed_ms",
              "n_iter_ok", "sse", "sse_rel_vs_ref", "centroid_maxdiff_vs_ref"]
    header = (f"{'data':6} {'N':>9} {'d':>4} {'K':>5} {'impl':6} {'M':>3} | {'iter ms':>9} "
              f"{'spread':>7} {'fixed ms':>9} | {'SSE':>12} {'rel vs ref':>10} {'n_iter':>6}")
    print(header)
    print("-" * len(header))

    with open(out_dir / "summary.csv", "w", newline="") as f, \
         open(out_dir / "raw.csv", "w", newline="") as fr:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        raw = csv.DictWriter(fr, fieldnames=raw_fields)
        raw.writeheader()
        for dataset, N, d, K in configs:
            X_h, C0_h = load_config(dataset, N, d, K)
            N, d = X_h.shape
            X, C0 = cp.asarray(X_h), cp.asarray(C0_h)
            del X_h
            cfg = {"dataset": dataset, "N": N, "d": d, "K": K, "rmm": args.rmm}
            rows, raw_rows = measure_config(cfg, names, IMPLS, X, C0, args.M, args.repeats)
            for row in rows:
                writer.writerow(row)
                print(f"{dataset:6} {N:>9} {d:>4} {K:>5} {row['impl']:6} {row['M']:>3} | "
                      f"{row['per_iter_ms']:>9.4f} {row['per_iter_spread_pct']:>6.1f}% "
                      f"{row['fixed_ms']:>9.3f} | {row['sse']:>12.5e} {row['sse_rel_vs_ref']:>10.2e} "
                      f"{'OK' if row['n_iter_ok'] else 'FAIL':>6}", flush=True)
            raw.writerows(raw_rows)
            f.flush()
            fr.flush()
            del X, C0
            cp.get_default_memory_pool().free_all_blocks()

    print(f"wrote {out_dir}/{{summary.csv,raw.csv,env.json}}")


if __name__ == "__main__":
    main()
