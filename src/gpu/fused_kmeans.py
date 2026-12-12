"""CuPy binding for the fused FP32 Lloyd loop."""

import ctypes
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cupy as cp


@lru_cache(maxsize=None)
def _load_library(source_name, mnist_bound_length):
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("fused requires nvcc on PATH (on the cluster: module load cuda/12.8)")

    source = Path(__file__).with_name(source_name)
    flags = ["-std=c++17", "-O3", "-arch=sm_86", "--shared", "-Xcompiler=-fPIC"]
    if mnist_bound_length is not None:
        flags.append(f"-DMNIST_BOUND_LENGTH={mnist_bound_length}")

    # Compile each variant once per process, outside timing.
    with TemporaryDirectory(prefix="cds2-fused-") as directory:
        output = Path(directory) / "libfused_kmeans.so"
        subprocess.run([nvcc, *flags, str(source), "-o", str(output)], check=True)
        library = ctypes.CDLL(str(output))

    library.fused_kmeans_workspace.argtypes = (
        [ctypes.c_int] * 3 + [ctypes.POINTER(ctypes.c_int)] + [ctypes.POINTER(ctypes.c_size_t)] * 2
    )
    library.fused_kmeans_workspace.restype = None
    library.fused_kmeans_fit.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    library.fused_kmeans_fit.restype = ctypes.c_int
    return library


def prepare_fused(X, C0, max_iter, *, source_name="fused_kmeans.cu", mnist_bound_length=None):
    """Prepare a fixed-iteration Lloyd fit for GPU-resident FP32 points and centers."""
    if X.ndim != 2 or C0.ndim != 2 or X.shape[1] != C0.shape[1]:
        raise ValueError("fused expects X with shape (N, d) and C0 with shape (K, d)")
    n, d = X.shape
    k = C0.shape[0]
    if any(not 0 < value < 2**31 for value in (n, d, k, max_iter)):
        raise ValueError("fused requires positive N, d, K and max_iter that fit in signed 32-bit integers")
    if any(array.dtype != cp.float32 or not array.flags.c_contiguous for array in (X, C0)):
        raise ValueError("fused requires C-contiguous float32 inputs")

    if mnist_bound_length is not None and (d, k) != (784, 10):
        raise ValueError("Fixed screening lengths are only defined for the MNIST experiment")

    library = _load_library(source_name, mnist_bound_length)
    slots = ctypes.c_int()
    staged_size, packed_size = ctypes.c_size_t(), ctypes.c_size_t()
    library.fused_kmeans_workspace(
        n, d, k, ctypes.byref(slots), ctypes.byref(staged_size), ctypes.byref(packed_size),
    )
    partial_slots, staging_elements, packed_elements = slots.value, staged_size.value, packed_size.value

    def run():
        centroids = cp.empty_like(C0)
        partial_sums = cp.empty((k, partial_slots, d), dtype=cp.float32)
        partial_counts = cp.empty((k, partial_slots), dtype=cp.int32)
        staged_points = cp.empty(staging_elements, dtype=cp.float32) if staging_elements else None
        packed = cp.empty(packed_elements, dtype=cp.float32) if packed_elements else None
        stream = cp.cuda.get_current_stream()
        status = library.fused_kmeans_fit(
            X.data.ptr, C0.data.ptr, centroids.data.ptr,
            partial_sums.data.ptr, partial_counts.data.ptr,
            staged_points.data.ptr if staged_points is not None else None,
            packed.data.ptr if packed is not None else None,
            n, d, k, max_iter, stream.ptr,
        )
        # Keep all scratch arrays alive until the last queued kernel completes.
        stream.synchronize()
        if status != 0:
            raise cp.cuda.runtime.CUDARuntimeError(status)
        return centroids, max_iter

    return run
