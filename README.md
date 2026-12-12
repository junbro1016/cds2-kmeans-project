# CUDA K-means

Fall 2026 project for **Computing for Data Science 2** at Seoul National University.

This project implements Lloyd's k-means in CUDA. It reuses point coordinates
across assignment and accumulation, then merges block-local sums to update
the centroids. The evaluation compares it with cuVS 26.10 on 27 synthetic
configurations and MNIST using the same initial centroids and matched
Lloyd iteration counts.

## Setup

Use Linux x86-64, Python 3.12, and CUDA Toolkit 12.8 with a compatible
NVIDIA driver. Make sure `nvcc` is on `PATH`. The CUDA binding compiles
with `-O3 -arch=sm_86`, and the evaluation used an NVIDIA RTX A6000.
The Python entry point builds and loads the CUDA shared library on first use
in each process.

From the repository root, create a virtual environment and install the
[Python dependencies](requirements.txt).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Prepare the inputs

Generate the synthetic Gaussian blobs and download MNIST from OpenML
(dataset 554). The scripts write the input points (`X.npy`) and fixed
initial centroids (`C0.npy`) under `data/`.

```bash
python -m src.data.blobs generate --K 8 32 128 --seed 0 --n-max 1000000
python -m src.data.mnist
```

## Run the benchmarks

Run a short comparison on a synthetic input
(100,000 points, 32 features, 32 clusters) and MNIST.

```bash
python -m src.bench.run --preset quick --mnist --impls cuvs fused --tag example
```

### Reproduce the report experiments

The commands below run the full performance and SSE comparison, the
screening-policy comparison on all inputs, and the MNIST bound-length
comparison, respectively.

```bash
python -m src.bench.run --preset grid --impls cuvs fused \
  --M 20 --repeats 5 --tag overall

python -m src.bench.run --preset grid --impls cuvs fused bounds_all \
  --M 20 --repeats 4 --tag screening-grid

python -m src.bench.run --preset mnist \
  --impls cuvs fused prefix64 prefix384 prefix392 \
  --M 20 --repeats 5 --tag screening-mnist
```

Each run writes `summary.csv`, `raw.csv`, and `env.json` to
`results/bench/<tag>/`. After the runs complete, the following commands
compute the independent FP64 SSE references and the MNIST candidate counts
at the initial centroids.

```bash
python scripts/fp64_reference.py \
  results/bench/overall/summary.csv \
  results/bench/overall/fp64-reference.csv

python scripts/candidate_counts.py \
  > results/bench/screening-mnist/candidate-counts.csv
```

## Source layout

- [`src/gpu/`](src/gpu/) contains the CUDA kernels, screening variants, and Python binding.
- [`src/bench/`](src/bench/) contains the benchmark entry point and the cuVS adapter.
- [`src/data/`](src/data/) contains the dataset preparation and loading code.
- [`scripts/`](scripts/) contains the FP64 reference and candidate-count analysis.
