#!/bin/bash
#SBATCH --job-name=cds2-kmeans
#SBATCH --partition=a6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load cuda/12.8
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cds2-kmeans
export PYTHONNOUSERSITE=1
exec python -m src.bench.run "$@"
