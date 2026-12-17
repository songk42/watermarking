#!/bin/bash
# Build .venv (Python 3.11 + requirements.txt + MarkLLM at the pinned commit + X-SIR transform model), then check it
# against the existing results. Run inside a GPU job, e.g. from a login node:
#   source experiments/cluster.sh; sbatch $GPU_SBATCH -c 4 --mem=32G -t 1:00:00 -o results/setup_env.log experiments/setup_env.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source experiments/cluster.sh
export UV_CONCURRENT_INSTALLS=${SLURM_CPUS_PER_TASK:-1} UV_CONCURRENT_DOWNLOADS=4
[ -x .venv/bin/python ] || uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
M=.venv/share/markllm
[ -d $M ] || git clone -q https://github.com/THU-BPM/MarkLLM.git $M
git -C $M checkout -q 0a4fe8c642b31b8a8c4993615b1c70a0c300d918
T=$M/watermark/xsir/model/transform_model_x-sbert_10K.pth   # from the X-SIR authors' repo (MarkLLM does not ship it)
[ -s $T ] || { mkdir -p $(dirname $T); curl -sSL -o $T https://raw.githubusercontent.com/zwhe99/X-SIR/main/data/model/transform_model_x-sbert_10K.pth; }
uv pip freeze --python .venv/bin/python > results/setup_env_freeze.txt
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
.venv/bin/python experiments/check_setup.py
