#!/bin/bash
# Submit the full pipeline (generation + translation attack, then STEAM back-translation) for one model.
# Usage: [METHOD=xsir] [DATASETS=flores_mono] [MEM=64G BATCH=16] experiments/run_model.sh Qwen/Qwen2.5-7B-Instruct 7b_xsir
# Outputs: results/{<dataset>,steam_<dataset>}_<tag>_cuda.{jsonl,log} for each dataset
# The model must already be in the HF cache (jobs run with --offline).
set -euo pipefail
cd "$(dirname "$0")/.."
source experiments/cluster.sh
MODEL=${1:?model id}; TAG=${2:?tag}
MEM=${MEM:-32G}; BATCH=${BATCH:-32}   # e.g. MEM=64G BATCH=16 for 14B
G="--parsable $GPU_SBATCH -c 4 --mem=$MEM -t $JOB_TIME"
PY=".venv/bin/python"
METHOD=${METHOD:-kgw}  # kgw, unigram, xsir, sirm
DATASETS=${DATASETS:-"gluecos_mt lince_spaeng"}  # also: flores_mono
OPT="--offline --device cuda --model $MODEL --method $METHOD"

for d in $DATASETS; do
  extra=""; [ "$d" = gluecos_mt ] && extra="--n 200"
  bt=""; [ "$d" = flores_mono ] && bt="--max-tokens 1400"   # Devanagari runs ~1 token per character
  g=$(sbatch $G -J gen_$TAG -o results/${d}_${TAG}_cuda.log \
      --wrap "$PY experiments/$d.py $OPT $extra --out results/${d}_${TAG}_cuda.jsonl")
  sbatch $G -J steam_$TAG -d afterok:$g -o results/steam_${d}_${TAG}_cuda.log \
    --wrap "$PY experiments/steam.py $OPT --batch $BATCH $bt --out results/steam_${d}_${TAG}_cuda.jsonl results/${d}_${TAG}_cuda.jsonl"
done
squeue -u "$USER" -o '%.10i %.12j %.8T %.20E %R'
