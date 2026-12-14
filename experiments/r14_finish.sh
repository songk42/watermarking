#!/bin/bash
# Run on the CPU partition once 14B replicate 0 has finished (frees queue slots): submits 14B replicate 2, then one
# GPU job that scores replicates 0-2, rebuilds results/replicates/summary.{json,md} and scores 14B text quality.
set -euo pipefail
cd /home/songk/watermarking
N1=$(squeue -h -u $USER -n r14_nllb_r1 -o %i | head -1)
bash experiments/run_14b.sh 2 $N1
dep=$(cat results/replicates/r14_jobs_r{0,1,2}.txt | paste -sd:)
sbatch --parsable -p mit_normal_gpu --gres=gpu:l40s:1 -c 4 --mem=48G -t 6:00:00 -J r14_score -o results/replicates/r14_score.log \
  --dependency=afterany:$dep --wrap ".venv/bin/python experiments/replicates.py score 0 && .venv/bin/python experiments/replicates.py score 1 && .venv/bin/python experiments/replicates.py score 2 && .venv/bin/python experiments/replicates.py summarize && cd experiments && ../.venv/bin/python quality.py --size 14b score"
