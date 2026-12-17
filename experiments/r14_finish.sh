#!/bin/bash
# Run on a login node after `run_14b.sh 0`, `run_14b.sh 1` and `run_14b.sh 2` have been submitted: queues one GPU job
# that waits for all of them, then scores replicates 0-2, rebuilds results/replicates/summary.{json,md} and scores
# 14B text quality. (On MIT ORCD this was a CPU job that also submitted replicate 2, because of the 64-job queue
# limit; klone allows 1000 queued jobs, so all three replicates can be submitted up front.)
set -euo pipefail
cd "$(dirname "$0")/.."
source experiments/cluster.sh
dep=$(cat results/replicates/r14_jobs_r{0,1,2}.txt | paste -sd:)
sbatch --parsable $GPU_SBATCH -c 4 --mem=48G -t $JOB_TIME -J r14_score -o results/replicates/r14_score.log \
  --dependency=afterany:$dep --wrap ".venv/bin/python experiments/replicates.py score 0 && .venv/bin/python experiments/replicates.py score 1 && .venv/bin/python experiments/replicates.py score 2 && .venv/bin/python experiments/replicates.py summarize && cd experiments && ../.venv/bin/python quality.py --size 14b score"
