#!/bin/bash
# 21-language STEAM pool at 7B, all four watermarks, code-switched data: back-translate the existing 7B outputs
# (attacked and human texts) into the 16 languages beyond the default 5, in two halves of 8, as for 14B in
# run_replicate.sh. Same settings as the default 7B STEAM runs (batch 32, 400 tokens, greedy).
# Usage: experiments/run_7b_wide.sh <rep>   (0 = seed 42 / configs/; 1, 2 = configs/rep<rep>/)
# Outputs: results/steam_<dataset>_7b[_<method>][_r<rep>]_wide{A,B}_cuda.jsonl, scored as runs 7b[_<method>]_wide
# by experiments/replicates.py. Prints the job ids joined by ':' (also in results/replicates/w7_jobs_r<rep>.txt).
set -euo pipefail
cd "$(dirname "$0")/.."
source experiments/cluster.sh
REP=${1:?replicate number}
if [ "$REP" = 0 ]; then R=""; export WM_SEED=42 WM_CONFIG_DIR=$PWD/configs
else R=_r$REP; export WM_SEED=$((42 + REP)) WM_CONFIG_DIR=$PWD/configs/rep$REP; fi
test -f $WM_CONFIG_DIR/kgw.json
PY=".venv/bin/python"; M=Qwen/Qwen2.5-7B-Instruct
WIDE_A="de pt it ru zh ko ar id"; WIDE_B="vi sw bn mr ur ur-roman fr ja"   # same halves as the 14B wide pool
JOBS=()
for m in kgw unigram xsir sirm; do sfx=$([ $m = kgw ] && echo "" || echo _$m)
  for d in gluecos_mt lince_spaeng; do s=${d}_7b${sfx}${R}_cuda
    test -s results/$s.jsonl
    for h in A B; do langs=WIDE_$h; o=steam_${d}_7b${sfx}${R}_wide${h}_cuda
      cmd="$PY experiments/steam.py --offline --device cuda --model $M --method $m --batch 32 --languages ${!langs} --out results/$o.jsonl results/$s.jsonl"
      if [ -n "${DRY:-}" ]; then echo "[w7_$d$sfx$R$h] $cmd" >&2; JOBS+=(DRY); continue; fi
      JOBS+=($(sbatch --parsable $GPU_SBATCH -c 4 --mem=32G -t 3:00:00 \
        --export=ALL,WM_SEED=$WM_SEED,WM_CONFIG_DIR=$WM_CONFIG_DIR -J w7_${d}${sfx}${R}_$h -o results/$o.log --wrap "$cmd"))
    done
  done
done
[ -n "${DRY:-}" ] || echo "${JOBS[*]}" | tr ' ' ':' > results/replicates/w7_jobs_r$REP.txt
echo "${JOBS[*]}" | tr ' ' ':'
