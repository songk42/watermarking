#!/bin/bash
# Submit every experiment again as replicate <rep>: new sampling seed (42 + rep) and new watermark keys
# (configs/rep<rep>/, from experiments/make_replicate.py). Replicate 0 is the original run.
# Usage: experiments/run_replicate.sh <rep> [jobid that this replicate's NLLB job must wait for]
# Outputs carry the suffix _r<rep>, e.g. results/gluecos_mt_7b_xsir_r1_cuda.jsonl, results/flores_mono_7b_r1_nllb_cuda.jsonl.
# About 20 jobs and 45 GPU-hours per replicate (MIT: mit_normal_gpu allowed 64 queued jobs and 2 GPUs per user).
set -euo pipefail
cd "$(dirname "$0")/.."
source experiments/cluster.sh
REP=${1:?replicate number}; NLLB_AFTER=${2:-}
test -f configs/rep$REP/kgw.json || { echo "run: .venv/bin/python experiments/make_replicate.py $REP" >&2; exit 1; }
export WM_SEED=$((42 + REP)) WM_CONFIG_DIR=$PWD/configs/rep$REP
R=_r$REP
PY=".venv/bin/python"
WIDE_A="de pt it ru zh ko ar id"; WIDE_B="vi sw bn mr ur ur-roman fr ja"   # the 21-language pool, in two halves
sub() {  # sub <job name> <mem> <dependency or ''> <command>; DRY=1 prints instead of submitting
  if [ -n "${DRY:-}" ]; then echo "[$1$R mem=$2 dep=$3] $4" >&2; echo "DRY_$1"; return; fi
  sbatch --parsable $GPU_SBATCH -c 4 --mem=$2 -t $JOB_TIME ${3:+-d $3} \
    --export=ALL,WM_SEED=$WM_SEED,WM_CONFIG_DIR=$WM_CONFIG_DIR -J $1$R -o results/$1$R.log --wrap "$4"
}
gen() {  # gen <model> <dataset> <stem> <method>
  local n=""; [ "$2" = gluecos_mt ] && n="--n 200"
  echo "$PY experiments/$2.py --offline --device cuda --model $1 --method $4 $n --out results/$3.jsonl"
}
steam() {  # steam <model> <stem> <method> <batch> <out stem> [extra options]
  echo "$PY experiments/steam.py --offline --device cuda --model $1 --method $3 --batch $4 ${@:6} --out results/$5.jsonl results/$2.jsonl"
}

# 1.5B, KGW, code-switched data (default 5-language pool with the Turkish decoy)
M=Qwen/Qwen2.5-1.5B-Instruct; cmd=""
for d in gluecos_mt lince_spaeng; do s=${d}_1.5b${R}_cuda
  cmd+="$(gen $M $d $s kgw) && $(steam $M $s kgw 32 steam_$s) && "; done
sub rep_1.5b 32G "" "${cmd% && }" >/dev/null

# 7B, all four watermarks, code-switched data: one job per method
M=Qwen/Qwen2.5-7B-Instruct
for m in kgw unigram xsir sirm; do sfx=$([ $m = kgw ] && echo "" || echo _$m); cmd=""
  for d in gluecos_mt lince_spaeng; do s=${d}_7b${sfx}${R}_cuda
    cmd+="$(gen $M $d $s $m) && $(steam $M $s $m 32 steam_$s) && "; done
  sub rep_7b$sfx 32G "" "${cmd% && }" >/dev/null
done

# 7B, all four watermarks, FLORES: generation and STEAM as separate jobs (about 3.5 h each); then NLLB
gens=()
for m in kgw unigram xsir sirm; do sfx=$([ $m = kgw ] && echo "" || echo _$m); s=flores_mono_7b${sfx}${R}_cuda
  g=$(sub rep_flores_7b$sfx 32G "" "$(gen $M flores_mono $s $m)"); gens+=($g)
  sub rep_steam_flores_7b$sfx 32G afterok:$g "$(steam $M $s $m 32 steam_$s --max-tokens 1400)" >/dev/null
done
dep="afterok:$(IFS=:; echo "${gens[*]}")"; [ -n "$NLLB_AFTER" ] && dep+=",afterany:$NLLB_AFTER"   # shared NLLB cache
nllb=$(sub rep_nllb 32G "$dep" "$PY experiments/nllb_pipeline.py --gen flores_mono_7b{,_unigram,_xsir,_sirm}${R}_cuda --methods kgw unigram xsir sirm")

# 14B, KGW, code-switched data, default and 21-language pools: per dataset, generation + STEAM, then two wide halves
M=Qwen/Qwen2.5-14B-Instruct
for d in gluecos_mt lince_spaeng; do s=${d}_14b${R}_cuda
  g=$(sub rep_14b_$d 64G "" "$(gen $M $d $s kgw) && $(steam $M $s kgw 16 steam_$s)")
  sub rep_14b_wideA_$d 64G afterok:$g "$(steam $M $s kgw 16 steam_${d}_14b${R}_wideA_cuda --languages $WIDE_A)" >/dev/null
  sub rep_14b_wideB_$d 64G afterok:$g "$(steam $M $s kgw 16 steam_${d}_14b${R}_wideB_cuda --languages $WIDE_B)" >/dev/null
done
echo "replicate $REP submitted (seed $WM_SEED, configs $WM_CONFIG_DIR); NLLB job $nllb"
