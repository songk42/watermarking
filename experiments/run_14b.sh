#!/bin/bash
# 14B counterparts of the 7B-only experiments, for replicate <rep> (0 = seed 42 / original keys; 1, 2 = configs/rep<rep>/):
#   - Unigram, X-SIR, SIR-m on the code-switched data (KGW 14B already exists: run_replicate.sh)
#   - FLORES monolingual control, all four watermarks; then the NLLB translator on it
#   - Aya-Expanse-8B as translator on the 14B code-switched outputs, all four watermarks
#   - replicate 0 only (as at 7B): one-step attack into de/tr/zh, unwatermarked baselines and text quality
# Usage: experiments/run_14b.sh <rep> [jobid the NLLB job waits for (shared NLLB cache)]
# Prints "<last job ids>" so a later replicate or scoring job can depend on them.
# 14B generates about 1.75x slower than 7B: FLORES generation and STEAM (~5.5 and ~6.5 h) run as two chained
# 6-hour jobs each; the scripts resume from their output file, and a partly written last line is dropped first.
set -euo pipefail
cd "$(dirname "$0")/.."
REP=${1:?replicate number}; NLLB_AFTER=${2:-}
if [ "$REP" = 0 ]; then R=""; export WM_SEED=42 WM_CONFIG_DIR=$PWD/configs
else R=_r$REP; export WM_SEED=$((42 + REP)) WM_CONFIG_DIR=$PWD/configs/rep$REP; fi
test -f $WM_CONFIG_DIR/kgw.json
PY=".venv/bin/python"; M=Qwen/Qwen2.5-14B-Instruct
ALL=()
sub() {  # sub <job name> <mem> <dependency or ''> <command>; DRY=1 prints instead of submitting
  if [ -n "${DRY:-}" ]; then echo "[$1${R:-_r0} mem=$2 dep=$3] $4" >&2; echo "DRY_$1"; return; fi
  local j; j=$(sbatch --parsable -p mit_normal_gpu --gres=gpu:l40s:1 -c 4 --mem=$2 -t 6:00:00 ${3:+-d $3} \
    --export=ALL,WM_SEED=$WM_SEED,WM_CONFIG_DIR=$WM_CONFIG_DIR -J $1${R:-_r0} -o results/$1${R:-_r0}.log --wrap "$4")
  echo $j
}
gen() {  # gen <dataset> <stem> <method>
  local n=""; [ "$1" = gluecos_mt ] && n="--n 200"
  echo "$PY experiments/$1.py --offline --device cuda --model $M --method $3 $n --out results/$2.jsonl"
}
steam() {  # steam <stem> <method> [extra options]
  echo "$PY experiments/steam.py --offline --device cuda --model $M --method $2 --batch 16 ${@:3} --out results/steam_$1.jsonl results/$1.jsonl"
}
trim() { echo "{ [ ! -s $1 ] || [ -z \"\$(tail -c1 $1)\" ] || sed -i '\$d' $1; }"; }  # drop a partial last line
sfx() { [ $1 = kgw ] && echo "" || echo _$1; }

# code-switched data, Unigram / X-SIR / SIR-m: one job per method and dataset (generation + 5-language STEAM)
declare -A CSJ
for m in unigram xsir sirm; do
  for d in gluecos_mt lince_spaeng; do s=${d}_14b$(sfx $m)${R}_cuda
    CSJ[$m$d]=$(sub r14_${d}$(sfx $m) 64G "" "$(gen $d $s $m) && $(steam $s $m)"); ALL+=(${CSJ[$m$d]})
  done
done

# FLORES, all four watermarks: generation in two chained parts, then STEAM (1,400 tokens) in two chained parts
GENS=()
for m in kgw unigram xsir sirm; do s=flores_mono_14b$(sfx $m)${R}_cuda; f=results/$s.jsonl; sf=results/steam_$s.jsonl
  a=$(sub r14_flores$(sfx $m)_a 64G "" "timeout 345m $(gen flores_mono $s $m) || [ \$? = 124 ]")
  b=$(sub r14_flores$(sfx $m)_b 64G afterok:$a "$(trim $f) && $(gen flores_mono $s $m)")
  c=$(sub r14_steam_flores$(sfx $m)_a 64G afterok:$b "timeout 345m $(steam $s $m --max-tokens 1400) || [ \$? = 124 ]")
  e=$(sub r14_steam_flores$(sfx $m)_b 64G afterok:$c "$(trim $sf) && $(steam $s $m --max-tokens 1400)")
  GENS+=($b); ALL+=($a $b $c $e)
done

# NLLB translator on the 14B FLORES outputs (reuses the cached human translations)
dep="afterok:$(IFS=:; echo "${GENS[*]}")"; [ -n "$NLLB_AFTER" ] && dep+=",afterany:$NLLB_AFTER"
NLLB=$(sub r14_nllb 32G "$dep" "$PY experiments/nllb_pipeline.py --model $M --gen flores_mono_14b{,_unigram,_xsir,_sirm}${R}_cuda --methods kgw unigram xsir sirm")
ALL+=($NLLB)

# Aya-Expanse-8B translator on the 14B code-switched outputs (KGW 14B generations already exist)
aya() {  # aya <job name> <dependency or ''> <method> <method>
  local g="" ms=""; for m in $3 $4; do for d in gluecos_mt lince_spaeng; do g+=" ${d}_14b$(sfx $m)${R}_cuda"; ms+=" $m"; done; done
  sub $1 48G "$2" "cd experiments && ../$PY llm_translate.py --model $M --gen$g --methods$ms"
}
ALL+=($(aya r14_aya_kgwunigram afterok:${CSJ[unigramgluecos_mt]}:${CSJ[unigramlince_spaeng]} kgw unigram))
ALL+=($(aya r14_aya_xsirsirm afterok:${CSJ[xsirgluecos_mt]}:${CSJ[xsirlince_spaeng]}:${CSJ[sirmgluecos_mt]}:${CSJ[sirmlince_spaeng]} xsir sirm))

if [ "$REP" = 0 ]; then
  # one-step attack into de / tr / zh with the 14B translator, then unique-unit rescoring and scoring
  third() {  # third <job name> <dependency or ''> <method> <method>
    local g="" ms=""; for m in $3 $4; do for d in gluecos_mt lince_spaeng; do g+=" ${d}_14b$(sfx $m)_cuda"; ms+=" $m"; done; done
    sub $1 64G "$2" "cd experiments && ../$PY third_lang.py translate --model $M --translator $M --batch 32 --gen$g --methods$ms"
  }
  t1=$(third r14_third_kgwuni afterok:${CSJ[unigramgluecos_mt]}:${CSJ[unigramlince_spaeng]} kgw unigram)
  t2=$(third r14_third_sir afterok:${CSJ[xsirgluecos_mt]}:${CSJ[xsirlince_spaeng]}:${CSJ[sirmgluecos_mt]}:${CSJ[sirmlince_spaeng]} xsir sirm)
  files=""; fams=""; for m in kgw unigram xsir sirm; do for d in gluecos_mt lince_spaeng; do
    files+=" third_${d}_14b$(sfx $m)_cuda"; fams+=" $([ $m = kgw ] || [ $m = unigram ] && echo kgw || echo mean)"; done; done
  t3=$([ -n "${DRY:-}" ] && echo DRY_t3 || sbatch --parsable -p mit_normal_gpu --gres=gpu:l40s:1 -c 2 --mem=16G -t 1:00:00 -J r14_third_score -o results/r14_third_score.log \
    --dependency=afterok:$t1:$t2 --wrap "$PY experiments/rescore_unique.py --method kgw --model $M --steam third_gluecos_mt_14b_cuda third_lince_spaeng_14b_cuda && $PY experiments/rescore_unique.py --method unigram --model $M --steam third_gluecos_mt_14b_unigram_cuda third_lince_spaeng_14b_unigram_cuda && cd experiments && ../$PY third_lang.py score --files$files --families$fams --json ../results/replicates/third_lang_14b_r0.json")
  # unwatermarked 14B baselines (FLORES waits for the KGW FLORES generation it mirrors), then quality scoring
  ALL+=($t1 $t2 $t3)
  for ds in gluecos lince flores; do
    d=""; [ $ds = flores ] && d=afterok:${GENS[0]}
    ALL+=($(sub r14_nowm_$ds 64G "$d" "cd experiments && ../$PY quality.py --size 14b baseline --dataset $ds"))
  done
fi
echo "${ALL[*]}" | tr ' ' ':' > results/replicates/r14_jobs_r$REP.txt
echo "14B replicate $REP submitted (seed $WM_SEED): ${#ALL[@]} jobs; NLLB job $NLLB"
