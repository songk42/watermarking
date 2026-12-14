# Watermarking code-switched text: project handoff

Research project: do LLM text watermarks (KGW, Unigram, X-SIR, SIR-m) survive **code-switched** text (Hinglish, Spanglish) and **translation attacks**, and can **STEAM-style back-translation** recover them? Generator: Qwen2.5 (1.5B/7B/14B)-Instruct. Status as of 2026-12-14.

## Where things are

| File | Role |
|---|---|
| `REPORT.md` | The full record and source of truth for prose: questions and summary (1), related work (2), threat model (3), data (4), methods with every hyperparameter (5), results (6.1–6.9), limitations (7), next steps (8), file map (9). |
| `paper/paper.tex`, `paper/references.bib` | ACL-format conference paper (`[review]`, anonymous) condensed from REPORT.md. Not compiled here (no LaTeX on the cluster); build on Overleaf with the ACL template. |
| `multilingual-watermarking.pdf` | The paper we build on (X-SIR / cross-lingual watermarking; Google Translate attacker, NLLB in App. C.5). |
| `experiments/gluecos_mt_report.md` | Exact commands to reproduce every run. |
| `results/replicates/summary.{json,md}`, `metrics_<run>_r{0,1,2}.{json,log}` | **Paper numbers are means (± sd) from `summary.json`**; REPORT.md numbers are still replicate 0 (seed 42). Per-replicate `.log` files are human-readable and include 95% bootstrap CIs. |
| `results/replicates/third_lang_r0.json` | One-step third-language attack results (REPORT §6.9). |
| `experiments/metrics.py` | Calibration, AUC, TPR@1% FPR, STEAM max statistic, held-out language selection. |
| `experiments/rescore_unique.py` | Repetition-robust KGW/Unigram rescoring; outputs in `results/unique/`, which metrics read. |

## Pending work (check job state with `squeue -u $USER` / `sacct`)

1. **Replicates 1 and 2**: DONE (2026-12-14). `results/replicates/summary.{json,md}` has mean ± sd over 3 replicates for all 19 runs. The paper's results tables and quoted numbers now use these means (2026-12-14). **REPORT.md §6 still shows seed-42 numbers** and its single-seed limitation is outdated. Notable: CSW attack results vary a lot by seed (7B KGW Spanglish→English AUC 0.47/0.80/0.75; Unigram 0.54–0.97), because translations of mixed text are often incomplete.
2. **Aya on replicates 1 and 2**: DONE, in the summary. The author removed the Aya section from the paper; it remains in REPORT §6.8.
3. **One-step attack into a third language** (German, Turkish, Chinese; all four methods, 7B, seed 42): DONE, results in REPORT §6.9 and `results/replicates/third_lang_r0.json`. In the paper as Table `tab:third` (seed 42 only). To replicate over seeds, rerun `experiments/third_lang.py` with `WM_SEED`/`WM_CONFIG_DIR` set and the `_r<r>` generation stems.
4. **Text quality**: DONE. `experiments/quality.py` (unwatermarked 7B baselines `results/nowm_*_7b_cuda.jsonl`, seed 42 only) → `results/quality/quality_7b.{json,md}`. In the paper as §`sec:res-quality` and Table `tab:quality`; not yet in REPORT.md. Caveats: word-based measures (distinct-2, loops, code-mixing) only work on Latin script; the multilingual encoder handles romanized Hinglish poorly; the oracle's Hinglish perplexity is uninformative.
5. **14B counterparts of the 7B-only experiments: NOT RUN** (queued 2026-12-14, then cancelled by the author to run on another machine; no outputs were produced). Prepared: `experiments/run_14b.sh <rep>` lists every command (Unigram/X-SIR/SIR-m on the code-switched data; FLORES with all four watermarks, then NLLB; Aya on the 14B code-switched outputs; for replicate 0 also the de/tr/zh attack with the 14B translator and `quality.py --size 14b` baselines and scoring). It submits through Slurm; on another machine, run with `DRY=1` to print the commands (with `WM_SEED`/`WM_CONFIG_DIR` per replicate) and run them directly. `experiments/replicates.py` already lists the 14B runs, so `replicates.py score <r>` and `summarize` pick up their outputs. Estimated cost: about 70 GPU-hours per replicate on an L40S, most of it FLORES (14B is ~1.75x slower than 7B).

Only one session should run or rescore experiments; paper-revision sessions should only read results.

## Conventions and decisions (keep consistent)

- **Metrics:** AUC and TPR at 1% FPR against held-out human texts. Human snippets with even index calibrate the per-language null (z_ℓ, γ_ℓ); odd ones are the negatives. STEAM threshold τ* = 99th percentile of the max statistic over held-out humans.
- **"Changed" subset:** translation results are reported on outputs with character similarity < 0.5 to their source (difflib); near-copies are excluded, which slightly favours the attacker.
- **KGW/Unigram scores are unique-unit** (each distinct token pair / token counted once); this fixed inflated thresholds caused by looping back-translations.
- **Watermark params:** KGW/Unigram γ 0.5, δ 2, key 15485863 (r0); X-SIR/SIR-m δ 1 (not strength-matched with KGW; stated as a limitation). Full table: REPORT §5.8 and paper appendix.
- **Translators:** Qwen itself (main runs; sampled attack T 0.8, top-p 0.95, top-k 20; greedy back-translation); NLLB-200 1.3B attack / 600M back-translation (FLORES only, cannot write romanized Hinglish); Aya-Expanse-8B (code-switched data) with Devanagari tokens suppressed for Hinglish targets, because Aya ignores "romanized" in the prompt. Llama-3.1-8B-Instruct and Google Translate were not used (no access / external service).
- **Hindi script matters more than language:** Devanagari costs Qwen about one token per character, so Devanagari texts have few distinct tokens; romanized Hinglish behaves like English.

## Known weak spots (be careful when writing claims)

- Few negatives (196 code-switched, 300 FLORES): TPR@1% rests on the top 1–3 human scores. Prefer AUC for close comparisons.
- Human snippets are shorter than generated ones, and are a different genre for code-switched data (chat/tweets vs model outputs) — possible reason semantic watermarks look better there than on FLORES (untested hypothesis).
- X-SIR/SIR-m scores are not length-normalised; long Devanagari/Turkish back-translations distort their thresholds (low hi-deva AUCs for SIR are likely artefacts).
- Older Qwen STEAM runs capped back-translations at 400 tokens, truncating most Devanagari outputs; FLORES uses 1,400.
- Small subsets: Spanglish→Spanish has only 12–42 changed texts.
- References added by Claude and not yet checked by the author: `conneau2018muse`, `reimers2020multilingual`, `blondel2008louvain`, `dang2024aya`.

## Environment notes

Shared MIT ORCD cluster (see `/etc/claude-code/CLAUDE.md`): keep commands light, never traverse `/orcd/scratch` or `/orcd/pool`, read `~/orcd/.quota` instead of `du`, run GPU work through Slurm (`-p mit_normal_gpu --gres=gpu:l40s:1`, 2 GPUs per user, 6 h max). Use `.venv/bin/python`. KGW green lists are device-specific: detect/rescore on CUDA, as generated. Models are in `~/.cache/huggingface/hub`.
