# Cluster-specific settings, sourced by the Slurm launchers (run_14b.sh, run_replicate.sh, run_model.sh, r14_finish.sh).
# Current cluster: UW Hyak klone. Override any of these in the environment before calling a launcher, e.g.
#   GPU_SBATCH="-A stf -p ckpt-g2 --gres=gpu:l40s:1" bash experiments/run_14b.sh 0
# Earlier runs (MIT ORCD) used: -p mit_normal_gpu --gres=gpu:l40s:1, 6 h max, 64 queued jobs per user.

# Models live in group storage (home has a 10 GB quota). Jobs inherit this through sbatch --export=ALL.
export HF_HOME=${HF_HOME:-/mmfs1/gscratch/dynamicsai/songk42/.cache/huggingface}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/mmfs1/gscratch/dynamicsai/songk42/.cache/uv}

# L40S, as on MIT ORCD. Required for KGW: its green lists come from CUDA torch.randperm, whose random stream depends on
# the GPU model, so KGW scores only reproduce on L40S (checked 2026-12-14: A40 gives z off by up to 7; L40S exact).
# Unigram / X-SIR / SIR-m reproduce on A40 too (-A dynamicsai -p gpu-a40 --gres=gpu:a40:1), but keep one GPU type.
# Preemptible alternative with more L40S: -A stf -p ckpt-g2 --gres=gpu:l40s:1 (preempted jobs are requeued; generation/STEAM resume from their output, check the others first).
GPU_SBATCH=${GPU_SBATCH:-"-A stf -p gpu-l40s --gres=gpu:l40s:1"}
# Per-job wall time. The launchers still split long FLORES steps into two resuming jobs (timeout 345m each), so 6 h is enough.
JOB_TIME=${JOB_TIME:-6:00:00}

# Data root used by gluecos_mt.py / lince_spaeng.py / flores_mono.py defaults (Path.home()/'GLUECoS/...'):
# ~/GLUECoS is a symlink to /mmfs1/gscratch/dynamicsai/songk42/data/GLUECoS.
