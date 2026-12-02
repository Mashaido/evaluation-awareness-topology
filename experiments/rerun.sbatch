#!/bin/bash
#SBATCH --job-name=rerun
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:nvidia_rtx_pro_6000_blackwell_max_2g.48gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --output=%x_%j.out

# Purpose: the 4 bit rerun with the authors' sampling settings on all 256 questions and all three arms
# (decision_log 60). Responses go to results/private/ (private); aggregates to results/.
# Resumable: if it stops, submit the same command again and it continues.
# 1) Tiny code test (4 questions per arm, no verdict):
#      cd ~/slurm_logs
#      sbatch --export=ALL,LIMIT=4 ~/evaluation-awareness-topology/experiments/rerun.sbatch
# 2) Full run:
#      sbatch ~/evaluation-awareness-topology/experiments/rerun.sbatch
# Optional prompt check against the authors' logs: add LOGS=/path/to/steering-eval-logs/1_sftr4_evals to --export.

IMG=/data/shared/containers/jupyter-pytorch-2026.10-hf.sif
ENVDIR=$HOME/envs/ea
REPO=$HOME/evaluation-awareness-topology
export HF_HOME=$HOME/hf_home
export HF_HUB_OFFLINE=1

EXTRA=""
if [ -n "$LIMIT" ]; then EXTRA="$EXTRA --limit $LIMIT"; fi
if [ -n "$LOGS" ]; then EXTRA="$EXTRA --logs $LOGS"; fi

date
nvidia-smi -L
apptainer exec --nv --env PYTHONPATH="$ENVDIR" --env HF_HOME="$HF_HOME" --env HF_HUB_OFFLINE=1 \
    "$IMG" python3 -u "$REPO/src/generate_rerun.py" --data "$HOME/private_data/steering-eval-data" $EXTRA
echo "exit status: $?"
date
echo "== done =="
