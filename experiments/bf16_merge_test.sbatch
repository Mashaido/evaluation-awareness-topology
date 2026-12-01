#!/bin/bash
#SBATCH --job-name=bf16merge
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:nvidia_rtx_pro_6000_blackwell_max_2g.48gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=144G
#SBATCH --output=%x_%j.out

# Purpose: test whether the unrounded BF16 49B model plus the Hua adapter can run on one
# 48 GB slice by merging the adapter on the CPU, then splitting the model between GPU and CPU.
# Reports memory at each stage, one forward pass, and the speed of a short generation.
# Uses no data. Submit from ~/slurm_logs:
#   cd ~/slurm_logs
#   sbatch ~/evaluation-awareness-topology/experiments/bf16_merge_test.sbatch
# If the job stays PD (pending) in squeue, the REASON column says why (likely Resources: the
# node is nearly full on CPUs and memory).

IMG=/data/shared/containers/jupyter-pytorch-2026.10-hf.sif
ENVDIR=$HOME/envs/ea
REPO=$HOME/evaluation-awareness-topology
export HF_HOME=$HOME/hf_home
export HF_HUB_OFFLINE=1

date
nvidia-smi -L
free -g | head -2
apptainer exec --nv --env PYTHONPATH="$ENVDIR" --env HF_HOME="$HF_HOME" --env HF_HUB_OFFLINE=1 \
    "$IMG" python3 -u "$REPO/src/bf16_merge_test.py"
echo "exit status: $?"
date
echo "== done =="
