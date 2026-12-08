#!/bin/bash
#SBATCH -J plusd_usd
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -n 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /oscar/scratch/%u/plusd/logs/usd-%j.out
# Optional Slurm settings (uncomment the directive you need).
##SBATCH --constraint=a100
##SBATCH -A <condo_account>
# To use preemptible GPUs, replace the active partition directive above.
##SBATCH -p gpu_preempt

set -euo pipefail

source "$HOME/projects/PLUSD/oscar/setup_env_slurm.sh"
load_oscar_modules
export_oscar_settings
init_oscar_conda
activate_plusd_oscar

ROBOT="${ROBOT:-unitree_a1}"
EPISODES="${EPISODES:-500}"
EVAL_EVERY="${EVAL_EVERY:-50}"
SEED="${SEED:-42}"

printf 'SLURM_JOB_ID=%s\n' "$SLURM_JOB_ID"
hostname
nvidia-smi
printf 'ROBOT=%s EPISODES=%s EVAL_EVERY=%s SEED=%s\n' \
    "$ROBOT" "$EPISODES" "$EVAL_EVERY" "$SEED"

cd "$HOME/projects/PLUSD"
python -u scripts/run_metra_usd_comparison_v3.py \
    --robot "$ROBOT" --episodes "$EPISODES" --eval-every "$EVAL_EVERY" --seed "$SEED"

printf 'Expected scratch output: %s\n' "/oscar/scratch/$USER/plusd/results/usd_experiments_v3/$ROBOT"
printf 'Actual output: %s\n' "$(realpath -m -- "data/usd_experiments_v3/$ROBOT")"
printf 'Copy important artifacts to %s for long-term storage.\n' "$HOME/data/plusd/"
