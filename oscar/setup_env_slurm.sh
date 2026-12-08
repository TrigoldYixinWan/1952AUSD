#!/bin/bash
#SBATCH -J plusd_env_setup
#SBATCH -p batch
#SBATCH -n 4
#SBATCH --mem=24G
#SBATCH -t 01:00:00
#SBATCH -o /oscar/scratch/%u/plusd/logs/env-setup-%j.out

set -euo pipefail

# Shared by the GPU jobs, which source this file to skip installation.
available_oscar_modules() {
    { module -t avail "$1" 2>&1 || true; } |
        awk '{ sub(/\(.*/, "", $1); print $1 }'
}

load_oscar_modules() {
    local family candidate conda_module="" cuda_module=""
    module purge

    for family in miniforge3 miniforge mambaforge anaconda miniconda; do
        candidate=$(available_oscar_modules "$family" |
            awk -v family="$family" '$0 == family || index($0, family "/") == 1' |
            sort -V | tail -n 1)
        if [[ -n "$candidate" ]] && module load "$candidate"; then
            conda_module=$candidate
            break
        fi
    done
    if [[ -z "$conda_module" ]]; then
        printf 'No Conda module could be loaded. Inspect module -t avail.\n' >&2
        return 1
    fi

    if module load cuda/12.2; then
        cuda_module=cuda/12.2
    else
        candidate=$(available_oscar_modules cuda |
            awk '/^cuda\/12\./ && $0 != "cuda/12.2"' | sort -V | tail -n 1)
        if [[ -n "$candidate" ]] && module load "$candidate"; then
            cuda_module=$candidate
        fi
    fi
    printf 'Conda module: %s\nCUDA runtime: %s\n' \
        "$conda_module" "${cuda_module:-bundled with PyTorch}"
}

export_oscar_settings() {
    export HF_HOME="/oscar/scratch/$USER/.cache/huggingface"
    export PIP_CACHE_DIR="/oscar/scratch/$USER/.cache/pip"
    export TORCH_HOME="/oscar/scratch/$USER/.cache/torch"
    export CONDA_PKGS_DIRS="/oscar/scratch/$USER/.cache/conda_pkgs"
    export MUJOCO_GL="egl"
    export PYOPENGL_PLATFORM="egl"
}

init_oscar_conda() {
    local hook
    hook=$(conda shell.bash hook)
    set +u
    eval "$hook"
    set -u
}

activate_plusd_oscar() {
    # Some Conda activation scripts read optional, unset variables.
    set +u
    conda activate plusd_oscar
    set -u
}

setup_plusd_oscar() {
    local project="$HOME/projects/PLUSD"
    local model_dir="/oscar/scratch/$USER/plusd/models/vjepa2-vitl-fpc64-256"
    local envs
    load_oscar_modules
    export_oscar_settings
    init_oscar_conda

    envs=$(conda env list)
    if ! awk '$1 == "plusd_oscar" { found = 1 } END { exit !found }' <<< "$envs"; then
        conda create -n plusd_oscar python=3.11 -y
    fi
    activate_plusd_oscar

    # The setup job has no GPU, so check the wheel build rather than device availability.
    if ! python -c 'import torch, torchaudio, torchvision; assert torch.version.cuda' 2>/dev/null; then
        if ! python -m pip install --force-reinstall torch torchvision torchaudio \
            --index-url https://download.pytorch.org/whl/cu124; then
            python -m pip install --force-reinstall torch torchvision torchaudio \
                --index-url https://download.pytorch.org/whl/cu121
        fi
    fi

    local -a compatibility=()
    if python -c 'import torch; raise SystemExit(not (torch.__version__ < "2.6"))'; then
        # The cu121 index tops out at PyTorch 2.5.1. Transformers 5.0
        # supports this build and provides the V-JEPA 2 API used by PLUSD.
        compatibility+=("transformers==5.0.0")
    fi
    python -m pip install -r "$project/oscar/requirements_oscar.txt" "${compatibility[@]}"

    if [[ ! -s "$model_dir/config.json" || ! -s "$model_dir/model.safetensors" ||
          ! -s "$model_dir/video_preprocessor_config.json" ]]; then
        python -u - "$model_dir" <<'PY'
import sys

from huggingface_hub import snapshot_download

snapshot_download(repo_id="facebook/vjepa2-vitl-fpc64-256", local_dir=sys.argv[1])
PY
    fi

    # A preserved real models directory can still use the scratch checkpoint.
    local project_model="$project/models/vjepa2-vitl-fpc64-256"
    if [[ ! -e "$project_model" && ! -L "$project_model" ]]; then
        mkdir -p -- "$project/models"
        ln -sT -- "$model_dir" "$project_model"
    fi

    python -u - <<'PY'
import av
import cv2
import mujoco
import torch
import transformers

if not torch.version.cuda or not transformers.utils.is_torch_available():
    raise RuntimeError("A CUDA-enabled PyTorch wheel supported by Transformers is required")
for package in (torch, transformers, mujoco, av, cv2):
    print(f"{package.__name__}: {package.__version__}")
print(f"PyTorch CUDA build: {torch.version.cuda}")
PY
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    setup_plusd_oscar
fi
