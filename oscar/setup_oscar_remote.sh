#!/bin/bash
set -euo pipefail

checkquota || true
(command -v condos >/dev/null && condos) || true
module -t avail cuda 2>&1 || true
module -t avail miniforge 2>&1 || true

project="$HOME/projects/PLUSD"
scratch="/oscar/scratch/$USER"
mkdir -p "$project/data" "$scratch/plusd/"{logs,results/usd_experiments_v3,models}
mkdir -p "$scratch/.cache/"{huggingface,pip,torch,conda_pkgs}

if [[ -d "$HOME/data" && -w "$HOME/data" ]]; then
    printf 'Long-term storage: %s\n' "$HOME/data"
    mkdir -p "$HOME/data/plusd" 2>/dev/null || true
fi

link_scratch_dir() {
    local link=$1 target=$2 entries
    if [[ -d "$link" && ! -L "$link" ]]; then
        entries=$(find "$link" -mindepth 1 -maxdepth 1 -printf x -quit)
        if [[ -n "$entries" ]]; then
            printf 'Keeping non-empty directory: %s\n' "$link"
            return
        fi
        rmdir -- "$link"
    elif [[ -e "$link" && ! -L "$link" ]]; then
        printf 'Keeping existing file: %s\n' "$link" >&2
        return
    fi
    ln -sfnT -- "$target" "$link"
}

link_scratch_dir "$project/models" "$scratch/plusd/models"
link_scratch_dir "$project/data/usd_experiments_v3" "$scratch/plusd/results/usd_experiments_v3"

# Write the updated block atomically and preserve a symlinked .bashrc.
bashrc=$(realpath -m -- "$HOME/.bashrc")
tmp=$(mktemp -- "$bashrc.plusd.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT

if [[ -e "$bashrc" ]]; then
    awk '
        $0 == "# >>> PLUSD OSCAR CACHE >>>" {
            if (in_block) exit 1
            in_block = 1
            next
        }
        $0 == "# <<< PLUSD OSCAR CACHE <<<" {
            if (!in_block) exit 1
            in_block = 0
            next
        }
        !in_block { print }
        END { if (in_block) exit 1 }
    ' "$bashrc" > "$tmp" || {
        printf 'Could not update %s; check the PLUSD cache block markers.\n' "$bashrc" >&2
        exit 1
    }
    chmod --reference="$bashrc" "$tmp"
fi

cat >> "$tmp" <<'CACHE'
# >>> PLUSD OSCAR CACHE >>>
export HF_HOME="/oscar/scratch/$USER/.cache/huggingface"
export PIP_CACHE_DIR="/oscar/scratch/$USER/.cache/pip"
export TORCH_HOME="/oscar/scratch/$USER/.cache/torch"
export CONDA_PKGS_DIRS="/oscar/scratch/$USER/.cache/conda_pkgs"
export MUJOCO_GL="egl"
export PYOPENGL_PLATFORM="egl"
# <<< PLUSD OSCAR CACHE <<<
CACHE
mv -- "$tmp" "$bashrc"
printf 'Ready to submit setup_env_slurm.sh. Slurm logs: %s\n' "$scratch/plusd/logs"
