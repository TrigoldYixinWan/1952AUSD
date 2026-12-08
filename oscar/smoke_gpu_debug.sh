#!/bin/bash
#SBATCH -J plusd_smoke
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH -n 4
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o /oscar/scratch/%u/plusd/logs/smoke-%j.out

set -euo pipefail

source "$HOME/projects/PLUSD/oscar/setup_env_slurm.sh"
load_oscar_modules
export_oscar_settings
init_oscar_conda
activate_plusd_oscar

printf 'SLURM_JOB_ID=%s\n' "$SLURM_JOB_ID"
hostname
nvidia-smi
cd "$HOME/projects/PLUSD"

python -u - <<'PY'
import mujoco
import torch
from transformers import VJEPA2Model

if not torch.cuda.is_available():
    raise RuntimeError("PyTorch cannot access a CUDA GPU")
print(f"CUDA GPU: {torch.cuda.get_device_name()}")

scene = "data/assets/held_out_menagerie/unitree_a1/scene.xml"
physics = mujoco.MjModel.from_xml_path(scene)
state = mujoco.MjData(physics)
mujoco.mj_forward(physics, state)
with mujoco.Renderer(physics, height=256, width=256) as renderer:
    renderer.update_scene(state)
    pixels = renderer.render()
    if pixels.shape != (256, 256, 3) or not pixels.any():
        raise RuntimeError("MuJoCo EGL did not render non-zero RGB pixels")
print("MuJoCo EGL rendering passed")

model = VJEPA2Model.from_pretrained(
    "models/vjepa2-vitl-fpc64-256", dtype=torch.float16, local_files_only=True
).to("cuda").eval()
config = model.config
clip = torch.zeros(
    (1, config.tubelet_size, config.in_chans, config.crop_size, config.crop_size),
    dtype=torch.float16,
    device="cuda",
)
with torch.inference_mode():
    features = model(pixel_values_videos=clip, skip_predictor=True).last_hidden_state
if not features.numel() or not torch.isfinite(features).all().item():
    raise RuntimeError("V-JEPA 2 produced empty or non-finite features")
print(f"V-JEPA 2 FP16 forward passed: {tuple(features.shape)}")
PY

python -u scripts/run_metra_usd_comparison_v3.py --robot unitree_a1 --smoke-test
