"""Download facebook/vjepa2-vitl-fpc64-256 locally and verify GPU FP16 + SDPA forward pass."""

import json
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download
import torch
from transformers import AutoModel, AutoVideoProcessor


REPO_ID = "facebook/vjepa2-vitl-fpc64-256"
LOCAL_DIR = Path(r"d:\CursorRepos\PLUSD\models\vjepa2-vitl-fpc64-256")


def main() -> None:
    print(f"Python: {sys.version}")
    print(f"Torch: {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for V-JEPA 2 verification but torch.cuda.is_available() is False.")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"Downloading {REPO_ID} -> {LOCAL_DIR} ...")
    downloaded_path = snapshot_download(
        repo_id=REPO_ID,
        local_dir=str(LOCAL_DIR),
    )
    print(f"Snapshot ready at {downloaded_path} in {time.time() - t0:.1f}s")

    processor = AutoVideoProcessor.from_pretrained(str(LOCAL_DIR), local_files_only=True)
    try:
        model = AutoModel.from_pretrained(
            str(LOCAL_DIR),
            local_files_only=True,
            dtype=torch.float16,
            attn_implementation="sdpa",
        )
    except TypeError:
        model = AutoModel.from_pretrained(
            str(LOCAL_DIR),
            local_files_only=True,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
        )
    model = model.to("cuda").eval()

    # Create dummy 16-frame 256x256 RGB clip: list of 1 video [16, 3, 256, 256] uint8
    dummy_clip = torch.randint(0, 256, (16, 3, 256, 256), dtype=torch.uint8)
    inputs = processor([dummy_clip], return_tensors="pt")
    inputs_cuda = {}
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            if v.is_floating_point():
                inputs_cuda[k] = v.to(device="cuda", dtype=torch.float16)
            else:
                inputs_cuda[k] = v.to(device="cuda")
        else:
            inputs_cuda[k] = v

    with torch.inference_mode():
        outputs = model(**inputs_cuda)

    last_hidden = outputs.last_hidden_state
    print("Model config:", type(model.config).__name__)
    print("last_hidden_state shape:", tuple(last_hidden.shape), "dtype:", last_hidden.dtype)
    print("Any NaN:", bool(torch.isnan(last_hidden).any().item()))
    print("VRAM peak MB:", round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2))

    # Write verification artifact inside model folder
    verify_info = {
        "repo_id": REPO_ID,
        "local_dir": str(LOCAL_DIR),
        "config_class": type(model.config).__name__,
        "dummy_input_keys": {k: list(v.shape) for k, v in inputs_cuda.items() if isinstance(v, torch.Tensor)},
        "last_hidden_state_shape": list(last_hidden.shape),
        "last_hidden_state_dtype": str(last_hidden.dtype),
        "has_nan": bool(torch.isnan(last_hidden).any().item()),
        "gpu": torch.cuda.get_device_name(0),
        "vram_peak_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
    }
    (LOCAL_DIR / "verify_vjepa2.json").write_text(json.dumps(verify_info, indent=2), encoding="utf-8")
    print("Verification JSON saved to", LOCAL_DIR / "verify_vjepa2.json")


if __name__ == "__main__":
    main()
