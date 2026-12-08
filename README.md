# PLUSD — Cross-Embodiment Human Visual Preference Transfer for Unsupervised Skill Discovery

This repository contains the **PLUSD** codebase, human preference datasets, frozen **V-JEPA 2 (`M4-v2`)** reward ensemble, blind zero-shot evaluation results, and online **MuJoCo Menagerie METRA** skill-discovery experiments (`V1–V5`) on unseen commercial quadruped robots.

---

## Key Results

### Stage 1: Zero-Shot Cross-Embodiment Visual Judge (`E=5 M4-v2` Ensemble)
Trained strictly on **3 source quadrupeds** (`Unitree Go2`, `Google Barkour vB`, `Unitree Go1`; `1,500` crowdsourced pairwise clicks = `957` unique pairs, `test` accuracy `92.66%` / `96.10%` unanimous) using object-masked dual-view **V-JEPA 2 (`vitl-fpc64-256`)** spatiotemporal tokens:
- **Held-out blind test (`Unitree A1` & `ANYbotics ANYmal C`, `72` unseen clips / `864` pairs, zero target labels):**
  - Overall visual preference accuracy (`m_j`): **`85.53%`** (Spearman $\rho = 0.7317$)
  - Clean vs. Collapse accuracy: **`94.10%`**, OOD AUROC: **`0.9462`** (`ANYmal C` **`97.92%`**, `Unitree A1` `90.28%`)

### Stage 2: Online METRA USD Comparison (`V5`, `250k` Env Steps on RTX 6000D)
Evaluated zero-shot on both unseen Menagerie quadrupeds under `obs_normalizer` (32 unlabeled rollouts), bipolar `neg_only`-gated `s_vis`, dimensionless EMA std-ratio scaling `lambda_eff`, and `ALPHA_MIN = 0.005`:

| Unseen Robot | Method | Disp (m) | Upright Disp Score (m) | Fall Rate | Final-Half Upright | Endpoint Spread (m) | Grid Cells |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ANYbotics ANYmal C`** | Vanilla METRA | `1.2659` | `0.2607` | `93.75%` | `0.0625` | `1.6298` | `42` |
| | METRA + Naive | `1.2649` | `1.2131` (`4.65x`) | `6.25%` | **`0.9395`** | `1.7329` | `74` |
| | **PLUSD-METRA** | **`1.5351`** | **`1.5010` (`5.76x`)** | **`6.25%`** | `0.9375` | **`2.0593`** | **`77`** |
| **`Unitree A1`** | Vanilla METRA | `1.3514` | `0.2843` | `87.50%` | `0.1250` | `1.7381` | `35` |
| | **METRA + Naive** | **`1.7773`** | **`1.7773` (`6.25x`)** | **`0.00%`** | **`1.0000`** | **`2.5298`** | **`79`** |
| | PLUSD-METRA | `0.9481` | `0.9481` (`3.33x`) | **`0.00%`** | **`1.0000`** | `1.2855` | `33` |

---

## Repository Layout

```text
PLUSD/
├── README.md
├── RESEARCH_PROGRESS.md                  # Chronological experiment & engineering log (Rounds 1–17b)
├── proposalPLUSD_v4.md                   # Formal research proposal & formulation
├── scripts/
│   ├── build_multi_embodiment_dataset_v3.py
│   ├── extract_vjepa_and_queues_v3.py
│   ├── prepare_quadruped_dataset_v3.py
│   ├── train_quadruped_reward_v3.py      # Frozen E=5 M4-v2 visual judge training + calibration
│   ├── eval_heldout_quadrupeds_v3.py     # Stage 1 zero-shot evaluation on A1 & ANYmal C
│   ├── run_metra_usd_comparison_v3.py    # Local Stage 2 USD experiments (V1–V3)
│   ├── run_metra_usd_cloud_v4.py         # Cloud 8-worker high-throughput METRA USD (V4, 200k)
│   └── run_metra_usd_cloud_v5.py         # Cloud V5 (obs_normalizer + neg_only gate + EMA scaling, 250k)
├── annotator/                            # Blind dual-view H.264 pairwise annotation web app & server
├── data/
│   ├── annotations/                      # Pairwise queues, human labels & frozen train/calib/test splits
│   ├── manifests/                        # Clip indices & inventory metadata
│   ├── models/quadruped_reward_v3/       # Frozen E=5 M4-v2 checkpoint & training diagnostics
│   ├── eval_heldout_v3/                  # Held-out A1 & ANYmal C zero-shot clips, metrics & figures
│   ├── usd_experiments_v3/               # Local V1–V3 METRA USD metrics, curves & rollout grids
│   ├── usd_experiments_v4/               # Cloud V4 200k metrics, curves & rollout grids
│   ├── usd_experiments_v5/               # Cloud V5 250k metrics, curves & rollout grids
│   └── cloud_logs_autodl_20261208/       # Cloud training stdout logs
└── oscar/                                # Brown Oscar cluster transfer/setup scripts
```

---

## Reproduction Notes (Gitignored Heavy Assets)

Large raw datasets, MuJoCo Menagerie model XML/meshes, cached V-JEPA 2 token shards, and the pretrained V-JEPA 2 backbone weights are excluded from Git via `.gitignore`:
1. **V-JEPA 2 Backbone:** Download HuggingFace `facebook/vjepa2-vitl-fpc64-256` into `models/vjepa2-vitl-fpc64-256/`.
2. **MuJoCo Menagerie Assets:** Place training assets under `data/assets/mujoco_menagerie/` and held-out target assets (`unitree_a1`, `anybotics_anymal_c`, `unitree_g1`) under `data/assets/held_out_menagerie/`.
3. **Annotator Access Tokens:** Copy your private token mapping to `data/annotations/access_tokens.json` before starting `annotator/server.py`.
4. **Run Stage 2 V5 Experiment:**
   ```bash
   python scripts/run_metra_usd_cloud_v5.py --robot anybotics_anymal_c --total-steps 250000 --eval-every-steps 50000 --n-envs 8 --vjepa-batch 16 --judge-stride 2 --seed 42
   ```
