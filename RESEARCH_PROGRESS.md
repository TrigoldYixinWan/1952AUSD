# PLUSD 研究总控进程文档（Living Research Progress）

> **维护规则（Living-Document Protocol）**：本文件为项目唯一权威进展总账（Single Source of Truth）。**从当前回合起，每一轮工程执行结束前都必须同步更新本文件的对应章节与“推进日志”表，并核对最新文件路径、实测数字与验证结果。**

- **最后更新**：2026-12-07
- **当前阶段定位**：**`P0–P1.5` 底座 + 四足 `E=5 M4-v2` 冻结裁判 + 四足 Stage 1 留出零样本盲测 + Stage 2 MuJoCo METRA 三方法 USD 对比全部跑通；远程 3 人 HTTPS 协同标台（`:8765` + Cloudflare）持续在线等待人形剩余标注（四足：`Go2+Barkour vB+Go1` $\rightarrow$ `ANYmal C+A1`；人形：`H1+Booster T1+Berkeley` $\rightarrow$ `Unitree G1+DMC Humanoid`）**
- **核心设计锚点文档**：
  - 主技术提案（v4.2）：[proposalPLUSD_v4.md](file:///d:/CursorRepos/PLUSD/proposalPLUSD_v4.md)
  - 双形态 3+2 规划与 USD 基线清单：[quadruped_multi_embodiment_plan.md](file:///d:/CursorRepos/PLUSD/quadruped_multi_embodiment_plan.md)
  - 精简标注计划 v2.2（主用）：[annotation_plan_v2_lean.md](file:///d:/CursorRepos/PLUSD/annotation_plan_v2_lean.md)（v1 归档：[dataset_and_annotation_plan.md](file:///d:/CursorRepos/PLUSD/dataset_and_annotation_plan.md)）

---

## 0. 全局推进快照与状态看板

| 模块 | 当前状态 | 关键实测进展 | 下一步动作 |
|---|---|---|---|
| **数据集下载与双轴防泄露整理** | `[DONE]` | `592` 条下载零错误；`437` 独立 `source_take`；`6` 份 Tier-A SHA-256 吻合；G1 零泄露 | 保持硬件隔离区零泄露（`unitree_a1` / `anybotics_anymal_c` / `unitree_g1`） |
| **100STYLE 双视角渲染** | `[DONE]` | `184` 个物理 BVH $\rightarrow$ **`736`** 段 `256×256` 16 帧 MP4（`33.07 MB`），`0` 跳过 | 后续按需直接输出物理仿真/渲染前景 mask |
| **V-JEPA 2 部署与全量表征缓存** | `[DONE]` | `.venv_vjepa` (`torch 2.6.0+cu124`, RTX 4090)；全量 **`1,636`** 片段（四足 `900` + 人形 `736`）；`27` 个 FP16 `.pt` 分片（`6.391 GB`） | 保持主干绝对冻结，下游直接读取分片/摘要 |
| **表征可视化、重渲染诊断与去背景消融** | `[VALIDATED]` | 时空 PCA + 线性可分探针；**`M4-v2`（广谱随机化+球面/谱归一化+时空解耦+软掩码）OOD `91.9%–93.0%`、漂移降 `4×`（`0.22–0.25σ`）；加 `InfoNCE` 后 128 维跨背景检索 `75.0%`、SNR `17.89`** | 正式评审团采用 `M4-v2`；若同时作通用低维表征则挂双头 + `InfoNCE` |
| **标注队列与人类偏好标注界面** | `[DONE / IN-PROGRESS]` | **四足 `3×500=1,500` 点击已全部完工**（导出 [quadruped_merged_v3.jsonl](file:///d:/CursorRepos/PLUSD/data/annotations/v3_multi_embodiment/exports/quadruped_merged_v3.jsonl) `957` 对）；人形 `ann_01` 已标完 `500` 对，其余进行中 | 保持 `:8765` + Cloudflare HTTPS 在线等待人形剩余标注 |
| **`E=5` Masked RPF 裁判与留出零样本盲测** | `[QUADRUPED DONE]` | **四足 `E=5 M4-v2` 永久冻结**：源域 `test` **`92.66%`**；**留出靶机 `A1 + ANYmal C`（`72` 段 / `864` 对）Zero-Shot 盲测 `m_j` 成对精度 `85.53%`**（`Steady 93.98%` / `Clean vs Collapse 94.10%` / AUROC `0.9462`），实证 `-D_j` 受 $\Delta_{\text{morph}}$ 偏移跌至 `53.07%` | 保持四足模型永久冻结；待人形标完后同管线训人形 `M4-v2` 并在 `G1/DMC` 盲测 |
| **METRA 三通路偏好注入与在线 USD 对比** | `[QUADRUPED DONE / HUMANOID PENDING]` | **完成云端 RTX 6000D V5 25 万步高稳定对比（`METRA + Naive z` 与 `PLUSD-METRA` 双双大幅反超 `Vanilla METRA`）**：在引入 `1952A-Final-Project` 启发的三项无偏 RL 耦合改进（无标签 rollout 状态归一化 `obs_normalizer`、`neg_only` 双极倾倒门控 `s_vis` 与 EMA 量纲自适应缩放 `lambda_eff`，配 `ALPHA_MIN=0.005`，严格保持 DMC 蜘蛛数据不混入三狗裁判）后，① **`ANYmal C`** `250k` 步：`PLUSD-METRA` 拿下全场第一（总位移 `1.5351 m`、直立位移得分 **`1.5010 m` = Vanilla 5.76 倍**、`fall_rate=6.25%`、`final_half_up=0.9375`、`spread=2.0593 m`、`cells=77`），`METRA + Naive z` 紧随其后（`upright_disp=1.2131 m`、`fall_rate=6.25%`），而 `Vanilla METRA` `fall_rate=93.75%`（`upright_disp=0.2607 m`）；② **`Unitree A1`** `250k` 步：`METRA + Naive z` 零倾倒强势领先（`1.7773 m` = **Vanilla 6.25 倍**、`fall_rate=0.0%`、`final_half_up=1.0`、`spread=2.5298 m`、单技能最高 `4.496 m`），`PLUSD-METRA` 同样零倾倒大幅领先 `Vanilla`（`0.9481 m` = **Vanilla 3.33 倍**、`fall_rate=0.0%`、`final_half_up=1.0`），而 `Vanilla METRA` 仍有 `87.50%` 倾倒（`upright_disp=0.2843 m`） | 待人形剩余标注完成后训练人形裁判并在云端跑 `G1 / DMC Humanoid`；同步开展多种子消融与 `A1 PLUSD-METRA` 门控/多样性增益调优 |

---

## 1. 数据集管理、目录规范与防泄露维护

### 1.1 已下载与整理资产台账（详见 [DATA_SUMMARY.md](file:///d:/CursorRepos/PLUSD/data/manifests/DATA_SUMMARY.md)）

- **磁盘架构**：[download_datasets.py](file:///d:/CursorRepos/PLUSD/scripts/download_datasets.py) 拉取至 `data/raw/`（总记录 `592`，错误 `0`，回执见 [download_receipt.json](file:///d:/CursorRepos/PLUSD/data/manifests/download_receipt.json)）；[organize_and_catalog.py](file:///d:/CursorRepos/PLUSD/scripts/organize_and_catalog.py) 通过 NTFS 硬链接（`os.link`）分类归档至 `data/organized/`，零重复磁盘消耗。

| 形态 | 总索引条目 | 纳入 USD 池 | 剔除/隔离条目 | 有效数据体量 | 核心子集与职责 |
|---|---:|---:|---:|---:|---|
| **四足 (`quadruped`)** | `380` | `359` | `21`（`ai4_dog_synth_half_flip_jump` 非移动特技） | `6438.56 MB` | • `AMP_for_hardware` + `LocoMuJoCo v0.4.1`（Unitree A1 稳态参照）<br>• `kine2go` 干净 + `kine2go_perturbed` 140 路扰动 rollout（Go2 稳态与失稳恢复）<br>• `ExORL_quadruped`（`random/icm/diayn/proto` 四梯度，共 120 NPZ + 80 MP4）<br>• `OGBench antmaze-medium-navigate`（转向/导航过渡） |
| **人形 (`humanoid`)** | `887` | `232` | `626`（`100STYLE` 77 种戏剧风格） + **`29`（G1 隔离区）** | `8419.73 MB` | • `100STYLE` 精选 23 种物理风格（4 风格组 × `FW/BW/SW/FR/BR/SR/ID` 稳态 + `TR1/2/3` 过渡），共 **`184` 个物理 BVH**（带 `Frame_Cuts.csv` 裁切）<br>• `Unitree_LAFAN1`（H1 & H1_2 连续步态锚定）<br>• `MoCapAct_sample_small`（18 组 CMU Humanoid 质量梯度）<br>• `OGBench humanoidmaze-medium-navigate` |

### 1.2 防泄露双轴维护铁律

1. **硬件隔离轴（Target Quarantine — 双形态 `2+2` 严格留出 USD 验证集）**：
   - **四足隔离区**：**`ANYbotics ANYmal C / D`** 与 **`Unitree A1`**（含本地已下载 `a1_amp_and_loco` 8 份轨迹，从源池切离封存），严禁进入 3 狗训练集（`Go2 + Barkour vB + Go1`）的渲染、标注、V-JEPA 训练或支持库；
   - **人形隔离区**：**`Unitree G1`**（`held_out_quarantine/` 内 29 条）与 **`DMC Humanoid`**，严禁进入 3 人形训练集（`Unitree H1` + `Booster T1` + `Berkeley Humanoid`）的任何训练或校准（[verify_vjepa_index.py](file:///d:/CursorRepos/PLUSD/scripts/verify_vjepa_index.py) 强制断言零命中）。
2. **源轨迹切分轴（Source-Take Disjointness）**：全库共锁定 `437` 个独立 `source_take`（其中已抽 V-JEPA 特征池涵盖 `271` 个独立 `(morphology, dataset, take)`）；**同一 `source_take` 的全部窗口严格归属单一 split**（`train` / `reference` / `calib` / `test`），零跨 split 重叠。
3. **100STYLE 双视角渲染规范**（[render_100style_dualview.py](file:///d:/CursorRepos/PLUSD/scripts/render_100style_dualview.py)）：
   - 纯 NumPy FK 解析 `184` 个 BVH（cm→m，60 fps），按 `Frame_Cuts.csv` 区间裁切，每段取至多 `4` 个不重叠 `96` 帧窗口（`stride=6` $\rightarrow$ 16 帧 @ 10 fps）。
   - 上半屏 `[0:128, 0:256]` 为体朝向对齐侧视图 `SIDE (ALIGNED)`，下半屏 `[128:256, 0:256]` 为后斜 45° 视角 `REAR-45`，绘制世界网格、投影影子及左蓝右橙肢体配色，中间 `2px` 深色分割线。产出 **`736`** 段 MP4（`33.07 MB`），清单见 [humanoid_rendered_clips.jsonl](file:///d:/CursorRepos/PLUSD/data/manifests/humanoid_rendered_clips.jsonl)。

---

## 2. 偏好标注体系、信息关联与标注界面设计（v2.0 目标对齐精简版）

完整可执行规范见 [annotation_plan_v2_lean.md](file:///d:/CursorRepos/PLUSD/annotation_plan_v2_lean.md)（v1 重型三表设计归档于 [dataset_and_annotation_plan.md](file:///d:/CursorRepos/PLUSD/dataset_and_annotation_plan.md)）。

### 2.1 单表直连索引链（砍掉人工 `clip_tags` 粗标表）

```text
原始 BVH / MP4  ──▶  [索引库] vjepa_clip_index.sqlite & *_vjepa_index.jsonl
   (clip_id, source_take, sampled_frame_indices[16], temporal_token_to_frames[8×2], source_bvh_sampled_frames[16])
                         │
                         └──▶  [单表标注] data/annotations/*_preferences_v2.jsonl
                                  (clip_a, clip_b, regime_k ∈ {steady, transitional}, label ∈ {1.0, 0.0, 0.5, "both_bad", null})
```

- **直连主键**：[vjepa_clip_index.sqlite](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/vjepa_clip_index.sqlite) 通过 `clip_id` 直接向标注 JSONL 提供 `source_dataset`、`source_take`、`split` 与 16/8 帧映射；参考锚点 $\mathcal{A}_k$ 改为从 `reference` split 高胜率片段自动提取后 2 分钟目视确认，免除 Round 1 人工逐条填表。

### 2.2 v3.0 极简零 Warmup 双形态预算（`≤ 1.5h / 人` 完成人+狗总标注）

| 波次 / 用途 | 所属 Split | 四足 / 人形各自唯一对数 | 每人点击（单形态） | 设计重点与统计学保障（3 人沙漏协同） |
|---|---|---:|---:|---|
| **`Warmup`** | — | **`0`** | `0` | 已砍掉冗余热身；靠页顶 `Guide` + `<1.2s` 过滤与静默 QC 替代 |
| **`Train`** | `train` | **`750`** | **`250`** | 3 人不重叠分担；`80%` 同机型（`200`/机）+ `20%` 跨机型桥接（`50`/对） |
| **`Calib`** | `calib` | **`75`** | **`75`** | 3 人共享众投（每机 25：`15 Steady + 10 Trans`），独立校准 $(q_k^{\min}, \tau_k)$ |
| **`Test`** | `test` | **`150`** | **`150`** | 3 人共享众投（每机 50）；单形态整体 Wilson 95% CI **`±4.8%`**、单机型 **`±8.5%`** |
| **`Silent QC`** | 混入主流程 | *(复标)* | **`25`** | `5%` 左右互换复标（$\ge 88\%$ 自洽）+ 环路矛盾（$<5\%$） |
| **合计** | **单轮直通** | **各自 `975` 唯一对（合计 `1,950`）** | **`500`/形体 $\rightarrow$ `1,000` 合计** | **按 `4.0–5.0s/对` 计，每人总耗时 `67–83 分钟`（严格 `≤ 1.5h`）** |

### 2.3 极简 5 键全键盘 `1v1` 远程协同标注系统（`[LIVE v3.0]` — 已上线公网 HTTPS 与本机端口 `8765`）

- **最新状态**：已全面切换到 v3.0 零 Warmup 6 机统一双视角独立隔离目录：`v3` 队列、写盘与导出全部隔离于 `data\annotations\v3_multi_embodiment\`（`queues/`、`labels\{morphology}_{ann}_preferences_v3.jsonl`、`exports\{morphology}_merged_v3.jsonl`）；上一轮 `v2` 数据完整封存至 `data\annotations\archive_v2\`（保留 `ann_01=118`、`ann_02=395` 条实标及旧队列），二者物理目录完全隔离且互不干扰。由 [build_multi_embodiment_dataset_v3.py](file:///d:/CursorRepos/PLUSD/scripts/build_multi_embodiment_dataset_v3.py) 与 [extract_vjepa_and_queues_v3.py](file:///d:/CursorRepos/PLUSD/scripts/extract_vjepa_and_queues_v3.py) 生成。

- **唯一交互模式**：左右并排同步播放两段 **`3.2s @ 20 fps`（64 帧，模型侧按 `10 Hz` 均匀取 `32` 帧 / `16` 时间 token）** 同源同背景 H.264 片段（50% 自动交换左右并记录 `display_order_swapped`，后台静默预加载下 2 对；向标注员仅返回盲态 HMAC ID 以防泄露数据集/算法来源），配置**底部同步进度条、`0.0s / 3.2s` 时间胶囊、播完尾帧短暂定格 `350ms` 再同步重播**、支持切换 **`Quadruped / Humanoid`**、阶段过滤与实时 3 人在线/进度同步条，**手不离键盘**：
  - `A / ←`（左更好 `1.0`）、`D / →`（右更好 `0.0`）、**`S / ↓`（同等优秀平局 `0.5` — 保护全向多样性）**、**`Z`（均翻倒/仰躺滑动/僵死 `"both_bad"` — 替代独立粗标表）**、`W / Backspace`（跳过/撤销）、**`X`（`1.0x / 0.5x` 慢放切换）**、`Space`（同步重播）。
- **服务脚本与 3 人线上协同**：[server.py](file:///d:/CursorRepos/PLUSD/annotator/server.py)（Token 鉴权 + 账号隔离 + 启动强校验 `v3_multi_embodiment` + 线程安全内存缓存 + 原子 `labels/{morph}_{ann}_preferences_v3.jsonl` 落盘 + 在线心跳与多标签页防重提示）+ [index.html](file:///d:/CursorRepos/PLUSD/annotator/index.html)（Access Code / Magic Link 登录门禁、Admin 链接分发、团队进度条、`Audit`/`Export`）+ [start_remote.ps1](file:///d:/CursorRepos/PLUSD/annotator/start_remote.ps1)（一键拉起本机服务与 `cloudflared` 公网 HTTPS 隧道，凭证持久化于 [access_tokens.json](file:///d:/CursorRepos/PLUSD/data/annotations/access_tokens.json)）；v3.0 队列位于 `data\annotations\v3_multi_embodiment\queues\`（[queue_manifest.json](file:///d:/CursorRepos/PLUSD/data/annotations/v3_multi_embodiment/queues/queue_manifest.json)）。

---

## 3. V-JEPA 2 部署、表征缓存与重渲染/可视化分析

### 3.1 环境与冻结编码器实测规格

- **运行环境**：`d:\CursorRepos\PLUSD\.venv_vjepa`（`Python 3.11.9`、`torch==2.6.0+cu124`、`torchvision==0.21.0+cu124`、`transformers==5.26.0`、`huggingface-hub==2.6.0`、`safetensors==0.8.0`、`accelerate==1.16.0`、`opencv-python-headless==5.1.0.95`、`av==18.1.1`、`tqdm==4.70.1`）。
- **硬件与验证**：`NVIDIA GeForce RTX 4090 Laptop GPU`（沙盒内 CUDA 直接可用）；本地模型 `d:\CursorRepos\PLUSD\models\vjepa2-vitl-fpc64-256`（`VJEPA2Config`），输入 `[1, 16, 3, 256, 256]` FP16 + SDPA，输出 `last_hidden_state = [1, 2048, 1024]`（重塑 `[8, 16, 16, 1024]`），零 NaN，单片段峰值显存 `685.77 MB`（[verify_vjepa2.json](file:///d:/CursorRepos/PLUSD/models/vjepa2-vitl-fpc64-256/verify_vjepa2.json)）。

### 3.2 已完成全量抽取资产（[VJEPA_INDEX_REPORT.md](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/VJEPA_INDEX_REPORT.md)）

- 共抽取 **`1,636`** 个片段（耗时 `1000.3s`），按 64 片段/片存为 `27` 个 `.pt` FP16 分片（**`6.391 GB`**）及 `.npz` 摘要（**`32.21 MB`**），全数通过 [verify_vjepa_index.py](file:///d:/CursorRepos/PLUSD/scripts/verify_vjepa_index.py) 校验：
  - `ExORL_quadruped`：`480` 片段（`train=300, reference=60, test=84, calib=36`），均值 `cp_score = 0.118094`，`smoothness = 0.929795`
  - `kine2go_perturbed`：`420` 片段（`train=240, reference=180`），均值 `cp_score = 0.062177`，`smoothness = 0.963258`
  - `100STYLE`（Dual-View）：`736` 片段（`train=404, reference=112, test=132, calib=88`），`steady (644)` 均值 `cp_score = 0.111877` vs `transitional (92)` `0.110256`（因全局 `16×16` 空间均值被静态背景稀释，正因如此必须保留完整 `[8, 16, 16, 1024]` 网格并配合掩码探针）。

### 3.3 表征重渲染 / 可视化诊断已获结果

- **时空 PCA 伪彩色视频**（[visualize_vjepa_pca.py](file:///d:/CursorRepos/PLUSD/scripts/visualize_vjepa_pca.py)，总览图 [vjepa_pca_overview.png](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/pca_vis/vjepa_pca_overview.png)）：
  - 在 4 类典型片段上，前 3 主成分分别解释 **`22.44%`**（`quad_exorl`）、**`25.64%`**（`quad_kine2go`）、**`24.80%`**（`hum_steady`）、**`24.91%`**（`hum_trans`）的方差；剩余 ~`75%` 方差位于高阶维中。
  - 视觉上清晰暴露两件事：① V-JEPA 2 将 Go2 躯干/摆腿与双视角人形的上下视角（上桃红/下黄绿）聚成截然不同的团块；② 前 3 主成分依然对墙面/地板网格编码了大量位置色块，印证了静态背景占据显著表征能量。
- **前景 vs 背景线性可分性探针**（4 片段实时探针）：
  - 最近质心线性分类准确率：前景 `73.4%–90.6%`，背景 `87.3%–97.1%`（**特征空间里认得出机器人与背景**）；
  - 但背景 token L2 范数（`98.1–103.5`）与帧间时序变化（`BG_tdist = 0.503–0.582`）与前景相当甚至更高，证明 **V-JEPA 2 在末层 ViT 全局注意力后会把背景 patch 当成上下文/光流参考槽使用，不会自动“静音”背景**。
- **后续可选表征重渲染深化（按需启用）**：
  - **路径 A（像素粗糙反演）**：冻结 V-JEPA 2，用现有 `[1636]` 对 `(tokens, MP4)` 训练轻量 3D 解码器，直观检验哪些高频细节被丢弃；
  - **路径 B（机器人版 Eigen-Motions）**：利用 [vjepa_clip_index.sqlite](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/vjepa_clip_index.sqlite) 中精确绑定的 `temporal_token_to_bvh_frames`，训练 `Latent → 3D 关节序列` 轻量解码头并复用双视角渲染器，把偏好向量/主成分方向直接渲染成连续 3D 骨架动画。

---

## 4. V-JEPA 2 Masked Cross-Attention + 背景不变性训练与消融结论

### 4.1 关键设计修正：从“靠偏好去背景”转向“两阶段前置解耦”

基于用户对“偏好信号不一定适合剥离背景（信息量仅 1 bit 且易学到背景光流捷径）”的判断，已完成架构修正并在 [run_bg_invariance_ablation.py](file:///d:/CursorRepos/PLUSD/scripts/run_bg_invariance_ablation.py) 中通过完整实验验证（[ablation_results.json](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/bg_ablation/ablation_results.json)，可视化图 [bg_ablation_visual.png](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/bg_ablation/bg_ablation_visual.png)）：
1. **保持完整上下文过 V-JEPA 2**：原视频不抠黑（保留地面接触与全局移动参考系）；
2. **读出层加前景掩码（Masked Cross-Attention）**：只从机器人本体 + 足底接触扩展区（占全图 `18.68%`）的 patch 读出，屏蔽远端纯背景；
3. **无标注背景随机化一致性正则（`BgInv`）**：同一物理动作在默认 `bg_A` 与随机网格/色调 `bg_B` 下过 V-JEPA 2，要求读出特征与打分一致，彻底清除通过 ViT 全局自注意力渗入前景 token 内部的背景信息。

### 4.2 消融实验实测结论（`64` train / `32` held-out test，零 `source_take` 重叠，3 种子均值）

| 训练机制 | 模型方案 | 同域 `bgA↔bgA` | 未见 OOD `bgC_ood` | **反背景陷阱 `swapped(B vs A)`** | `bgA↔bgC` 相关性 |
|---|---|---:|---:|---:|---:|
| **`R1`（干净同背景）** | `M1_GlobalMean_MLP` | `88.54%` | `87.37%` | `65.36%` | `0.7039` |
| `R1`（干净同背景） | `M2_Unmasked_CrossAttn` | `87.89%` | `84.77%` | `64.19%` | `0.6508` |
| `R1`（干净同背景） | `M3_Masked_CrossAttn` | `88.93%` | `83.72%` | `85.03%` | `0.7569` |
| **`R1`（干净同背景）** | **`M4_Masked_CrossAttn_BgInv`** | **`92.58%`** | **`89.45%`** | **`94.53%`** | **`0.7836`** |
| **`R2`（85% 背景作弊陷阱）** | `M1_GlobalMean_MLP` | `82.94%` | `84.24%` | `34.24%`（崩盘） | `0.7382` |
| `R2`（85% 背景作弊陷阱） | `M2_Unmasked_CrossAttn` | `82.03%` | `86.46%` | `39.58%`（崩盘） | `0.6600` |
| `R2`（85% 背景作弊陷阱） | `M3_Masked_CrossAttn` | `89.45%` | `79.56%` | `56.77%`（仍有泄露） | `0.6684` |
| **`R2`（85% 背景作弊陷阱）** | **`M4_Masked_CrossAttn_BgInv`** | **`92.71%`** | **`87.76%`** | **`94.40%`**（免疫！） | **`0.8675`** |

- **关键结论**：① 零样本前景掩码使 `motion_to_bg_snr` 从 `0.637` 翻倍至 `1.300`，跨背景 Top-1 检索率从 `9.38%` 升至 `22.92%`；② 只靠偏好数据训自由 Cross-Attention（`M2`）在 `bg_ablation_visual.png` 第 5 列可见整片背景变红作弊，`acc_swapped` 跌至 `39.58%`；③ 只加掩码不加背景一致性（`M3`）仍因 ViT 全局注意混叠在陷阱下掉到 `56.77%`；④ **只有 `M4`（Masked + BgInv）既把注意力精准锁定在双视角骨架上，又在训练完全未见的无网格 `bg_C_ood` 上维持 `87.76%–89.45%` 精度和 `94.40%` 抗陷阱表现**。

### 4.3 `M4-v2` 四项升级独立消融与“通用低维表征”验证（[run_m4_upgrades_ablation.py](file:///d:/CursorRepos/PLUSD/scripts/run_m4_upgrades_ablation.py) / [m4_upgrades_results.json](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/bg_ablation/m4_upgrades_results.json)）

在原有 96 片段基础上补充渲染 2 套广谱背景（`bg_B_wide_1` / `bg_B_wide_2` 含暗色/无网格/视角与肢体对比度微扰），并构建模拟第三方分割误差的含噪掩码 `noisy_masks`（±1 patch 平移 + 30% 前景丢弃），3 种子实测结果如下：

1. **Suite A — 偏好打分稳定性、抗背景漂移与抗分割噪声**：

| 方案（`1024→128` 瓶颈） | `R1` OOD `bgC` | `R1` 含噪掩码 `bgC` | `R1` 跨背景漂移 `Drift` | `R2` OOD `bgC` | `R2` 反背景 `Swap` | `R2` 跨背景相关性 |
|---|---:|---:|---:|---:|---:|---:|
| `V0_M4_Base`（基线） | `88.41%` | `79.30%` | `0.8813` | `88.02%` | `94.01%` | `0.9036` |
| `V1_U1_WideRand_Norm` | `89.19%` | `72.79%` | **`0.2789`**（`3.16×`↓） | `88.67%` | `88.41%` | `0.8915` |
| `V2_U2_Factorized_ST` | `87.50%` | `76.43%` | `0.9645` | `88.28%` | **`94.66%`** | `0.8618` |
| `V3_U3_SoftMask` | `88.93%` | **`81.51%`** | `0.7869` | `88.15%` | `94.40%` | `0.8239` |
| **`V4_M4v2_Combined`（`U1+U2+U3`）** | **`91.93%`** | `81.64%` | **`0.2459`** | **`92.97%`** | `93.36%` | `0.9057` |
| **`V5_M4v2_GeneralRep_InfoNCE`** | `90.89%` | **`83.33%`** | **`0.2191`** | `91.54%` | `87.11%` | **`0.9482`** |

2. **Suite B — 通用低维表征 $h \in \mathbb{R}^{128}$ 质量实测（`R1` 模型 vs 原始冻结 V-JEPA 2）**：

| 表征来源 | 跨背景检索 `A→C_ood` | 动作/背景 `SNR` | 有效秩 `EffRank` | 时序反转敏感度 `Δ_rev` | 未见方向线性探测 `OOD` |
|---|---:|---:|---:|---:|---:|
| `Raw_GlobalMean_1024`（原始全图） | `12.50%` | `0.664` | `3.83` | `0.0000` | `28.12%` |
| `Raw_FGMaskedMean_1024`（原始掩码） | `34.38%` | `1.357` | `3.16` | `0.0000` | `37.50%` |
| `V0–V3`（仅偏好训练均值区间） | `4.17%–15.62%` | `1.99–9.30` | `1.20–1.43` | `0.000–0.0028` | `26.04%–32.29%` |
| `V4_M4v2_Combined`（无 InfoNCE） | `9.38%`（**维度坍缩**） | `9.917` | `1.19`（**坍缩为 1D 分数轴**） | **`0.0920`** | `31.25%` |
| **`V5_M4v2_GeneralRep_InfoNCE`** | **`75.00%`**（`24/32`） | **`17.893`**（**`26.9×` vs Raw**） | **`3.90`**（反超原始） | `0.0296` | **`47.92%`** |

- **核心科学发现**：
  - **纯偏好训练会导致 1D 维度坍缩（`EffRank ≈ 1.19`）**：`V4` 虽然在偏好打分本身表现最佳（OOD `91.93%–92.97%`、漂移压低 `4×`），但它把相似分数的不同动作压在同一条 1D 曲线上，**不能直接充当通用低维状态表征**；
  - **加入无标签跨背景对比正则（`V5 + InfoNCE`）后完全解锁通用表征能力**：128 维表征的跨背景动作检索准确率暴涨至 **`75.00%`**、动作/背景 `SNR` 飙升至 **`17.893`**、有效秩回升至 **`3.90`**、未见暗色背景上的 4 向运动学方向线性分类准确率从 `28.12%` 提升至 **`47.92%`**（工程落地推荐在统一编码前端后分设独立偏好投影头与对比表征头，兼得 `V4` 的 `93.36%` 反捷径与 `V5` 的通用表征能力）。

### 4.4 下一阶段正式模型训练规格（`[PLANNED]`）

- **四足/已有视频前景掩码补全**：为 `ExORL_quadruped`（80 MP4）和 `kine2go_perturbed`（140 MP4）批处理生成 `[8, 16, 16]` 机器人软前景掩码（轻分割 / 颜色运动连通域 + 高斯软边缘，利用 `U3` 抗掩码噪声特性），对无法重渲染的第三方视频增设轻量域对抗头（GRL）。
- **正式偏好评审团（$E=5$ `M4-v2` Ensemble）**：采用已验证的 `M4-v2` 架构（`U1+U2+U3`，含可选 `InfoNCE` 双分支头）按 `source_take` bootstrap 训练 `5` 个集成成员（含随机先验 RPF），联合训练视频腐败边界 loss $\mathcal{L}_{\text{ood}}$，并用 `calib` split 执行 LOEO 校准得出阈值 $q_k^{\min}, \tau_k$。

---

## 5. 下阶段无监督技能发现（METRA 三通路偏好注入架构与进展）

以下设计依据 [proposalPLUSD_v4.md](file:///d:/CursorRepos/PLUSD/proposalPLUSD_v4.md) 第 8–9 章规范与本地官方仓库 `d:\CursorRepos\PLUSD\MERTA\METRA` 对齐：

### 5.1 三通路正交协同架构（Freeze-VJEPA + Cache-Once）

1. **通路 A — 探索策略层注入（主驱动力 + $\Delta_{\text{morph}}$ 免疫）**：
   - **偏好倾斜技能先验 $p_t(z \mid k)$**：利用近期自身片段滑动存档的**封顶分位排名** $\rho_{\text{rank}}^{\text{cap}}(B_i) \in [0, 1]$ 乘以技能新奇度 $(1 + \beta_{\text{nov}}\,\text{Novelty}_{\bar{h}}(B_i))$ 倾斜采样下回合技能向量 $z$（同时保留 $\varepsilon_{\text{exp}}$ 均匀探索）。冷启动全劣质时筛选前 `20%`“相对不丑苗子”，达标后排名并列第一、自动把主导权交还 `Novelty`。
   - **回合级自适应探索噪声 $\sigma_{\text{explore}}(z)$**：回合开始前按当前技能 $z$ 的邻域质量缺口 $\hat{d}_k^{\text{LCB}}(z)$ 设定动作噪声，差区域放大试错、稳区域降噪收敛。
   - **限时退火前沿重置（人形可选）**：基于满足零违约的近期前 `20%` 末端物理状态 $\mathcal{F}_{\text{good}}$ 分叉探索，并在训练前 `50%` 步数内线性退火至 `0`。
2. **通路 B — 偏好扭曲 METRA 度量几何（根除 Hacking 与往返刷分）**：
   - 保持势能差分内在奖励 $r_t^M = (\phi_m(s_{t+1}) - \phi_m(s_t))^\top z$，将质量缺口映射为 `metra_dual` 对偶损失中的 Lipschitz 上界 $w(B_j) = \epsilon_{\text{floor}} + (1 - \epsilon_{\text{floor}}) s_{\text{ok}}(B_j)$，将劣质与宏观 OOD 区域度量压扁至 $\epsilon_{\text{floor}}$。
3. **通路 C — Warmup 延迟的有界兜底奖励（温和风格刹车）**：
   - 组合策略奖励 $r_t^{\text{policy}} = \gamma_{\text{exp}} r_t^M - \kappa b_t(s_m) - \lambda_m \mathbf{1}\{t=e_j\} D_j$；在前 $N_{\text{warm}}$ 步强制 $\lambda_m = 0$ 防人形冷启动躺平，随后通过裁剪对偶更新 $\lambda_m \in [0, \lambda_{\max}]$ 提供轻量风格/质量刹车。
4. **三条防冲突铁律**：① **全量 Replay Buffer 均匀采样更新 SAC Critic**（禁止只喂高分片段）；② **整窗随机相位切片 $H=32$**（碎窗与提前摔倒分别做中性/吸收惩罚 $D_{\text{fall}}$ 结算）；③ **残差 PD 动作空间**（四足/人形标配基座站立姿态偏置）。

### 5.2 代码库就位情况
- **METRA 官方代码库**：`d:\CursorRepos\PLUSD\MERTA\METRA\` 已就位（包含 `envs/`、`iod/`、`garaged/`、`garagei/`、`dowel/`、`global_context.py` 等原始组件，当前均保持纯净未改动）。
- **参考对照目录**：`d:\CursorRepos\PLUSD\DISCO-DANCE\` 目前为空目录，待按需引入对照代码或实验结果时登记。

---

## 6. 全项目模块与文件位置总索引

### 6.1 核心设计与文档
| 用途 | 路径 | 状态 |
|---|---|---|
| **研究总控进程文档（本文件）** | [RESEARCH_PROGRESS.md](file:///d:/CursorRepos/PLUSD/RESEARCH_PROGRESS.md) | 持续维护 |
| 主研究提案 v4.0 / v3.0 | [proposalPLUSD_v4.md](file:///d:/CursorRepos/PLUSD/proposalPLUSD_v4.md) · [proposalPLUSD_v3.md](file:///d:/CursorRepos/PLUSD/proposalPLUSD_v3.md) | 定稿参考 |
| 数据集与偏好标注计划（v2 精简主力 / v1 归档） | [annotation_plan_v2_lean.md](file:///d:/CursorRepos/PLUSD/annotation_plan_v2_lean.md) · [dataset_and_annotation_plan.md](file:///d:/CursorRepos/PLUSD/dataset_and_annotation_plan.md) | v2 现行执行 |
| 四足 5 构型重构与 USD 基线对比规划 | [quadruped_multi_embodiment_plan.md](file:///d:/CursorRepos/PLUSD/quadruped_multi_embodiment_plan.md) | 新增规划 |
| 数据集整理汇总 / V-JEPA 索引报告 | [DATA_SUMMARY.md](file:///d:/CursorRepos/PLUSD/data/manifests/DATA_SUMMARY.md) · [VJEPA_INDEX_REPORT.md](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/VJEPA_INDEX_REPORT.md) | 已生成并核验 |

### 6.2 脚本模块 (`d:\CursorRepos\PLUSD\scripts\`)
| 脚本 | 核心职责 | 状态 |
|---|---|---|
| [download_datasets.py](file:///d:/CursorRepos/PLUSD/scripts/download_datasets.py) | 多源数据集与基准指纹下载、ZIP64 ExORL 精抽 | 已完成运行 |
| [organize_and_catalog.py](file:///d:/CursorRepos/PLUSD/scripts/organize_and_catalog.py) | NTFS 硬链接归档、take 切分、`g1` 隔离区创建、JSONL 清单生成 | 已完成运行 |
| [download_vjepa2.py](file:///d:/CursorRepos/PLUSD/scripts/download_vjepa2.py) | 拉取 `facebook/vjepa2-vitl-fpc64-256` 并执行 GPU FP16+SDPA 前向验证 | 已完成运行 |
| [render_100style_dualview.py](file:///d:/CursorRepos/PLUSD/scripts/render_100style_dualview.py) | 184 BVH 前向运动学求解 + 736 段 `256×256` 双视角 MP4 渲染 | 已完成运行 |
| [extract_vjepa2_features.py](file:///d:/CursorRepos/PLUSD/scripts/extract_vjepa2_features.py) | 批量 GPU 抽取 1,636 片段 V-JEPA 2 `[8,16,16,1024]` 网格与帧映射索引 | 已完成运行 |
| [vjepa_loader.py](file:///d:/CursorRepos/PLUSD/scripts/vjepa_loader.py) | `VJEPAClipStore` 随机读取表征、摘要、解码原视频帧及反查 BVH 帧号 | 稳定复用模块 |
| [verify_vjepa_index.py](file:///d:/CursorRepos/PLUSD/scripts/verify_vjepa_index.py) | 防泄露、分片一致性、零 NaN 与统计自检 | 校验工具 |
| [visualize_vjepa_pca.py](file:///d:/CursorRepos/PLUSD/scripts/visualize_vjepa_pca.py) | 时空 PCA 伪彩色三联对比 MP4 与 `4×6` 总览图渲染 | 已完成验证 |
| [run_bg_invariance_ablation.py](file:///d:/CursorRepos/PLUSD/scripts/run_bg_invariance_ablation.py) | 3 背景渲染 + 掩码抽取 + 2×2 偏好探针消融 + 注意力对比图 | 已完成验证 |
| [run_m4_upgrades_ablation.py](file:///d:/CursorRepos/PLUSD/scripts/run_m4_upgrades_ablation.py) | `M4` 四项改进（`U1/U2/U3/M4-v2`）+ `InfoNCE` 通用低维表征消融验证 | 已完成验证 |
| [render_m4_upgrades_figures.py](file:///d:/CursorRepos/PLUSD/scripts/render_m4_upgrades_figures.py) | 渲染广谱背景/掩码、时空注意力聚焦及表征几何 PCA 3 张对比图件 | 已完成渲染 |
| [demo_cross_robot_unified_video.py](file:///d:/CursorRepos/PLUSD/scripts/demo_cross_robot_unified_video.py) | 跨机器人（`Go2 ↔ DMC`）统一 `M4-v2` 逐帧偏好与共享流形视频渲染演示 | 已完成演示 |
| [build_annotation_queues_v2.py](file:///d:/CursorRepos/PLUSD/scripts/build_annotation_queues_v2.py) | （v2 归档）旧队列与四足切片构造脚本 | v2 已归档 |
| [build_multi_embodiment_dataset_v3.py](file:///d:/CursorRepos/PLUSD/scripts/build_multi_embodiment_dataset_v3.py) | MuJoCo 6 训机器人统一实体双视角渲染、H.264 编码与 `[8,16,16]` 软掩码生成 | 已完成 (`720` clips) |
| [extract_vjepa_and_queues_v3.py](file:///d:/CursorRepos/PLUSD/scripts/extract_vjepa_and_queues_v3.py) | v3 全量 V-JEPA 2 抽取、`vjepa_clip_index_v3.sqlite` 与零 Warmup 3 人队列生成 | 已完成 (`1000` clicks/人) |
| [server.py](file:///d:/CursorRepos/PLUSD/annotator/server.py) · [index.html](file:///d:/CursorRepos/PLUSD/annotator/index.html) | 极简 5 键 1v1 远程协同标注服务（HTTPS + Range 206 流 + Fleiss κ + v3 落盘） | 运行中 (`:8765` + Cloudflare HTTPS) |
| [prepare_quadruped_dataset_v3.py](file:///d:/CursorRepos/PLUSD/scripts/prepare_quadruped_dataset_v3.py) | 四足 v3 标注防泄露审计、Fleiss' κ 统计、共投导出与参考锚点生成 | 已完成 (`957` 对) |
| [train_quadruped_reward_v3.py](file:///d:/CursorRepos/PLUSD/scripts/train_quadruped_reward_v3.py) | 四足 `E=5 M4-v2` + RPF + GRL + 视频腐败 OOD 抽取 + 3 折 LOEO + 温度/球面校准 | 已完成训练与冻结 (`92.66%`) |
| [eval_heldout_quadrupeds_v3.py](file:///d:/CursorRepos/PLUSD/scripts/eval_heldout_quadrupeds_v3.py) | 留出靶机 `Unitree A1` & `ANYmal C`（`72` 段）渲染、V-JEPA 提取与零样本盲测 | Stage 1 已完成 (`85.53%`) |
| [run_metra_usd_comparison_v3.py](file:///d:/CursorRepos/PLUSD/scripts/run_metra_usd_comparison_v3.py) | 双靶机在线 MuJoCo 150-ep USD 对比（`Vanilla METRA` vs `Naive` vs `PLUSD-METRA`） | Stage 2 V1–V3 已完成 |
| [run_metra_usd_cloud_v4.py](file:///d:/CursorRepos/PLUSD/scripts/run_metra_usd_cloud_v4.py) | 云端 RTX 6000D 8 进程高吞吐 V4 对比（`200k` 步、谐波节律、线性 L2 METRA、批推理） | 云端 200k 双靶机已完成 |
| [run_metra_usd_cloud_v5.py](file:///d:/CursorRepos/PLUSD/scripts/run_metra_usd_cloud_v5.py) | 云端 V5 `250k` 步对比（`obs_normalizer`、`neg_only` 双极门控、EMA `lambda_eff`、`ALPHA_MIN=0.005`） | 云端 250k 双靶机已完成 |

### 6.3 模型、缓存、清单与代码库路径
- **专用 GPU Python 环境**：`d:\CursorRepos\PLUSD\.venv_vjepa\Scripts\python.exe`（含 `mujoco==4.1.0`）；云端 `RTX 6000D (84 GB)` 镜像 `/root/autodl-tmp/PLUSD`（`torch 2.8.0+cu128`, `MUJOCO_GL=egl`）
- **Menagerie 官方资产**：训练模型 `data\assets\mujoco_menagerie\`（6 训）；隔离靶机 `data\assets\held_out_menagerie\`（`anybotics_anymal_c` / `unitree_a1` / `unitree_g1`）
- **v3 多构型统一渲染与缓存（`3.2s @ 20 fps` + `32` 帧 V-JEPA）**：[v3_multi_embodiment_clips.jsonl](file:///d:/CursorRepos/PLUSD/data/manifests/v3_multi_embodiment_clips.jsonl)、[preview_6_robots.png](file:///d:/CursorRepos/PLUSD/data/renders/v3_multi_embodiment/preview_6_robots.png)、`data\renders\v3_multi_embodiment\masks_v3.npz`（`(720, 16, 16, 16)`）、`data\vjepa_cache_v3\`（[vjepa_clip_index_v3.sqlite](file:///d:/CursorRepos/PLUSD/data/vjepa_cache_v3/vjepa_clip_index_v3.sqlite)、`[16, 16, 16, 1024]` FP16 分片、[quadruped_vjepa_v3_index.jsonl](file:///d:/CursorRepos/PLUSD/data/vjepa_cache_v3/quadruped_vjepa_v3_index.jsonl)、[humanoid_vjepa_v3_index.jsonl](file:///d:/CursorRepos/PLUSD/data/vjepa_cache_v3/humanoid_vjepa_v3_index.jsonl)、`quadruped_ood_corruptions_v3.pt` `1.28 GB`）
- **四足导出数据集与冻结裁判模型（`v3`）**：
  - 审核与共投导出：`data\annotations\v3_multi_embodiment\exports\`（[quadruped_audit_report_v3.json](file:///d:/CursorRepos/PLUSD/data/annotations/v3_multi_embodiment/exports/quadruped_audit_report_v3.json)、[quadruped_merged_v3.jsonl](file:///d:/CursorRepos/PLUSD/data/annotations/v3_multi_embodiment/exports/quadruped_merged_v3.jsonl)、[quadruped_train_v3.jsonl](file:///d:/CursorRepos/PLUSD/data/annotations/v3_multi_embodiment/exports/quadruped_train_v3.jsonl)、[quadruped_calib_v3.jsonl](file:///d:/CursorRepos/PLUSD/data/annotations/v3_multi_embodiment/exports/quadruped_calib_v3.jsonl)、[quadruped_test_v3.jsonl](file:///d:/CursorRepos/PLUSD/data/annotations/v3_multi_embodiment/exports/quadruped_test_v3.jsonl)、[quadruped_reference_anchors_v3.json](file:///d:/CursorRepos/PLUSD/data/annotations/v3_multi_embodiment/exports/quadruped_reference_anchors_v3.json)）
  - 冻结裁判模型包：`data\models\quadruped_reward_v3\`（[quadruped_m4v2_ensemble_v3.pt](file:///d:/CursorRepos/PLUSD/data/models/quadruped_reward_v3/quadruped_m4v2_ensemble_v3.pt)、[training_metrics_v3.json](file:///d:/CursorRepos/PLUSD/data/models/quadruped_reward_v3/training_metrics_v3.json)、[quadruped_training_diagnostics_v3.png](file:///d:/CursorRepos/PLUSD/data/models/quadruped_reward_v3/quadruped_training_diagnostics_v3.png)）
  - **Stage 1 留出零样本盲测产物**：`data\eval_heldout_v3\`（[heldout_zeroshot_metrics_v3.json](file:///d:/CursorRepos/PLUSD/data/eval_heldout_v3/heldout_zeroshot_metrics_v3.json)、[preview_heldout_2_robots.png](file:///d:/CursorRepos/PLUSD/data/eval_heldout_v3/preview_heldout_2_robots.png)、[heldout_zeroshot_diagnostics_v3.png](file:///d:/CursorRepos/PLUSD/data/eval_heldout_v3/heldout_zeroshot_diagnostics_v3.png)）
  - **Stage 2 METRA 在线 USD 对比产物（V3 本地 & V4/V5 云端 `200k–250k`）**：
    - `Unitree A1` V1 基线：[usd_comparison_metrics.json](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/unitree_a1/20261207-025801-217387/usd_comparison_metrics.json)、[usd_comparison_curves.png](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/unitree_a1/20261207-025801-217387/usd_comparison_curves.png)、[rollout_comparison_grid.mp4](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/unitree_a1/20261207-025801-217387/rollout_comparison_grid.mp4)
    - `Unitree A1` V2 过惩罚诊断归档：[usd_comparison_metrics.json](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/unitree_a1/20261207-115247-056373/usd_comparison_metrics.json)、[usd_comparison_curves.png](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/unitree_a1/20261207-115247-056373/usd_comparison_curves.png)
    - `Unitree A1` V3 优化正式版（`18k` 步）：[usd_comparison_metrics.json](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/unitree_a1/20261207-141947-697823/usd_comparison_metrics.json)、[usd_comparison_curves.png](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/unitree_a1/20261207-141947-697823/usd_comparison_curves.png)、[rollout_comparison_grid.mp4](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/unitree_a1/20261207-141947-697823/rollout_comparison_grid.mp4)
    - `ANYbotics ANYmal C` V1 基线：[usd_comparison_metrics.json](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/anybotics_anymal_c/20261207-033526-479487/usd_comparison_metrics.json)、[usd_comparison_curves.png](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/anybotics_anymal_c/20261207-033526-479487/usd_comparison_curves.png)、[rollout_comparison_grid.mp4](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/anybotics_anymal_c/20261207-033526-479487/rollout_comparison_grid.mp4)
    - `ANYbotics ANYmal C` V3 优化正式版（`18k` 步）：[usd_comparison_metrics.json](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/anybotics_anymal_c/20261207-153543-155513/usd_comparison_metrics.json)、[usd_comparison_curves.png](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/anybotics_anymal_c/20261207-153543-155513/usd_comparison_curves.png)、[rollout_comparison_grid.mp4](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/anybotics_anymal_c/20261207-153543-155513/rollout_comparison_grid.mp4)
    - **`Unitree A1` V4 云端 `200k` 步正式版**：[usd_comparison_metrics.json](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v4/unitree_a1/20261208-111425-787345/usd_comparison_metrics.json)、[usd_comparison_curves.png](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v4/unitree_a1/20261208-111425-787345/usd_comparison_curves.png)、[rollout_comparison_grid.mp4](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v4/unitree_a1/20261208-111425-787345/rollout_comparison_grid.mp4)
    - **`ANYbotics ANYmal C` V4 云端 `200k` 步正式版**：[usd_comparison_metrics.json](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v4/anybotics_anymal_c/20261208-111425-781846/usd_comparison_metrics.json)、[usd_comparison_curves.png](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v4/anybotics_anymal_c/20261208-111425-781846/usd_comparison_curves.png)、[rollout_comparison_grid.mp4](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v4/anybotics_anymal_c/20261208-111425-781846/rollout_comparison_grid.mp4)
    - **`ANYbotics ANYmal C` V5 云端 `250k` 步正式版**：[usd_comparison_metrics.json](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v5/anybotics_anymal_c/20261208-150615-354131/usd_comparison_metrics.json)、[usd_comparison_curves.png](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v5/anybotics_anymal_c/20261208-150615-354131/usd_comparison_curves.png)、[rollout_comparison_grid.mp4](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v5/anybotics_anymal_c/20261208-150615-354131/rollout_comparison_grid.mp4)
    - **`Unitree A1` V5 云端 `250k` 步正式版**：[usd_comparison_metrics.json](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v5/unitree_a1/20261208-150615-349864/usd_comparison_metrics.json)、[usd_comparison_curves.png](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v5/unitree_a1/20261208-150615-349864/usd_comparison_curves.png)、[rollout_comparison_grid.mp4](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v5/unitree_a1/20261208-150615-349864/rollout_comparison_grid.mp4)
- **V-JEPA 2 本地模型**：`d:\CursorRepos\PLUSD\models\vjepa2-vitl-fpc64-256\`（校验：[verify_vjepa2.json](file:///d:/CursorRepos/PLUSD/models/vjepa2-vitl-fpc64-256/verify_vjepa2.json)）
- **数据清单目录**：`d:\CursorRepos\PLUSD\data\manifests\`（[quadruped_index.jsonl](file:///d:/CursorRepos/PLUSD/data/manifests/quadruped_index.jsonl)、[humanoid_index.jsonl](file:///d:/CursorRepos/PLUSD/data/manifests/humanoid_index.jsonl)、[humanoid_rendered_clips.jsonl](file:///d:/CursorRepos/PLUSD/data/manifests/humanoid_rendered_clips.jsonl)、[dataset_inventory.json](file:///d:/CursorRepos/PLUSD/data/manifests/dataset_inventory.json)）
- **V-JEPA 2 主缓存与索引**：`d:\CursorRepos\PLUSD\data\vjepa_cache\`
  - SQLite 主库：[vjepa_clip_index.sqlite](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/vjepa_clip_index.sqlite)
  - JSONL 索引：[quadruped_vjepa_index.jsonl](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/quadruped_vjepa_index.jsonl)、[humanoid_vjepa_index.jsonl](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/humanoid_vjepa_index.jsonl)
  - 完整 token 分片：`shards\quadruped\`（15 片）& `shards\humanoid\`（12 片），共 `6.391 GB`
  - 轻量摘要：`summaries\quadruped_summaries.npz`、`summaries\humanoid_summaries.npz`（`32.21 MB`）
  - PCA 演示输出：`pca_vis\`（[vjepa_pca_overview.png](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/pca_vis/vjepa_pca_overview.png) + 4 MP4 + [pca_vis_summary.json](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/pca_vis/pca_vis_summary.json)）
  - 去背景与架构消融输出：`bg_ablation\`（[ablation_results.json](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/bg_ablation/ablation_results.json)、[bg_ablation_visual.png](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/bg_ablation/bg_ablation_visual.png)、[m4_upgrades_results.json](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/bg_ablation/m4_upgrades_results.json)、[fig1_bg_variants_and_masks.png](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/bg_ablation/fig1_bg_variants_and_masks.png)、[fig2_attention_and_temporal_focus.png](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/bg_ablation/fig2_attention_and_temporal_focus.png)、[fig3_rep_geometry_and_ablation.png](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/bg_ablation/fig3_rep_geometry_and_ablation.png)、`ablation_tokens.pt` `1.21 GB`、`ablation_v2_tokens.pt`）
  - 跨机器人逐帧演示输出：`cross_robot_demo\`（[cross_robot_unified_good_pair.mp4](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/cross_robot_demo/cross_robot_unified_good_pair.mp4)、[cross_robot_unified_good_vs_flail.mp4](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/cross_robot_demo/cross_robot_unified_good_vs_flail.mp4)、[cross_robot_masks_check.png](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/cross_robot_demo/cross_robot_masks_check.png)、[cross_robot_demo_filmstrip.png](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/cross_robot_demo/cross_robot_demo_filmstrip.png)、[cross_robot_demo_metrics.json](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/cross_robot_demo/cross_robot_demo_metrics.json)）
- **标注队列与隔离目录结构**：
  - 当前 `v3` 独立工作区：`data\annotations\v3_multi_embodiment\`（[queue_manifest.json](file:///d:/CursorRepos/PLUSD/data/annotations/v3_multi_embodiment/queues/queue_manifest.json)、[clip_video_map.json](file:///d:/CursorRepos/PLUSD/data/annotations/v3_multi_embodiment/queues/clip_video_map.json)、6 份 `{quadruped,humanoid}_{ann_01..03}_queue.jsonl`、`labels/`、`exports/`）
  - 上一轮 `v2` 封存归档区：`data\annotations\archive_v2\`（`labels/` 保留 `ann_01=118` + `ann_02=395` 行实标；`queues/` 保留旧 `395` 队列与 `data\renders\annot_clips_256\quadruped\` 切片参照）
- **METRA 下游代码库**：`d:\CursorRepos\PLUSD\MERTA\METRA\`

---

## 7. 工程推进日志（Round-by-Round Log）& 下一轮任务队列

### 7.1 已完成回合记录

| 回合 | 日期 | 主要工作内容 | 关键产物与实测验证 |
|---|---|---|---|
| **Round 1** | 2026-12-04 | 提案整合与架构定稿（v3→v4）+ 数据集/标注方案设计 | [proposalPLUSD_v4.md](file:///d:/CursorRepos/PLUSD/proposalPLUSD_v4.md)（768 行，无格式缺漏）、[dataset_and_annotation_plan.md](file:///d:/CursorRepos/PLUSD/dataset_and_annotation_plan.md)（296 行） |
| **Round 2** | 2026-12-04 | 四足/人形全网数据集下载与双轴防泄露整理 | `592` 下载 `0` 错误；`437` 独立 take；`6` SHA-256 通过；`29` `g1` 隔离；[DATA_SUMMARY.md](file:///d:/CursorRepos/PLUSD/data/manifests/DATA_SUMMARY.md) |
| **Round 3** | 2026-12-04 | `.venv_vjepa` 环境配置、`V-JEPA 2` 下载与 `100STYLE` 双视角渲染 | RTX 4090 FP16+SDPA `[1,2048,1024]` 无 NaN（`685.77 MB`）；`184` BVH 渲染出 `736` MP4（`0` 跳过） |
| **Round 4** | 2026-12-04 | 全量 `1,636` 片段 V-JEPA 2 抽取、帧-token SQLite 索引与校验 | `27` `.pt` 分片（`6.391 GB`）+ `vjepa_clip_index.sqlite` + `VJEPAClipStore`；[verify_vjepa_index.py](file:///d:/CursorRepos/PLUSD/scripts/verify_vjepa_index.py) 全项通过 |
| **Round 5** | 2026-12-05 | 时空 PCA 伪彩视频演示 + 前景/背景线性探针诊断 | Top-3 PCA 占 `22.4%–25.6%`；前景/背景质心可分率 `73.4%–97.1%` 但背景范数未降；[vjepa_pca_overview.png](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/pca_vis/vjepa_pca_overview.png) |
| **Round 6** | 2026-12-05 | 前景掩码 Masked Cross-Attention + 背景不变性消融实验 | 零样本 SNR `0.637→1.300`；`R2` 陷阱下 `M4` 反背景精度 **`94.40%`**（vs `M2` `39.58%`），OOD **`87.76%`**；[ablation_results.json](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/bg_ablation/ablation_results.json) |
| **Round 7** | 2026-12-05 | 建立全局研究进程总控文档并确立每轮自动更新协议 | 本文件 [RESEARCH_PROGRESS.md](file:///d:/CursorRepos/PLUSD/RESEARCH_PROGRESS.md)（54 链接校验 `0` 缺失） |
| **Round 8** | 2026-12-05 | 完成 `M4` 四项升级（`U1–U3` + `M4-v2`）与通用低维表征（`InfoNCE`）消融 | `M4-v2` OOD `91.93%–92.97%`、漂移降 `4×`；`V5+InfoNCE` 检索 `75.0%`、SNR `17.89`；[m4_upgrades_results.json](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/bg_ablation/m4_upgrades_results.json) |
| **Round 9** | 2026-12-05 | 渲染 `M4-v2` 与 `InfoNCE` 机制视觉诊断图集（3 张成图并目视核验） | [fig1_bg_variants_and_masks.png](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/bg_ablation/fig1_bg_variants_and_masks.png)、[fig2_attention_and_temporal_focus.png](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/bg_ablation/fig2_attention_and_temporal_focus.png)、[fig3_rep_geometry_and_ablation.png](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/bg_ablation/fig3_rep_geometry_and_ablation.png) |
| **Round 10** | 2026-12-05 | 跨机器人（`Go2 ↔ DMC`）统一表征逐帧视频播放演示与域对齐验证 | 域分类精度 `100%→58.33%`，`DMC=100%` / `Go2=70.83%`；[cross_robot_unified_good_pair.mp4](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/cross_robot_demo/cross_robot_unified_good_pair.mp4)、[cross_robot_demo_filmstrip.png](file:///d:/CursorRepos/PLUSD/data/vjepa_cache/cross_robot_demo/cross_robot_demo_filmstrip.png) |
| **Round 11** | 2026-12-05 | 对齐两阶段优化目标重构极简 Solid 标注方案 v2.0（`~2.5–3.5h / 1,800 对`） | [annotation_plan_v2_lean.md](file:///d:/CursorRepos/PLUSD/annotation_plan_v2_lean.md)（2 阶段 + 5 键 `1v1` + 主动加密） |
| **Round 12** | 2026-12-05 | 搭建 3 人沙漏队列、701 四足 H.264 切片与精简英文 5 键 `1v1` 本地标注网页 | [server.py](file:///d:/CursorRepos/PLUSD/annotator/server.py) + [index.html](file:///d:/CursorRepos/PLUSD/annotator/index.html) 运行于 `http://127.0.0.1:8765`；端到端 `206 Range / Submit / Undo / Audit` 全通过 |
| **Round 12b** | 2026-12-05 | 升级为本机托管 + Cloudflare HTTPS 隧道的 3 人远程线上协同标注系统 | [start_remote.ps1](file:///d:/CursorRepos/PLUSD/annotator/start_remote.ps1) + [access_tokens.json](file:///d:/CursorRepos/PLUSD/data/annotations/access_tokens.json)；经公网 HTTPS 验证 `401/403` 隔离、`206 Range`、3 人并发提交/心跳/回退全通过 |
| **Round 12c** | 2026-12-05 | 暂停标注服务器与隧道，检索规划“3 源标注 + 2 留出 USD 验证” 5 狗构型方案 | 2 后台守护进程已停止；新增 [quadruped_multi_embodiment_plan.md](file:///d:/CursorRepos/PLUSD/quadruped_multi_embodiment_plan.md)（标注：`Go2 + Barkour vB + Spot`；验证 + USD 基线：`ANYmal C/D + Unitree A1`） |
| **Round 12d** | 2026-12-06 | 修订核心提案 `v4.1` 与标注方案 `v2.1`，完成多狗标注量统计学审计 | [proposalPLUSD_v4.md](file:///d:/CursorRepos/PLUSD/proposalPLUSD_v4.md) + [annotation_plan_v2_lean.md](file:///d:/CursorRepos/PLUSD/annotation_plan_v2_lean.md) 对齐 3 狗一致性训练与 USD 基线；Wilson CI 定量确定 v2.1 Sweet-Spot（`1,230` 净对 / `660` 点击/人） |
| **Round 12e** | 2026-12-06 | 定稿双形态“3 训练集 + 2 留出 USD Baseline 验证集”最终实验架构 | 剔除 `Spot / DMC蜘蛛` 与 `MoCapAct 木偶`；锁定四足 `Go2+Barkour vB+Go1 → ANYmal C/D+A1` 与人形 `H1+T1+Berkeley → G1+DMC Humanoid`，同步至 [proposalPLUSD_v4.md](file:///d:/CursorRepos/PLUSD/proposalPLUSD_v4.md) (`v4.2`)、[quadruped_multi_embodiment_plan.md](file:///d:/CursorRepos/PLUSD/quadruped_multi_embodiment_plan.md) (`v2.0`) 与 [annotation_plan_v2_lean.md](file:///d:/CursorRepos/PLUSD/annotation_plan_v2_lean.md) (`v2.2`) |
| **Round 13** | 2026-12-06 | 落地 `v3.0` 零 Warmup 标注体系、下载 6+3 Menagerie 模型并完成 720 统一双视角渲染 + V-JEPA 缓存 + 线上协同重开 | 安装 `mujoco==4.1.0`；[preview_6_robots.png](file:///d:/CursorRepos/PLUSD/data/renders/v3_multi_embodiment/preview_6_robots.png) 目视全通过；生成 `720` 段 H.264 视频与 `[720,8,16,16]` 软掩码 + `vjepa_cache_v3` + 3 人 `500+500=1,000` 点击队列（$\le 1.5\text{h}$）；Cloudflare HTTPS 全端到端验通 |
| **Round 13b** | 2026-12-06 | 物理隔离 `archive_v2/` 与 `v3_multi_embodiment/` 目录、加固 `server.py` 启动防串盘校验并重启公网 HTTPS 服务 | `archive_v2/labels/` 完整保留 `118+395` 条 `v2` 实标；`server.py` 强制校验 `version=="3.0"` 与 `/v3_multi_embodiment/` 路径并仅写 `v3_multi_embodiment/{labels,exports}`；新公网 HTTPS 隧道上线并通过 `401/403`、`206 Range`、双形态 `0/500`、3 人并发写入/撤回及目录零污染全验 |
| **Round 13c** | 2026-12-06 | 采用方案 B 升级全套标注视频至 `3.2s @ 20 fps`（64 帧）、`32` 帧 `10 Hz` V-JEPA 2 缓存及前端同步进度条/定格/`X` 变速 | [build_multi_embodiment_dataset_v3.py](file:///d:/CursorRepos/PLUSD/scripts/build_multi_embodiment_dataset_v3.py) 全量重渲染 720 段（[preview_6_robots.png](file:///d:/CursorRepos/PLUSD/data/renders/v3_multi_embodiment/preview_6_robots.png) 通过，掩码 `(720,16,16,16)`，Barkour 抬脚 `0.218m`）；[extract_vjepa_and_queues_v3.py](file:///d:/CursorRepos/PLUSD/scripts/extract_vjepa_and_queues_v3.py) 重抽 `[16,16,16,1024]` 无 NaN 分片并发布队列；[index.html](file:///d:/CursorRepos/PLUSD/annotator/index.html) 新增底部同步进度条、`350ms` 尾帧定格、`X` 倍速快捷键；保留原公网 HTTPS 隧道不停断完成解码 64 帧/`206 Range` 实测验收 |
| **Round 14a** | 2026-12-06 | 整理、审计并导出四足 `v3` 全量人工偏好数据集（3 人共 `1,500` 次点击完成） | [prepare_quadruped_dataset_v3.py](file:///d:/CursorRepos/PLUSD/scripts/prepare_quadruped_dataset_v3.py) 导出 [quadruped_merged_v3.jsonl](file:///d:/CursorRepos/PLUSD/data/annotations/v3_multi_embodiment/exports/quadruped_merged_v3.jsonl)（`750` train + `68` calib + `139` test = `957` 唯一对 + `18` 参考锚点），`test` 二选一一致率 `96.0%`、Fleiss' $\kappa=0.5764$、零 3-cycle 矛盾与零泄露；校验见 [quadruped_audit_report_v3.json](file:///d:/CursorRepos/PLUSD/data/annotations/v3_multi_embodiment/exports/quadruped_audit_report_v3.json) |
| **Round 15a** | 2026-12-07 | 训练并永久冻结四足 `E=5 M4-v2` 跨构型奖励集成模型、完成 3 折 LOEO 与视频域 OOD 校准 | [train_quadruped_reward_v3.py](file:///d:/CursorRepos/PLUSD/scripts/train_quadruped_reward_v3.py) 生成 `1.28 GB` 3 类视频域 OOD 缓存并采用预归一化 FP16 投影完成 GPU 训练；3 折 LOEO 零样本 **`88.24%` (`Go2`) / `92.31%` (`Barkour vB`) / `88.89%` (`Go1`)**；最终 `E=5` 在 `test` 集达 **`92.66%`**（3/3 全票 **`96.10%`**，`Steady 98.39%` / `Transitional 85.11%`），校准后 ECE `0.200→0.058`，3 类 OOD 检测 `-m_j` AUROC **`1.000`** / RPF `std_e` AUROC **`0.870`**；固化至 [quadruped_m4v2_ensemble_v3.pt](file:///d:/CursorRepos/PLUSD/data/models/quadruped_reward_v3/quadruped_m4v2_ensemble_v3.pt) 与 [quadruped_training_diagnostics_v3.png](file:///d:/CursorRepos/PLUSD/data/models/quadruped_reward_v3/quadruped_training_diagnostics_v3.png) |
| **Round 15b** | 2026-12-07 | 完成双留出靶机 `Unitree A1 / ANYbotics ANYmal C` 严格 Zero-Shot 盲测（Stage 1） | [eval_heldout_quadrupeds_v3.py](file:///d:/CursorRepos/PLUSD/scripts/eval_heldout_quadrupeds_v3.py) 对隔离靶机渲染 72 段（`2×36`，Clean / Perturbed / Collapse 各 12）并零样本评估冻结 `M4-v2`：`m_j` 总体 `864` 对达 **`85.53%`**（Spearman `0.7317`，`Clean vs Collapse` **`94.10%`**，AUROC **`0.9462`**）；其中 `Unitree A1` `85.19%`（Steady **`94.44%`** / `Clean vs Collapse` `90.28%`）、`ANYmal C` **`85.88%`**（Steady `93.52%` / `Clean vs Collapse` **`97.92%`**）；同步实证 `ANYmal C` 干净轨迹存在 $\Delta_{\text{morph}}$ 偏移（`D_j=0.0287` vs A1 `0.0066` / Source `0.0019`），导致绝对 `-D_j` 排序跌至 `53.07%`（`ANYmal C` `48.26%`），而相对偏好 `m_j`（`85.53%`）与 `U_mean`（`82.99%`）保持稳健；产物见 [heldout_zeroshot_metrics_v3.json](file:///d:/CursorRepos/PLUSD/data/eval_heldout_v3/heldout_zeroshot_metrics_v3.json) 与 [heldout_zeroshot_diagnostics_v3.png](file:///d:/CursorRepos/PLUSD/data/eval_heldout_v3/heldout_zeroshot_diagnostics_v3.png) |
| **Round 16a** | 2026-12-07 | 排查并修复残差 PD 高频翻倒后，完成 `Unitree A1` 与 `ANYmal C` 150-ep 在线 MuJoCo METRA 三方法 USD 对比（Stage 2） | [run_metra_usd_comparison_v3.py](file:///d:/CursorRepos/PLUSD/scripts/run_metra_usd_comparison_v3.py) 引入低通残差 PD（`scale=0.40, lp=0.40`）、限幅 `log_std ∈ [-2.3, -1.05]` 与平面 `(x,y)` `l2` 距离后达成物理稳态存活；① **`Unitree A1`**（[usd_comparison_metrics.json](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/unitree_a1/20261207-025801-217387/usd_comparison_metrics.json)）：`Vanilla METRA` 与 `METRA + Naive` 终期 16 技能全数倾倒（`fall_rate=1.0000`, `upright=0.0000`, `m_j=-1.5000`, `disp=0.2732m / 0.3214m`），而 `PLUSD-METRA` 通过 `archive_windows=127` + `lambda_m→0.5` 将终期倾倒率降至 **`0.5625`**（**`7/16` 直立技能**，`m_j=-1.0424`, `disp=0.2116m`）；② **`ANYbotics ANYmal C`**（[usd_comparison_metrics.json](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/anybotics_anymal_c/20261207-033526-479487/usd_comparison_metrics.json)）：`PLUSD-METRA` 取得三法中最高直立率 **`0.1875`**（`3/16` vs 双基线 `0.1250`）、最低倾倒率 **`0.8125`**（vs `0.8750`）与最高 `m_j=-1.2247`（vs `-1.2594 / -1.3205`）；线上标注 `:8765` 与 Cloudflare 隧道全程不断线运行 |
| **Round 16b** | 2026-12-07 | 围绕“奖励设计 + 探索策略”迭代优化并完成双靶机 V1→V2→V3 对比消融（`Unitree A1` & `ANYmal C` 各 150 ep） | 先经 V2 诊断（[20261207-115247-056373](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/unitree_a1/20261207-115247-056373/usd_comparison_metrics.json)）暴露 `m_target=p85(+0.072)` 与 `r_m=10` 过惩罚直立运动（`fall_rate=0` 但 `disp=0.0277m` 冻结）；随后升级 V3（`INTRINSIC_REWARD_SCALE=25.0`, `ALM_RHO=2.0`, `PRETANH_REG=1e-3`, `PHYS_COST_WEIGHT=0.20`, 固定安全退化阈值 `UPRIGHT_DEGRADE_MARGIN=-0.50`, 选择性密集 `step_D` + `FALL_PENALTY_MULT=5.0`, A1 16 扇区暖启/位移联合先验 + A2 `AR-1` 相关探索噪声 + A3 退火安全前沿重置）：① **`Unitree A1` V3**（[20261207-141947-697823](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/unitree_a1/20261207-141947-697823/usd_comparison_metrics.json)）：`PLUSD` 倾倒率由 V1 `56.25%` 降至 **`18.75%`**（`13/16` 直立多向行走，vs `Vanilla 56.25%` / `Naive 75.00%`），训练期跌倒从 `93→17`（均值步数 `117.47`），`m_j=-0.5991`、`disp=0.1389m`；② **`ANYmal C` V3**（[20261207-153543-155513](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v3/anybotics_anymal_c/20261207-153543-155513/usd_comparison_metrics.json)）：`PLUSD` 倾倒率由 V1 `81.25%` 骤降至 **`6.25%`**（**`15/16` 直立行走**，vs 双基线 `37.50%`），训练期跌倒由 `72→5`（均值步数 `125.89`），`m_j=-0.4633`（双基线 `-0.7547 / -0.6106`）、`disp=0.2423m` |
| **Round 17a** | 2026-12-08 | 上云部署至 `NVIDIA RTX 6000D (84 GB)`，落地 8 进程高吞吐 V4 并跑通双靶机 `200,000` 步并发对比（突破米级连续步态） | 新建 [run_metra_usd_cloud_v4.py](file:///d:/CursorRepos/PLUSD/scripts/run_metra_usd_cloud_v4.py)（4 维谐波节律+`prev-prev2` 破不动点、`ACTION_SCALE=0.55 / LP=0.60`、`256×256` MLP、线性 L2 `cst_dist*10`、`TARGET_ENTROPY=-4.0`、8 worker 并行 + 批推理 V-JEPA 2）并在云端验证 `MUJOCO_GL=egl` + `V-JEPA2 batch=8` 仅 `1.286s`；并发跑满双靶机 `200k` 步后回传：① **`ANYmal C` V4**（[20261208-111425-781846](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v4/anybotics_anymal_c/20261208-111425-781846/usd_comparison_metrics.json)）：`Vanilla 3.4105 m` (`fall=68.75%, cells=180, 635.9 sps`) / `Naive 3.8700 m` (`fall=50.0%, cells=183`) / **`PLUSD 2.5659 m`**（`t20=0.565→t128=2.563`, 直立均值 `3.0428 m` / 最高 **`6.032 m`**, `cells=112`, `fall=56.25%`, `150k` 时 `fall=25.0%`）；② **`Unitree A1` V4**（[20261208-111425-787345](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v4/unitree_a1/20261208-111425-787345/usd_comparison_metrics.json)）：`Vanilla 2.8960 m` (`fall=37.50%, cells=148, 522.3 sps`) / `Naive 7.7411 m` (`fall=0.0%, m_j=-0.1112, cells=358`) / **`PLUSD 0.4703 m`**（`fall=31.25%, 11/16 直立, upright_mean=0.5221 m, 最高 1.135 m`，暴露 `alpha=0.0003` 与 `dual=0.967` 过早收敛限制）；重启后保持本地标注服务（`:8765` + 新 Cloudflare HTTPS）持续在线 |
| **Round 17b** | 2026-12-08 | 审计外部项目 `1952A-Final-Project`、落地 V5 并完成云端 `250k` 步双靶机对比（`Naive` 与 `PLUSD` 双双大幅反超 `Vanilla`） | 核实参考库 DMC 蜘蛛片不混入三狗零泄露裁判（仅借鉴 RL 耦合机制）并落地 [run_metra_usd_cloud_v5.py](file:///d:/CursorRepos/PLUSD/scripts/run_metra_usd_cloud_v5.py)（32 条无标签 rollout `obs_normalizer`、`neg_only` 双极倾倒门控 `s_vis`、EMA 量纲自适应 `lambda_eff` (`rho=0.25/0.30`)、`ALPHA_MIN=0.005` 及 `final_half_upright` / `endpoint_spread_m` 指标），通过本地语法/单测与云端 `--smoke-test`；`250k` 全量结果：① **`ANYmal C` V5**（[20261208-150615-354131](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v5/anybotics_anymal_c/20261208-150615-354131/usd_comparison_metrics.json)、[曲线图](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v5/anybotics_anymal_c/20261208-150615-354131/usd_comparison_curves.png)、[视频网格](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v5/anybotics_anymal_c/20261208-150615-354131/rollout_comparison_grid.mp4)）：**`PLUSD-METRA` 综合第一**（`disp=1.5351 m`, **`upright_disp=1.5010 m` = Vanilla 5.76 倍**, `final_half_up=0.9375`, `spread=2.0593 m`, `fall_rate=0.0625`, `cells=77`, 最高 `[3.196, 3.685, 4.095] m`），`METRA + Naive` 亦显著反超 `Vanilla`（`upright_disp=1.2131 m`, `fall_rate=0.0625`, `cells=74`），而 `Vanilla METRA` `fall_rate=0.9375`（`upright_disp=0.2607 m`, `cells=42`）；② **`Unitree A1` V5**（[20261208-150615-349864](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v5/unitree_a1/20261208-150615-349864/usd_comparison_metrics.json)、[曲线图](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v5/unitree_a1/20261208-150615-349864/usd_comparison_curves.png)、[视频网格](file:///d:/CursorRepos/PLUSD/data/usd_experiments_v5/unitree_a1/20261208-150615-349864/rollout_comparison_grid.mp4)）：**`METRA + Naive` 零倾倒第一**（`disp=1.7773 m`, **`upright_disp=1.7773 m` = Vanilla 6.25 倍**, `final_half_up=1.0000`, `spread=2.5298 m`, `fall_rate=0.0000`, `cells=79`, 最高 `[3.141, 3.537, 4.496] m`），**`PLUSD-METRA` 同样全程零倾倒并 3.33 倍反超 `Vanilla`**（`upright_disp=0.9481 m`, `final_half_up=1.0000`, `spread=1.2855 m`, `fall_rate=0.0000`, 最高 `3.229 m`），而 `Vanilla METRA` `fall_rate=0.8750`（`upright_disp=0.2843 m`）；本地标注与 Cloudflare 隧道持续在线 |

### 7.2 接下来工程队列（Pending Roadmap）

1. **Round 14b — 完成人形剩余标注（`humanoid_ann_02/03`）**：`ann_01` 已标完 `500` 对，线上 HTTPS 服务与隧道持续在线接收 `ann_02/03` 剩余标注并准备人形审计导出。
2. **Round 15c — 人形 `E=5 M4-v2` 训练与 `Unitree G1 / DMC Humanoid` Zero-Shot 盲测**：在人形标注集齐后复刻 `M4-v2` 训练与校准，并冻结评测 `Unitree G1` / `DMC Humanoid`。
3. **Round 17c — 多种子消融、A1 `PLUSD` 技能多样性优化与人形云端完整 USD 基线对比**：在 RTX 6000D 上开展多种子显著性验证并细调 `A1` 下 `PLUSD` 门控与目标熵（消除 8/16 低位移保直立技能、对齐 `Naive` 全方位跑动）；待人形裁判就绪后于同套云端平台跑通 `Unitree G1 / DMC Humanoid` 与全部 USD 基线（`METRA / LSD / CSD / OMoE / BFM-Zero / DoDont` 及 **RQ3**）。
