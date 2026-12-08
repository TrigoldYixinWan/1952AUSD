# 四足与人形机器人数据集构建、Steady/Transitional 划分与偏好标注实验计划

**配套方案：** [proposalPLUSD_v4.md](file:///d:/CursorRepos/PLUSD/proposalPLUSD_v4.md)  
**适用范围：** 四足机器人家族（DMC Quadruped / Unitree Go2, A1 $\to$ Go1, Barkour, Spot）与人形机器人家族（DMC Humanoid / Unitree H1, H1_2, CMU $\to$ G1, Booster T1）  
**版本日期：** 2026-12-04  
**核心原则：** 严格零目标泄漏（Zero Target Leakage）、去任务化全向 USD 广度、Steady vs. Transitional 二元动态机制、图连通标尺锚定、一次性离线冻结。

---

## 1. 总体设计目标与五条不可违背铁律

本计划专门解决跨本体无监督技能发现（USD）前哨战的两大核心难题：**如何在不接触目标硬件、不偷看目标表现的前提下，为四足和人形分别构建高质量多态离线数据源？又如何在有限人工预算（每类形体 800–1,000 次对比决策）内，既准确区分 `Steady（稳态技能）` 与 `Transitional（过渡期）`，又不把探索空间窄化成单向直线走路？**

执行全程必须严格遵守以下五条铁律：

1. **双轴零泄漏铁律（Take 轴 + 本体轴隔离）：** 先按原始动作序列 `source_take`（例如同一段 `walk1_subject1` 或 `100STYLE` 同名动作）切分 `train / reference / calibration / test`，**再**做重定向、切片与渲染；任何留出测试本体（Go1、Barkour、Spot、G1、Booster T1）的轨迹或视频绝不进入离线训练、特征归一化或支持半径校准。
2. **去任务化 360° 全向探索广度铁律：** 标注问的是“**不限前进/后退/侧移/转向，动作质感是否符合要求**”，绝不问“哪段跑得更快更直”。严禁只拿直线行走片段建池，必须均匀覆盖全向运动与多样速度，并在跨招式同样优秀的片段间刻意标注 `平局（Tie = 0.5）` 以拉平合格流形。
3. **二元动力学机制防作弊铁律（Steady vs. Transitional）：** 承认过渡期允许短暂不对称与借势倾角，但严禁把“持续无目的乱晃”标成合格过渡——`Transitional` 语境下必须明确奖励**果断、动量平滑且迅速收束至稳态**的动作。
4. **比较图全局单连通铁律（Graph Connectivity）：** 每个 `(style, regime)` 语境下的所有比较对必须在同一本体内部、不同运动桶之间以及不同源本体之间保持**单一连通分量**（以 `networkx.is_connected(G)` 代码硬校验），彻底消除 Bradley-Terry 模型的局部孤岛偏移漂移。
5. **一次性冻结与指纹可审计铁律：** 所有片段清单、人类标注、参考锚点集 $\mathcal{A}_k$、支持库 $\mathcal{H}_{\text{src},k}$ 及离线权重全部生成 SHA-256 哈希并永久冻结；后续在线目标 RL 发现无论跑出什么行为，**零回流修改**。

---

## 2. 两类形体的数据集详细设定

### 2.1 四足机器人家族数据集设定（Track Q1 & Q2）

四足家族采用双轨源池结构：轨道 Q1 服务于经典 DMC 动力学压力消融（Stage 1A），轨道 Q2 服务于真实四足跨机型迁移（Stage 1B）。

| 角色划分 | 数据来源与子集选择 | 实测体量与格式 | 许可条款 | 关键处理与阶段属性 |
|---|---|---|---|---|
| **Q1 源池（全光谱多质量）** | **`ExORL quadruped`**（`random` + `icm` + `diayn` + `proto` 四算法子集） | 每算法 ~7.87 GB（合 ~31.5 GB，起步先拉 `random` + `proto` ~15.7 GB）；NPZ + 1% MP4 | MIT / Apache 2.0（S3 仅引用下载） | **天然 USD 全向探索池**（含旋转、侧行、倒伏、协调推进）；注意 NPZ 与 MP4 存在 1 位编号偏移，缺视频的 NPZ 统一用 DMC 重放渲染 |
| **Q2 源池（正例 + 扰动次优）** | **`MIMUW-Robotics/kine2go`**（精选 12–15 个代表性 clip 目录，覆盖 trot/canter/turn/动物步态） | 全量 31.4 GB；精选子集 **~8–10 GB**（含 `motion.npy`、`traj.pkl`、`.mp4`、20 路扰动） | `multi-license-see-card`（仅发下载脚本） | 源本体为 **Unitree Go2 (12-DoF)**；自带“干净参考 vs. 20 路扰动失稳”天然对照 |
| **Q2 源池（标准周期参考）** | **`LocoMuJoCo v0.4.1`**（A1）+ **`AMP_for_hardware`**（`trot0 / pace1 / hopturn`） | 147 MB + <1 MB | CC BY-ND 4.0 / BSD 3-Clause | 源本体为 **Unitree A1**；`AMP` 全部标记为 `steady_only`（绝不混入过渡标签） |
| **Q2 源池（减速停止补充）** | **`go2_object_approach_v1`**（可选） | 轻量 Parquet + 视频 | HF 公开数据卡 | 补充 Go2 真实接近减速停止过渡片段 |
| **Q2 源池（360° 全向探索补洞）** | **源端 Go2 一次性离线探索采录**（仅在 Go2 上跑 1 次 20 分钟原版无偏好探索 + 随机扰动） | 本地生成 ~1–2 GB（冻结前一次性完成） | 自生成研究资产 | 专门补齐 `kine2go` 较缺的**原地转向、倒走、侧移、半摔救回**；**严格仅限源本体 Go2** |
| **Q1 留出测试靶机** | `CEURL / DMC Quadruped` 6 组未见动力学配置 | 在线仿真生成（**0 样本进入偏好训练**） | MIT | 名义留出、长腿、重躯干、重末端、低扭矩（50%–65%）、左右不对称负载 |
| **Q2 留出测试靶机** | `MuJoCo Playground` 内置 **Unitree Go1、Google Barkour、Boston Dynamics Spot** + Go2 硬件受限变体 | 在线仿真生成（**0 样本进入偏好训练**） | Apache 2.0 | 验证完全未见真机拓扑与硬件缺陷的跨本体特化 |

---

### 2.2 人形机器人家族数据集设定（Track H1 & H2）

人形家族在源端整合“丰富风格 mocap + 物理仿真多质量池 + 全向导航探索”，同时严格封锁 G1 数据进入训练：

| 角色划分 | 数据来源与子集选择 | 实测体量与格式 | 许可条款 | 关键处理与阶段属性 |
|---|---|---|---|---|
| **H2 风格与过渡主池（核心）** | **`100STYLE`**（精选 **9–12 种代表风格**，均匀覆盖 `Smooth` 类如 `Graceful/Duck/Balance`、`Agile` 类如 `Energetic/Strut/Roadrunner`、`Cautious` 类如 `Old/Limp/Sneak/Tiptoe`） | 全量 **1.4 GB 压缩**（解压 3.2 GB），60 fps BVH | **CC-BY-4.0**（极干净） | **必须全方向提取**：保留每种风格的 `FW / BW / SW / FR / BR / SR / ID`（稳态）与 **`TR1/TR2/TR3`（官方过渡）**；用 `Frame_Cuts.csv` 裁去 T-pose；仅经 `GMR` **离线重定向到源本体 Unitree H1** |
| **H2 连续高质量对照池** | **`Unitree LAFAN1 Retargeting`**（**仅读取 `h1/` 与 `h1_2/` 目录**） | 单条 ~2–3 MB CSV（30 fps） | 代码 MIT / 动作 CC BY-NC-ND 4.0 | **严格禁用 `g1/` 目录**；按原始 `walk/run/dance` take 切分防泄漏 |
| **H2 物理仿真多质量池** | **`MoCapAct`**（**只拉 `sample/small.tar.gz`**；含 CMU Humanoid 物理回放与噪声 rollout） | **2.88 GB**（避免拉 657 GB 全量） | 代码 MIT / 数据 **CDLA-Permissive-2.0** | 填补 mocap 缺乏物理动力学失败态与次优抖动步态的空白 |
| **H2 全向导航探索池** | **`OGBench humanoidmaze`** + 源端 H1 一次性离线采样（早/中/晚 checkpoint + 噪声） | **102 MB – 2.0 GB** | MIT / 开源镜像 | 补足连续自由转向、停走、避障过渡与欠拟合负例 |
| **过渡边界金标准校验（仅审计）** | **`BABEL` + AMASS**（可选，若已有 AMASS 许可） | 标签极轻量 | 非商用科研条款 | 仅用于 **Exp A1** 验证自动过渡切分指标的准确率，不强制作为主训练依赖 |
| **人形留出测试靶机** | 阶梯一：`DMC Humanoid`；阶梯二：Playground **`Unitree G1`、`Booster T1`** + G1 扭矩/负载变体（另用 `openhe/g1-retargeted` 与 `LAFAN1 g1/` 作独立外部参照评估） | 在线仿真生成（**0 样本进入偏好训练**） | Apache 2.0 | 测试跨本体 H1 $\to$ G1 / T1 风格反转与硬件特化 |

---

### 2.3 统一渲染、无量纲切片与视频域腐败规范

为消除“模型靠地板材质、背景颜色或机器人大小猜出数据集来源”的隐蔽泄漏，**所有用于人类标注与 V-JEPA 2 评估的视频，无论源自 BVH、NPZ 还是 H1 CSV，必须全部放入同一个物理渲染模板重新渲染**：

1. **视觉去偏差统一模板：** 统一中性浅灰哑光网格地面 + 统一柔和漫射光照 + 机器人统一质感渲染；**严禁出现不同数据源的原生背景色差异**。
2. **无量纲 Froude 时钟切片：**
   - 按目标特征尺度 $L$（腿长）计算无量纲决策步长 $\Delta\tilde t = 0.1$，整窗长度 $H = 32$ 步（$\tilde H = 3.2$，对应实际物理时长约 1.1–1.8 秒，覆盖 1.5–2 个完整步态周期或 1 次完整过渡事件）。
   - 从整窗中按等无量纲间隔抽取 **16 帧** 送入冻结 V-JEPA 2（或渲染成 20 fps 流畅播放给人类查看）。
3. **拼缝对齐双视角 $256\times 256$：**
   - 相机严格绑定机器人根质心平移，**且绕偏航角跟随机器人的局部朝向（或随机固定相对偏移角）**，保证向前、向后、向侧移在视角上对称；
   - 上半幅 `[0:128, 0:256]` 渲染**正侧视**（展示步幅、躯干倾角、膝踝屈伸与腾空高度）；
   - 下半幅 `[128:256, 0:256]` 渲染**斜后 $45^\circ$ 视**（展示左右对称性、横向摆动、内八外八与双侧脚掌接触）；
   - 行边界 `128` 严格对齐 `V-JEPA 2 ViT-L` 的 $16\times 16$ Patch 边界，**零跨视角混叠 Patch**。
4. **程序化视频域腐败池（`is_corrupt = true`，零人类标注成本）：**
   从 `split == "train"` 的正常双视角 16 帧片段中，纯代码合成三类典型 RL 作弊腐败样本（占训练池额外 25% 暴露样本）：
   - `corrupt_jitter`：在中间 12 帧里每隔 2 帧注入局部倒序往返重复，模拟高频抽搐抖腿；
   - `corrupt_moonwalk`：锁定机器人主体像素（保持静止帧），仅按匀速平移背景网格裁剪框，模拟“不迈腿原地滑步”；
   - `corrupt_tilt_collapse`：随时间逐步叠加 $> 30^\circ$ 异常滚转角与纵向压扁，模拟歪斜坍塌。
   同时保留部分基于源端状态空间重放的物理加噪片段（如关节抖动重放），增强真实感。

---

## 3. `Steady` vs. `Transitional` 自动预筛指标与半自动划分流水线

对全量无标签源窗口，绝不全部依赖人工肉眼看一遍来切分 `Steady` 和 `Transitional`，而是采用 **“显式源标签直读 + 5 指标量化打分初筛 + 仅灰色地带人工确认”** 的半自动流水线。

### 3.1 五大定量划分指标与初始阈值

对任意长度为 $H=32$ 步（16 采样帧）的源窗口 $B$，计算如下 5 个物理与表征指标：

1. **指标 1：归一化自相关周期性 $\text{Periodicity}(B) \in [-1, 1]$（核心稳态判据）**
   取根坐标系下各足端/末端相对位置序列 $\tilde p_{\text{limbs}}(t)$，搜索无量纲步态周期滞后 $\tau \in [0.4, 1.6]$（对应 4–16 步）：
   $$\text{Periodicity}(B) = \max_{\tau} \frac{\sum_t \langle \tilde p_{\text{limbs}}(t) - \bar p,\; \tilde p_{\text{limbs}}(t+\tau) - \bar p \rangle}{\sum_t \|\tilde p_{\text{limbs}}(t) - \bar p\|_2^2 + \varepsilon}.$$
   - 阈值参考：$> 0.70$ 强倾向 `Steady`；$< 0.50$ 强倾向 `Transitional`（注：静止怠速 `ID` 若总位移 $\approx 0$ 且速度平稳，单独按怠速归入 `Steady` 候选或剔除出主动移动池）。

2. **指标 2：速度与偏航非平稳度（区分“匀速转弯”与“突然切向”）**
   将窗口均分为前半窗 $B_1$ 与后半窗 $B_2$，计算：
   $$\Delta\tilde v(B) = \big\|\bar{\tilde v}_{B_2} - \bar{\tilde v}_{B_1}\big\|_2, \qquad \text{CV}_v(B) = \frac{\text{std}_{t\in B}(\|\tilde v_t\|_2)}{\text{mean}_{t\in B}(\|\tilde v_t\|_2) + \varepsilon}, \qquad S_\omega(B) = \text{std}_{t\in B}(\tilde\omega_{\text{yaw}, t}).$$
   - **核心设计：** 使用偏航角速度的**标准差 $S_\omega$** 而非绝对均值 $|\tilde\omega_{\text{yaw}}|$！因此**匀速画圆转弯**（$S_\omega$ 极小、周期性高）被正确归为 **`Steady`**，而**急转切向/起步加速/急刹**（$\Delta\tilde v$ 或 $S_\omega$ 高）才被归为 **`Transitional`**。

3. **指标 3：足端接触占空比与步频漂移 $\Delta\text{Contact}(B)$**
   比较前后半窗的支撑相占空比（Duty Factor）与估计步频：
   $$\Delta\text{Contact}(B) = \big|\text{DF}_{B_2} - \text{DF}_{B_1}\big| + \frac{|\tilde f_{B_2} - \tilde f_{B_1}|}{\tilde f_{B_1} + \tilde f_{B_2} + \varepsilon}.$$
   起步、急停与跨步态切换（如 walk $\to$ run）时，占空比与步频会发生显著跳变。

4. **指标 4：躯干重力投影瞬态冲量 $I_{\text{posture}}(B)$**
   度量窗口内的动态借势与失稳救回幅度：
   $$I_{\text{posture}}(B) = \max_{t \in B} \|\dot g_{\text{local}}(t)\|_2 + \big\|\bar g_{\text{local}, B_2} - \bar g_{\text{local}, B_1}\big\|_2.$$

5. **指标 5：纯视频 V-JEPA 2 半窗变点得分 $\text{ChangePoint}_{\text{JEPA}}(B)$**
   直接利用冻结 `V-JEPA 2` 输出的 8 个时间片网格 $Z_{1:8}$，计算前半窗与后半窗时空表征的余弦距离：
   $$\text{ChangePoint}_{\text{JEPA}}(B) = 1 - \cos\!\big(\text{MeanPool}(Z_{1:4}),\; \text{MeanPool}(Z_{5:8})\big).$$
   该指标**完全不需要任何关节或物理状态输入**，既可辅助纯视频源预筛，也可在 Exp A1 中单独评估其对运动状态切换的敏感度。

### 3.2 半自动流水线运行逻辑

1. **一级直通：** 对 `100STYLE` 直接信任官方文件后缀（`TR1/TR2/TR3` $\to$ `transitional`，`FW/BW/SW/FR/BR/SR` $\to$ `steady`）以及 `AMP_for_hardware`（`steady_only`），但仍跑一遍上述 5 指标剔除首尾异常帧。
2. **二级高置信自动划归：** 对 `ExORL`、`kine2go`、`LAFAN1`、`MoCapAct`、`OGBench` 运行标准化 5 指标综合得分 $S_{\text{trans}}(B) \in [0, 1]$：
   - 落在底 35% 分位且 $\text{Periodicity} > 0.70$ $\to$ 自动标为 `pre_steady`；
   - 落在顶 30% 分位且至少两项非平稳/变点指标超标 $\to$ 自动标为 `pre_transitional`；
   - 处于中间 35% 灰区的窗口，在 Round 1 粗标界面中优先弹出给人类标注员一键确认是 `steady`、`transitional` 还是 `collapse/invalid`。

---

## 4. 标注数据结构与目录工程规范（3 张 JSONL 表）

### 4.1 标准化数据目录树

```text
data/
├── manifests/
│   ├── quadruped_clips.jsonl         # 表1：四足全量切片索引（含 split 与 SHA-256）
│   └── humanoid_clips.jsonl          # 表1：人形全量切片索引
├── renders/dual_view_256/            # 统一样式渲染的 256x256 16帧双视角 MP4
├── vjepa_cache/                      # 冻结 V-JEPA 2 批量提取的 .pt 特征网格缓存
└── annotations/
    ├── quadruped_clip_tags.jsonl     # 表2：四足粗粒度质检、Regime 确认与参考锚点
    ├── quadruped_preferences.jsonl   # 表3：四足语境条件化偏好比较对（主训练监督）
    ├── humanoid_clip_tags.jsonl      # 表2：人形粗粒度质检、Regime 确认与参考锚点
    ├── humanoid_preferences.jsonl    # 表3：人形语境条件化偏好比较对（主训练监督）
    └── quality_audit_report.json     # 连通性检验、复标一致率与预算统计指纹
```

### 4.2 表 1：`clips.jsonl`（机器全自动生成）

```json
{
  "clip_id": "100style_H1_Graceful_TR1_t064_096",
  "morphology_family": "humanoid",
  "source_dataset": "100STYLE",
  "source_take": "Graceful_TR1",
  "embodiment": "unitree_h1",
  "split": "train",
  "maneuver_bucket": "transition_or_turn",
  "pre_regime": "transitional",
  "pre_regime_scores": {
    "periodicity": 0.38,
    "delta_v": 0.44,
    "yaw_std": 0.31,
    "contact_shift": 0.29,
    "posture_impulse": 0.52,
    "vjepa_changepoint": 0.41
  },
  "dimless_duration": 3.2,
  "video_path": "data/renders/dual_view_256/100style_H1_Graceful_TR1_t064_096.mp4",
  "vjepa_feat_path": "data/vjepa_cache/100style_H1_Graceful_TR1_t064_096.pt",
  "is_corrupt": false,
  "corrupt_type": null,
  "clip_sha256": "a3f9...c102"
}
```

### 4.3 表 2：`clip_tags.jsonl`（Round 1 粗标与锚点库，每形体 150–200 条）

```json
{
  "clip_id": "100style_H1_Graceful_TR1_t064_096",
  "annotator_id": "ann_01",
  "human_validity": "valid",
  "human_regime": "transitional",
  "regime_subtype": "turn_or_gait_switch",
  "coarse_tier": 3,
  "dominant_style": "smooth_low_impact",
  "context_acceptability": {
    "smooth_low_impact__transitional": "adequate_anchor",
    "agile_energetic__transitional": "inadequate",
    "cautious_high_margin__transitional": "adequate"
  },
  "is_reference_anchor": true,
  "elapsed_sec": 7.4
}
```
- `human_validity` 取值：`valid` | `stumble_recover` | `collapse_invalid`（彻底瘫倒不进过渡锚点）。
- `is_reference_anchor == true` 且 `split == "reference"` 的样本直接进入对应语境的固定参考锚点库 $\mathcal{A}_k$。

### 4.4 表 3：`preferences.jsonl`（核心训练与校准监督，统一展开为 Pair）

```json
{
  "pair_id": "hum_p_00421",
  "group_id": "hum_quad_0088",
  "morphology_family": "humanoid",
  "clip_a": "100style_H1_Graceful_FW_t120_152",
  "clip_b": "100style_H1_Strut_SW_t032_064",
  "style_k": "smooth_low_impact",
  "regime_k": "steady",
  "context_k": "smooth_low_impact__steady",
  "label": 1.0,
  "pair_role": "style_reversal",
  "cross_embodiment": false,
  "cross_maneuver_tie": false,
  "paired_opposite_id": "hum_p_00422",
  "display_order_swapped": true,
  "annotator_id": "ann_01",
  "elapsed_sec": 5.8
}
```
- `label`：`1.0`（A 胜）、`0.0`（B 胜）、`0.5`（同等优秀平局，BT 软目标）、`null`（不可比，不进 BT 损失）。
- `pair_role` 枚举：`quality_gradient` | `style_reversal` | `regime_reversal` | `tie_flattening` | `cross_embodiment_bridge` | `cross_bucket_bridge` | `near_boundary` | `active_disagreement`。

---

## 5. 偏好标注协议、三轮采对策略与质控规范

### 5.1 标注指南、反投机准则与视觉参考卡

界面上方每次只清晰展示 **1 个目标语境提示词**（`context_k = style_k + regime_k`），并且**明文告诉标注员方向无关原则**：

| 语境 $k$ | 呈现给标注员的统一提问准则（严格去任务化） | 重点考察与明确禁止的捷径 |
|---|---|---|
| **`Smooth` $\times$ `Steady`** | **不限方向（前走/倒走/侧移/匀速转弯同等看待）**，哪段持续运动的重心更平稳、落脚冲击更小、躯干晃动更轻、整体最柔和？ | 同样流畅的侧移与直行**应标平局 (`0.5`)**；严禁仅因速度更快判胜 |
| **`Agile` $\times$ `Steady`** | 不限方向，在保持协调不摔倒的前提下，哪段节奏更果断、推蹬更有爆发感、机动响应更敏捷？ | 失控乱甩或频临翻倒的抽搐动作判负；鼓励有力但可控的高机动步态 |
| **`Cautious` $\times$ `Steady`** | 不限方向，哪段保持更宽的支撑裕度、重心低稳、抗倾倒安全感最强？ | 压低重心拖着脚滑行判负；需要清晰的抬脚支撑交替 |
| **`Smooth / Agile / Cautious` $\times$ `Transitional`** | 在**正在起步、急刹减速、切换方向或受扰救回**的过程中，哪段过渡得更自然果断、**迅速收束稳住而非一直摇晃**，且最符合当前风格？ | **反 Regime 作弊铁律**：持续乱晃却迟迟无法稳住的片段，一律判输给“干脆利落完成转换”的片段 |

开标前先制作一页包含 **6 张双视角 GIF 的固定参考卡**（`Steady` 与 `Transitional` 各自 1 个及格样例 + 1 个典型不及格/投机样例），保证标注标准自始至终稳定一致。

### 5.2 前端交互方式（基于 `Uni-RLHF-Platform` `[C11]` 轻量改造）

- **模式 1（2×2 四宫格微排序 — 用于同本体内部质量/风格/平局）：** 同屏循环播放 4 段同机器人视频，标注员点击排序 `1 ≥ 2 ≥ 3 ≥ 4`（支持把其中两段标为“并列平局 `=`”），并勾选及格分界线。一屏约 20–25 秒，无矛盾地展开出 **$\binom{4}{2}=6$ 条满足传递性的偏好对**，效率提升 $3\times$。
- **模式 2（1v1 左右并排比较 — 用于跨本体桥接与精确反转对）：** 用于 `Go2 vs. A1` 或 `H1 vs. CMU` 等跨本体比较，以及需要高精度验证的同对双语境反转样本。**系统自动以 50% 概率随机交换左右显示顺序**（记录在 `display_order_swapped`），消除位置偏见。

### 5.3 三轮分层与主动采对策略（每类形体目标 800–1,000 对）

两类形体（四足、人形）**各自独立**走完完全相同的三轮离线流程（同步构建 `200 / 500 / 800 / 1,000` 预算梯度评估）：

1. **Round 1：分层粗标与参考锚定（每形体 150–200 段 $\to$ `clip_tags.jsonl`）**
   - 从 `train` 与 `reference` 切分中按 `maneuver_bucket`（直行/后退/侧移/转弯/过渡）与 `pre_regime` 分层抽样 150–200 段，人类快速打上 `coarse_tier`（0–3）、确认 `human_regime` 并选出每个语境 **12–20 个覆盖全方向的合格参考锚点 $\mathcal{A}_k$**。
2. **Round 2：四层联系构造核心训练集（每形体 ~600 对）**
   利用 Round 1 的粗标分层，按以下精确比例自动生成配对队列（避免“明显好 vs. 明显瘫倒”的废对）：
   - **30%（~180 对）同源/同运动桶质量梯度对：** 优先使用 `kine2go` 干净 vs. 20 路扰动、`MoCapAct` 专家 vs. 噪声、或 `ExORL proto vs. icm/random`，精炼细致动作质量感知；
   - **30%（~180 对）同对双语境/双机制反转对：** 挑选约 90 对风格或稳态/过渡特征鲜明的动作对，**完全相同的 `(clip_a, clip_b)` 在两个相反语境下分别标注**，通过 `paired_opposite_id` 成对绑定，强制模型学习语境条件反转；
   - **15%（~90 对）全向 USD 拉平与反捷径对：** 刻意配对“流畅侧移/倒走/转弯 vs. 笨拙直行”（侧移胜）以及“流畅直行 vs. 流畅侧移/转弯”（**标平局 `label = 0.5`**），彻底消除方向偏好；
   - **15%（~90 对）跨桶/跨源本体图连通桥接对：** 专门连接不同运动桶与不同源本体（`Go2 <-> A1`、`H1 <-> CMU`、`ExORL` 内部跨集群）以及连接参考锚点 $\mathcal{A}_k$，保证图单连通；
   - **10%（~60 对）近边界困难对：** 专门抽 `coarse_tier = 2` 与 `adequate_anchor` 配对，精细锁定及格线 $q_k^{\min}$。
   *(校验：生成 Round 2 队列后立刻运行 `networkx.is_connected(G)`，若某个 `(context_k)` 子图不连通，自动补入桥接对直至连通。)*
3. **Round 3：固定源池内“分歧主动采样”（每形体 ~200–300 对）**
   - **严守离线约束：** 绝不使用任何目标机器人数据。仅用 Round 2 的 ~600 对花 5 分钟在本地 4090 上训一版初版 $E=5$ Attentive RPF 集成，然后在固定源池剩余未标对中，优先挑选 **5 个裁判分歧度 $\text{std}_e$ 最大且在 `calib/train` 桶中结构互补**的 200–300 对送入标注。

*(此外，独立留出 `calib` 分区约 150 对与 `test` 分区约 200 对按同样规范完成标注，严禁与 `train`/`reference` 的 `source_take` 重叠。)*

### 5.4 质控指标与真实人工耗时核算

| 质控项 | 执行方式 | 验收门槛 |
|---|---|---|
| **跨人一致率** | 随机抽取 **20%** 样本交由第二名独立标注员（或间隔 48 小时盲测复标） | Cohen's $\kappa \ge 0.70$（剔除高度争议的模糊噪音样本不进锚点库） |
| **左右屏位置自洽** | 随机抽 **10%** 1v1 对交换左右屏重标 | 一致率 $\ge 88\%$；消除偏左/偏右点击惯性 |
| **传递性与盲点过滤** | 检查四宫格/跨对环路传递性（$A>B>C>A$），过滤反应时间 $< 1.5\text{s}$ 的误触记录 | 环路矛盾率 $< 5\%$ |
| **预期实际人工耗时** | **四足家族**：Round 1 (~20 min) + Round 2 (~45 min) + Round 3 (~25 min) + 质控 (~25 min) $\approx$ **2 小时**<br>**人形家族**：同等规模约 **2–2.5 小时** | **双形体全部高质量标注总人工耗时仅约 4–5 小时**（远低于常规百小时众包成本） |

---

## 6. 偏好标注专项验证实验设计（Exp A1–A6）

在启动任何昂贵的在线目标 RL 训练之前，先在离线冻结数据上跑完下面 **6 个专项诊断实验**，用硬数据证明数据集设定和标注方案完全可靠：

| 实验编号 | 验证命题 | 实验对比组与设计 | 观测指标与硬性通过门槛 |
|---|---|---|---|
| **Exp A1：Regime 自动预筛校验** | 5 个运动/V-JEPA 指标能否准确替代大部分人工划出 `Steady` vs. `Transitional`？ | 在带官方金标准后缀的 `100STYLE`（`TR` vs. `FW/BW/SW/FR`）和可选 `BABEL` 片段上，评测单指标、4 物理指标组合、以及纯视频 `V-JEPA ChangePoint` 的分类性能 | Macro-F1 **$> 0.85$**；确认匀速转弯（高 $\omega_{\text{yaw}}$、低 $S_\omega$）不被误判为过渡期（假阳性率 $< 8\%$） |
| **Exp A2：预算与采样策略学习曲线** | 800 对和主动分歧采样是否比盲目随机采对更高效？ | 对比 `200 / 500 / 800 / 1,000` 对下的留出未见 take 排序准确率：**随机配对** vs. **Round 2 分层配对** vs. **Round 2 + Round 3 主动分歧配对**（5 折 take 划分） | 800 对分层+主动采样显著超越 1,000 对随机采样；对比曲线趋于收敛平缓 |
| **Exp A3：风格与 Regime 反转准确度** | 模型是否真正学会了按 `(style, regime)` 切换尺子，而不是偷懒忽略语境？ | 专门测试带有 `paired_opposite_id` 的反转测试集：对比 `Flat 无语境基线` vs. `简单拼接头` vs. `v4.0 语境 Attentive + FiLM` | **同对双语境精准反转率（两问全对）$> 80\%$**；大幅碾压 `Flat` 基线（理论上限 0% 全对） |
| **Exp A4：USD 合格流形平坦度检验** | 加了 `100STYLE` 全向混合与 15% 跨招式平局标注 (`0.5`) 后，裁判是否还偏心直线走路？ | 输入同一风格下同样流畅但不同方向的测试集（`FW` / `BW` / `SW` / `匀速Turn`），对比 **加跨招式平局对** vs. **不加平局对** 的打分方差与假阴性率 | 不同合法方向间的标准差下降 $\ge 50\%$；合法 `BW/SW/Turn` 被误判超标惩罚（$D_j > 0.1$）的比例 **$< 5\%$** |
| **Exp A5：图连通跨本体标尺对齐检验** | 20% 跨本体桥接对 + 参考锚点能否统一不同机器人的绝对打分标尺？ | 在 `Go2 <-> A1` 与 `H1 <-> CMU`（以及留出的 `G1` 外部校验集）上对比：**无跨本体桥接对** vs. **有跨本体桥接对 + $\mathcal{L}_{\text{pref-equiv}}$** | 跨本体混对排序准确率明显提升，且不同机器人在同等合格动作上的 $q_k^{\text{LCB}}$ 中位数偏差显著收窄 |
| **Exp A6：P2.5 离线防作弊与视觉底座对照** | 冻结 V-JEPA 2 双视角评审团能否抵御视角藏腿与视频腐败？ | 对照组：`V-JEPA 2 双视角` vs. `V-JEPA 2 单侧视角` vs. `CoTracker3` vs. `纯净 FK` vs. `离线冻结 VLM 零样本`；测试留出排序准确率、三类视频腐败检出 AUROC、以及单腿局部遮挡抗扰度 | 腐败检出 **AUROC $> 0.95$**；双视角相对单视角在藏腿对抗渲染上的误放行率显著降低；确认 $E=5$ RPF 方差在 OOD 时显著放大 |

---

## 7. 10 天分步执行排期与交付物清单（四足 + 人形双线推进）

按单张 **RTX 4090 Laptop (16GB, WSL2)** 与单名研究者工作节奏排定，可清晰追踪每日交付：

| 时间节点 | 核心工作内容 | 具体可验收交付物 |
|---|---|---|
| **Day 1–2：最小启动包拉取与指纹审计** | 挂载 WSL2 + Playground；下载 `< 25 GB` 最小数据集（`100STYLE`、`OGBench`、`ExORL random/proto/icm`、`MoCapAct sample`、`LAFAN1 H1/H1_2`、`kine2go` 子集）；跑通 `GMR` 重定向至 H1；分别在 Go2 和 H1 上跑 1 次 20 分钟源端探索补全全向覆盖 | `quadruped_clips.jsonl` & `humanoid_clips.jsonl`（已完成双轴防泄漏 split 与 SHA-256 记录） |
| **Day 3：统一渲染与 Regime 自动预筛** | 搭建统一纯色地面 + 拼缝对齐双视角 $256\times 256$ 渲染器；运行 5 指标预筛脚手架与 **Exp A1** 验证；生成视频域三类腐败样本；部署 `Uni-RLHF-Platform` 2×2 四宫格与 1v1 界面 | 全部渲染 MP4 + Exp A1 F1 报告 + 可访问本地标注网页 |
| **Day 4：四足家族三轮标注（约 2 小时人工）** | 完成四足 Round 1（180 段粗标 + $\mathcal{A}_k$）、Round 2（600 对，校验单连通）、缓存 V-JEPA 2 特征并训初版集成挑 Round 3（250 对主动分歧采样）+ 20% 质控复标 | `quadruped_clip_tags.jsonl` + `quadruped_preferences.jsonl`（含 $\kappa$ 一致率报告） |
| **Day 5：人形家族三轮标注（约 2.5 小时人工）** | 同流程完成人形 Round 1（200 段粗标 + $\mathcal{A}_k$）、Round 2（600 对含双语境反转对）、Round 3（250 对主动分歧采样）+ 20% 质控复标 | `humanoid_clip_tags.jsonl` + `humanoid_preferences.jsonl` |
| **Day 6–7：离线冻结集成训练与 Exp A2–A5** | 为两类形体各自全量缓存 V-JEPA 2 与 CoTracker3 特征，训练最终 $E=5$ Attentive RPF 集成与 LOEO 校准；运行 **Exp A2（预算曲线）**、**Exp A3（反转率）**、**Exp A4（流形平坦度）**、**Exp A5（跨本体对齐）** | 两套冻结评价包 + Exp A2–A5 量化分析图表 |
| **Day 8–9：Exp A6 (P2.5) 白盒压测与微调收口** | 运行 **Exp A6**（双视角 vs. 单视角 vs. CoTracker3 vs. FK vs. 离线 VLM 零样本），执行白盒梯度对抗攻击；若发现任何腐败盲区则补充程序化腐败样本（**绝不加目标数据**）直至 AUROC $> 0.95$ | P2.5 压测通过证明 + 最终冻结 SHA-256 封条（正式解锁在线 Stage 1A/1B/2 RL 实验） |
| **Day 10：文档与复现归档** | 自动导出 `quality_audit_report.json`（含平局率、不可比率、连通性证明、最终标注成本 $C_{\text{labels}}$），打包开源标注规范文档 | 完整可审计的离线基准数据集配置包（即刻接入 [proposalPLUSD_v4.md](file:///d:/CursorRepos/PLUSD/proposalPLUSD_v4.md) 第 10.2 节在线训练） |
