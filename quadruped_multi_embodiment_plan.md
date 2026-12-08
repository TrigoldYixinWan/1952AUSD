# PLUSD 双形态“3 训练集 + 2 留出 USD Baseline 验证集”多构型实验规划

**版本：** v2.0（剔除异常形态，确立双形态对称 `3 训练 + 2 验证` 结构） · **日期：** 2026-12-06  
**核心原则：** 在四足（狗形）与人形两组实验中，**各自剔除除“必须与 USD Baseline 对比”外形态偏离最大的 1 个构型**；严格保持 **3 个同科多品牌训练构型**（用于统一 MuJoCo 双视角渲染、偏好标注与跨本体一致性训练） $\rightarrow$ **2 个严守隔离、可运行 METRA 式无监督技能发现（USD）且具备公开对比基线的验证构型**。

---

## 1. 形态剔除审计与“3 训练 + 2 验证”总览

| 组别 | 已剔除的形态差异最大构型（原因） | 3 个训练集（源池：渲染 + 标注 + 训练一致性） | 2 个验证集（严格隔离：LOEO 盲测 + 在线 METRA 式 USD + Baseline 对比） |
|---|---|---|---|
| **四足狗形组**<br>(`Quadruped`) | • **`Boston Dynamics Spot`**（~34 kg / 110 cm 修长身形 + 特殊反向折腿，与轻中型敏捷狗比例差异最大）<br>• **`ExORL DMC 蜘蛛`**（非狗形放射对称体，彻底剥离） | 1. **`Unitree Go2`**（~15 kg，`kine2go`）<br>2. **`Google Barkour vB`**（~14 kg，`Playground`）<br>3. **`Unitree Go1`**（~12 kg，`Playground` + `walk-these-ways`） | 4. **`ANYbotics ANYmal C / D`**（~50 kg X 型反折膝 — 对标 ETH **`D3`** + Oxford **`CSD/DSD`** + **`METRA/LSD/CSD/DoDont`**）<br>5. **`Unitree A1`**（~12 kg — 对标 Fudan **`OMoE-USD`** + **`METRA/LSD/CSD/DoDont`**） |
| **人形组**<br>(`Humanoid`) | • **`MoCapAct (CMU 56-DOF 木偶)`**（无电机限位三轴球窝关节 + 抽象胶囊木偶轮廓，力学与视觉均断层）<br>• **`100STYLE` 禁用原始火柴人线框**（只保留动作数据并重定向至实体 `Unitree H1` 渲染） | 1. **`Unitree H1`**（~180 cm，本地 `LAFAN1 H1` + `100STYLE` 重定向动作 + `Playground H1`）<br>2. **`Booster T1`**（~120 cm 23-DOF，`Playground T1`）<br>3. **`Berkeley Humanoid`**（`Playground` + 本地 `LAFAN1 H1_2`） | 4. **`Unitree G1`**（~127 cm，本地 29 条隔离区 — 对标 **`BFM-Zero`** + **`UFO`** + **`GGSD`** + `Playground G1 METRA`）<br>5. **`DMC Humanoid`**（`dm_control` / [MERTA/METRA](file:///d:/CursorRepos/PLUSD/MERTA/METRA) 原生 — 对标经典 **`METRA / DoDont / LSD / CSD / HaSD`**） |

---

## 2. 四足狗形组：3 训练 + 2 验证明细

### 2.1 3 个源端训练集（均经同一 MuJoCo 双视角重渲染 + 导出 `[8,16,16]` 软掩码）

| # | 训练机器人 | 数据集与公开仓库来源 | 多质量梯度来源与当前状态 |
|---|---|---|---|
| **1** | **`Unitree Go2`**（~15 kg / 40 cm / 70 cm） | • **`MIMUW-Robotics/kine2go`**（820 扰动 + 干净动作）<br>• 可选扩：`Amap-Robotics/Quad-Imaginarium` / `MuJoCo Menagerie unitree_go2` | **本地已有**：`kine2go` 41 动作 $\times$ 20 路扰动 rollout 覆盖稳态与失稳恢复 |
| **2** | **`Google Barkour vB`**（~14 kg / 宽髋短紧凑） | • **`google-deepmind/mujoco_playground`**（`BarkourJoystickFlatTerrain` / `RoughTerrain`）<br>• `google-deepmind/barkour_robot` / `MuJoCo Menagerie google_barkour_vb` | **待拉取生成**：利用 Playground 策略 `10% / 30% / 60% / 100%` 阶段检查点 + 加噪生成多质量阶梯 |
| **3** | **`Unitree Go1`**（~12 kg / 40 cm / 64 cm） | • **`google-deepmind/mujoco_playground`**（`Go1JoystickFlat/Rough`、`Go1Getup`、`Go1Handstand`、`Go1Footstand`）<br>• MIT **`Improbable-AI/walk-these-ways`**（`./runs/pretrain-v0`） | **待拉取生成**：结合多步态预训练控制器与 `Getup`/欠收敛扰动 rollout，补齐轻型敏捷狗梯度 |

### 2.2 2 个留出 USD 验证集（零训练泄露，直接跑 METRA 式无监督学习 + Baseline 对比）

| # | 验证靶机 | 离线 LOEO 盲测数据集 | 在线 USD 仿真环境 | 已发表 / 开源可对比 USD Baseline |
|---|---|---|---|---|
| **4** | **`ANYbotics ANYmal C / D`**（~50 kg X 型反折膝） | • **`robfiras/loco-mujoco`**（`ANYmal C` 轨迹）<br>• `MuJoCo Menagerie anybotics_anymal_c` / `legged_gym` rollout | • **本地主力**：`MuJoCo Menagerie / LocoMuJoCo` 接入 [MERTA/METRA](file:///d:/CursorRepos/PLUSD/MERTA/METRA)<br>• **跨平台参照**：`Isaac Lab` | • **ETH & NVIDIA `D3`**（[`leggedrobotics/d3-skill-discovery`](https://github.com/leggedrobotics/d3-skill-discovery) — 在 **ANYmal-D** 对比 **METRA / DIAYN / D3**）<br>• **Oxford `CSD/DSD`**（`arXiv:2410.07877` — 在 **ANYmal** 对比 **CSD/DSD vs. LSD vs. METRA**）<br>• 本地同环境可跑：**`METRA`、`LSD` (`seohongpark/LSD`)、`CSD` (`seohongpark/CSD-locomotion`)、`DoDont`** |
| **5** | **`Unitree A1`**（~12 kg 裸框紧凑） | • **本地已有** `AMP_for_hardware`（`trot0/pace1/hopturn`）+ **`LocoMuJoCo UnitreeA1`**（5 `.npz`）<br>• `Farama-Foundation/a2perf-quadruped-locomotion` | • **本地主力**：`MuJoCo Menagerie unitree_a1` / `LocoMuJoCo` 接入 [MERTA/METRA](file:///d:/CursorRepos/PLUSD/MERTA/METRA) | • **Fudan `Diverse Skill Discovery (OMoE)`**（`arXiv:2602.09767` — 在 12-DOF **Unitree A1** 上以 **OMoE vs. DIAYN / METRA** 对比防 Reward Hacking）<br>• 同环境复现：**`METRA`、`LSD`、`CSD`、`DoDont`** |

---

## 3. 人形组：3 训练 + 2 验证明细

### 3.1 3 个源端训练集（均经实体机器人渲染、不直接混入线框火柴人与木偶）

| # | 训练机器人 | 数据集与公开仓库来源 | 多质量梯度与特征构造 |
|---|---|---|---|
| **1** | **`Unitree H1`**（~47 kg / 180 cm 全尺寸） | • **本地已有**：`Unitree LAFAN1 (H1 / H1_2)` + **`100STYLE` 23 种物理风格**（BVH 重定向驱动实体 `H1` 模型渲染，替代线框）<br>• `mujoco_playground` `H1JoystickFlatTerrain` | 高品质人类步态迁移 + Playground `H1` 欠收敛/扰动 rollout，覆盖稳态与转向恢复 |
| **2** | **`Booster T1`**（~120 cm, 23-DOF 紧凑足球/敏捷人形） | • `google-deepmind/mujoco_playground`（`T1JoystickFlatTerrain` / Menagerie 模型） | 用 Playground 阶段训练检查点（`10%–100%` + 加噪）生成轻小体型步态与摔倒边界 |
| **3** | **`Berkeley Humanoid`**（紧凑科研双足人形） | • `google-deepmind/mujoco_playground`（`BerkeleyHumanoidJoystickFlatTerrain`）+ 本地 `LAFAN1 H1_2` | 提供第 3 种不同外观比例与下肢惯量的真实物理双足模型，强化人形跨构型一致性 |

### 3.2 2 个留出 USD 验证集（零训练泄露，直接跑 METRA 式无监督学习 + Baseline 对比）

| # | 验证靶机 | 离线 LOEO 盲测数据集 | 在线 USD 仿真环境 | 已发表 / 开源可对比 USD Baseline |
|---|---|---|---|---|
| **4** | **`Unitree G1`**（~35 kg / 127 cm 拟人主力靶机） | • **本地已严格隔离 29 条**：`Unitree_LAFAN1_G1_Quarantine` + `openhe_g1_retargeted` | • `mujoco_playground` (`G1JoystickFlatTerrain` 去掉速度追踪改为残差 PD USD)<br>• `unitree_rl_gym / unitree_rl_lab` | • **`BFM-Zero`**（`arXiv:2511.04131`, [`LeCAR-Lab/BFM-Zero`](https://github.com/LeCAR-Lab/BFM-Zero) — 在 **Unitree G1** 上用无监督 RL/FB 学全身潜在空间并真机部署）<br>• **`UFO`** & **`GGSD`**（均以 **Unitree G1** 为主基准）<br>• 同环境接入 **`METRA / LSD / CSD / DoDont`** |
| **5** | **`DMC Humanoid`**（经典无监督基准人形） | • [MERTA/METRA](file:///d:/CursorRepos/PLUSD/MERTA/METRA) 自带轨迹与 `V-D4RL` / 本地采样评测包 | • 本地 `dm_control` / [MERTA/METRA](file:///d:/CursorRepos/PLUSD/MERTA/METRA) 原生内置 `humanoid.xml` | • 原版 **`METRA`**、**`DoDont`**（以 DMC Humanoid 验证风格/倒地抑制的主战场）、**`LSD`**、**`CSD`**、**`HaSD`** |

---

## 4. 统一渲染、一致性训练与实验执行闭环

1. **标注前统一渲染规范（双形态各自独立同域渲染）**：
   - 四足（`Go2 + Barkour vB + Go1`）与人形（`H1 + Booster T1 + Berkeley Humanoid`）各自走同一 `MuJoCo` 纯色地面 + 质心跟随拼缝对齐双视角（`256×256` 16 帧）渲染器，并同步导出精确 `[8, 16, 16]` 软前景掩码，彻底消除跨数据集相机/涂装/画质捷径。
2. **多构型一致性标注（`~80%` 同构型 + `~20%` 跨构型桥接）**：
   - 四足按 **v2.1 Sweet-Spot**（`1,230` 净训练校准测试对 + 冻结后 `120` 留出盲测对，`660` 点击/人 $\approx$ 50 分钟）；人形同比例在 `H1 / Booster T1 / Berkeley Humanoid` 上做 80% 同机型 + 20% 跨机型桥接。
3. **跨构型一致性直接训进 `E=5 M4-v2`**：
   - 联合优化平滑 Bradley-Terry 损失 + `both_bad` 边界损失 + $\mathcal{L}_{\text{pref-equiv}}$（同质量跨构型超球面等价对齐）+ **Embodiment GRL（擦除模型识别 Go2/Barkour/Go1 或 H1/T1/Berkeley 的能力）** + $\mathcal{L}_{\text{BgInv}}$ + $\mathcal{L}_{\text{ood}}$，并用 **LOEO（留出整台源端机型或 take）** 指标早停，在冻结后第一时间用 **`ANYmal C / Unitree A1`** 与 **`Unitree G1 / DMC Humanoid`** 做零样本排序验收，再开跑在线 USD 基线对比。
