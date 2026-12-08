# Sculpting Exploration with Frozen Visual Preferences: V-JEPA 2 Abstractions and Tri-Channel Preference Injection for Embodiment-Specific Skill Discovery

## 以冻结视觉偏好雕塑探索几何：面向硬件特化技能发现的 V-JEPA 2 表征与三通路偏好注入

**研究提案 v4.2（双形态对称“3 训练集 + 2 留出 USD Baseline 验证集”定稿） · 2026-12-06**  
**性质：**经过文献、代码与模型入口、数据集体量、V-JEPA 2 背景不变性实证消融与本地硬件（RTX 4090 Laptop 16GB）核验的研究设计；尚无在线 METRA 训练结果。  
**v4.2 核心修订（2026-12-06）：**在四足与人形两组实验中均**剔除除必须对标 USD Baseline 外形态偏离最大的 1 个构型**（四足剔除 **`Boston Dynamics Spot`** 与非狗形 `DMC 蜘蛛`；人形剔除 **`MoCapAct CMU 56-DOF 木偶`** 并弃用火柴人线框），确立对称的 **“3 训练集 $\rightarrow$ 2 留出 USD Baseline 验证集”** 架构：  
- **四足狗形组：** **3 训练集**（`Unitree Go2` + `Google Barkour vB` + `Unitree Go1`，统一 MuJoCo 双视角渲染） $\rightarrow$ **2 留出验证集**（`ANYbotics ANYmal C/D` [对标 ETH `D3` / Oxford `CSD` / `METRA`] + `Unitree A1` [对标 `OMoE-USD` / `METRA` / `LSD` / `CSD` / `DoDont`]）；  
- **人形双足组：** **3 训练集**（`Unitree H1` [本地 `LAFAN1 H1` + `100STYLE` 重定向] + `Booster T1` + `Berkeley Humanoid`，统一实体双视角渲染） $\rightarrow$ **2 留出验证集**（`Unitree G1` [对标 `BFM-Zero` / `UFO` / `GGSD` / `METRA`] + `DMC Humanoid` [对标经典 `METRA` / `DoDont` / `LSD` / `CSD`]）。  
**关键词：**跨本体奖励迁移、V-JEPA 2 时空表征、双形态 3+2 验证、三通路偏好注入、两空间不对称保守、探索几何雕塑、硬件特化技能发现。

---

## 摘要

跨本体机器人技能迁移长期面临“模仿动作则遇硬件受限即崩、只迁奖励则遇强探索即遭 Reward Hacking”的两难困境。另一方面，若先从零自监督预训练一套跨形态动作表征，工程链条过长；若直接将冻结视觉模型嵌入策略奖励端，又会因跨本体外观偏移 $\Delta_{\text{morph}}$、单目视角遮挡及高频推理延迟而失效或算力爆炸。

本提案 v4.0 给出一个工程极简且数学自洽的统一方案：**以冻结的开源时空世界模型 V-JEPA 2 作为通用运动感知底座，仅在其上训练轻量的语境条件化 Attentive-Pooling 随机先验评审团（RPF Ensemble），再通过“探索策略—探索度量—有界兜底奖励”三通路协同将冻结偏好注入无监督技能发现（METRA）。** 需要明确区分两个概念：离线阶段仍由人类对 200–1,000 对固定源视频完成一次性偏好比较标注（不要求 V-JEPA 2 零样本凭空生成人类审美）；冻结后的 V-JEPA 2 + 轻量评审头则在目标新本体的在线交互中实现**零人工参与的自动片段级评估与缓存打标（Cache-Once）**。

系统围绕**两空间不对称保守原则（Asymmetric Conservatism Across Two Spaces）**与**三通路无冲突协同机制**构建：
1. **拼缝对齐双视角 V-JEPA 2 + 轻量反捷径裁判头**：将侧视与斜后 $45^\circ$ 视图在行边界 `128` 处拼成单张 $256\times 256$ 输入（单次前向即可消除藏腿作弊且不混叠 ViT Patch），每片段按无量纲 Froude 时钟采 16 帧过冻结 `V-JEPA 2 ViT-L`，其上仅训练 $E=5$ 个带语境 query 的 Attentive Pooling + 单位球面归一化（$\mathbb{S}^{31}$）+ 谱归一化头 + 锚定在冻结池化特征上的不可训练随机先验（RPF），辅以视频域程序化腐败暴露与 LOEO 后校准；
2. **三通路正交注入 METRA（以探索雕塑为主导，以有界奖励为刹车）**：
   - **通路 A（探索策略层 — 抗外观偏移 $\Delta_{\text{morph}}$ 与破冷启动）**：直接利用过 Sigmoid 前的悲观效用差在目标批内做**封顶相对分位排名** $\rho_{\text{rank}}^{\text{cap}}$ 乘以视觉新奇度，驱动技能采样先验 $p_t(z\mid k)$、技能邻域级自适应噪声 $\sigma_{\text{explore}}(z)$ 及线性退火仿真前沿重置（Go-Explore），在数学上严格抵消常量跨本体外观偏移；
   - **通路 B（探索度量几何层 — 根除往返刷分与 OOD 逃逸）**：用悲观质量缺口 $D_j$ 指数收缩 METRA 表征 $\phi_m$ 的 Lipschitz 上界 $w(B_j)$，同时保持 $r_t^M$ 为纯势能差分；
   - **通路 C（延迟开启的有界兜底奖励层 — 克制型风格反转刹车）**：在 Warmup 后温和启用小上限 $\lambda_m \in [0, \lambda_{\max}]$ 的片段末缺口惩罚，专治“柔顺慢走 vs. 猛冲快跑”中纯探索偏置难以压制的克制需求。
3. **三条工程防冲突铁律**：Rollout 段末批量 Cache-Once 调用 V-JEPA 2（梯度更新步零视觉调用）；SAC Critic 永远从全量 Buffer 均匀采样（防止过滤造成乐观盲区）；回合随机相位偏移整窗切片（消除固定边界装乖与抽帧失真），配合现实硬件上的残差 PD 动作空间。

提案给出面向 **RTX 4090 Laptop (16GB, WSL2)** 的实测算力账、`< 25 GB` 最小启动数据包以及对比“纯奖励注入 / 纯探索注入 / 探索+度量扭曲 / 三通路完整版”的专门消融，诚实界定适用条件与失效边界。

---

## 1. v3.0 $\rightarrow$ v4.0 核心演进与技术闭环核查

本版完整保留 v3.0 的问题边界、防泄漏纪律、反 Reward Hacking 数学内核与数据/文献审计结论，并针对“开源视觉运动模型替代重型自监督预训练”与“偏好信号在探索策略 vs. 奖励模型间的最佳分配”进行深度融合与漏洞排查：

| 维度 | v3.0 设定 | v4.0 融合升级与防纰漏设计 | 核心动机与解决的技术隐患 |
|---|---|---|---|
| **表征底座构建** | 从零在无量纲抽象特征 $x_{1:H}$ 上训练时序 Transformer 编码器 | **双轨并进、主推极简视觉路线**：主推 **冻结 V-JEPA 2 (`ViT-L`) + 1 层 Attentive Pooling**；保留 **CoTracker3**（无外观干扰纯点轨迹）与 **FK / GVHMR**（无噪声运动学对照） | 砍掉 80% 自定义预训练工程量；利用 V-JEPA 2 原生时空动力学与接触表征；同时用 Attentive Pooling 避免 `mean pooling` 被 70% 空地板稀释 |
| **“V-JEPA 2 标注”的严格边界** | 仅讨论人工离线打标与抽象特征评估 | 明确区分：**离线一次性人类对比标注**（`Uni-RLHF-Platform`，200–1,000 对）vs. **在线零人工自动片段打标**（冻结 V-JEPA 2 + 5 评审头自动缓存打分） | 严防审稿人误以为宣称 V-JEPA 2 能零样本自动产生人类主观审美标签 |
| **视觉视角防作弊与对齐** | 仅泛称“扩展设定 V 使用视觉提取器” | **拼缝对齐双视角 $256\times 256$**：上半 `128×256` 侧视 + 下半 `128×256` 斜后 $45^\circ$，精确对齐 `16×16` Patch 边界；**每整窗采 16 帧** | 单次 V-JEPA 前向同时看清左右四肢防藏腿作弊；零跨视角混叠 Patch；相比 64 帧显存与推理提速 4 倍+ |
| **偏好注入位置与 $\Delta_{\text{morph}}$ 抵消** | 仅通过通路 B（度量扭曲）与通路 C（奖励缺口）注入偏好 | **三通路协同注入（A 探索 + B 度量 + C 兜底奖励）**：新增 **通路 A 封顶批内相对排名 $\rho_{\text{rank}}^{\text{cap}}$** 主导技能采样、噪声与前沿重置 | 即使 V-JEPA 对新本体存在整体外观得分偏移 $\Delta_{\text{morph}}$，**批内相对排名在数学上自动消掉常量偏移**，冷启动依然破局；同时保留通路 C 给克制风格刹车 |
| **探索与 Off-Policy 冲突封堵** | 未引入探索端过滤/前沿重置/噪声动态调节 | 确立三条铁律：**① SAC Critic 始终全量均匀采样**（严禁丢弃低分轨迹）；**② $\sigma_{\text{explore}}(z)$ 按技能邻域历史分决定**（回合中 0 次 V-JEPA 调用）；**③ Go-Explore 前沿重置仅在前半程线性退火（$0.4\to 0$）** | 彻底避免“Buffer 过滤导致 Critic 不识摔倒”、“步中推理拖死 GPU”以及“测试时脱离重置点即崩溃”的三大典型 Bug |
| **RPF 先验位置与视频域腐败** | 离线腐败仅定义在运动学向量 $x_{1:H}$ | **RPF 固定先验直接挂在冻结 V-JEPA 池化特征上**（不经可训练投影层）；在**视频域**构造时序乱序/抖动、冻结滑动、侧倾三类腐败曝光 | 防止可训练层把所有 OOD 向量坍缩成常数从而废掉集成方差 $\text{std}_e$；让视觉轨道拥有同等完备的离线反捷径防线 |
| **人形冷启动物理接口** | 仅依赖静态直立 reset | 对真实规格四足/人形统一采用**围绕直立关键帧的残差 PD 动作空间**（`q_target = q_stand + scale * a`）+ 稠密状态物理存活惩罚 $b_t$ | 在零运动速度先验、完全公平的前提下，越过真实人形 `0.5s 秒摔悬崖`，凑满 32 步完整评价窗口 |

**保留全部研究边界约束：**固定源离线档案；一次性离线人类对比标注；绝不向目标机器人请求人类反馈或修改冻结评价参数（V-JEPA 2 与 5 评审头全程冻结）；绝不在目标端模仿或重定向源关节轨迹；不引入 Flow Matching。

---

## 2. 问题定义、两空间不对称原则与可证伪研究问题（RQ1–RQ5）

### 2.1 数据、交互与冻结权限边界

设机器人配置为 $m \in \mathcal{M}$，对应底层动力学 $P_m(s'|s,a)$。源离线档案为固定动作集 $\mathcal{D}_{\text{src}}$，目标机器人来自未参与偏好训练的留出配置集 $\mathcal{M}_{\text{tgt}}$。允许目标本体已知自身 URDF/MJCF 运动学与物理仿真接口；“未知本体”指无该配置的成功运动示范或人类偏好训练标签。

| 信息／对象 | 离线源阶段 | 新目标在线阶段 |
|---|---|---|
| 源视频、多质量离线轨迹与视频域腐败样本 | 用于训练评审头与校准（腐败不送人类） | 只读（仅保留冻结支持库 $\mathcal{H}_{\text{src},k}$ 与参考锚点 $\mathcal{A}_k$） |
| 人类语境、比较偏好与合格参考标签 | 一次性离线建立（200–1,000 对） | 绝对不追加、不回流重训 |
| 冻结视觉骨干（V-JEPA 2 / CoTracker3） | **全程冻结**，仅作特征提取 | **全程冻结**（Cache-Once 段末批量推理） |
| 轻量 Attentive 评审集成（$E=5$）、RPF 先验、$T_k, q_k^{\min}, \tau_k, \beta_{\text{unc}}$ | 离线训练与源端 LOEO 校准 | **永久冻结**（保存权重与 SHA-256 哈希） |
| 目标状态、交互轨迹、$\phi_m, \pi_m, Q_m, \lambda_m$、技能/前沿存档 | 不用于源偏好训练 | 从初始化独立在线学习；前沿重置在评价期关闭 |
| 目标成功轨迹／参考策略 | 不要求 | 仅增强信息参照基线可用，必须单列 |
| 目标人工评价 | 不用于训练或调参 | 仅用于冻结实验结束后的最终盲评 |

### 2.2 两个空间与两空间不对称保守原则

在引入 V-JEPA 2 视觉底座后，依然严格隔离“评价接口”与“底层物理控制”：

1. **宏观视觉评价空间 $\mathcal{H} \subset \mathbb{S}^{31}$（跨本体投影冻结空间）：**
   目标片段 $B_j$ 经双视角渲染与 Froude 无量纲采样送入冻结 V-JEPA 2 输出时空特征网格 $Z_j \in \mathbb{R}^{8 \times 16 \times 16 \times 1024}$，再由 5 个语境条件化 Attentive-Pooling 投影头映射至紧致单位超球面：
   $$h_{B_j,k}^{(e)} = \frac{\text{Proj}_\psi^{(e)}\!\big(\text{AttnPool}_\psi^{(e)}(Z_j,\, q_k^{(e)})\big)}{\big\|\text{Proj}_\psi^{(e)}\!\big(\text{AttnPool}_\psi^{(e)}(Z_j,\, q_k^{(e)})\big)\big\|_2 + \varepsilon_0} \in \mathbb{S}^{31}, \qquad e = 1,\dots,E.$$
   随后结合谱归一化效用头与固定随机先验计算效用 $U^{(e)}(B_j, k)$。**任何时候都不向该空间输入目标关节角、电机力矩或机器人 ID。**

2. **微观控制实现空间 $\mathcal{S}_m \times \mathcal{A}_m$ 与本体探索潜空间 $\Phi_m$（目标专属、完全开放）：**
   $$\phi_m : \mathcal{S}_m \to \mathbb{R}^{d_\phi}, \qquad \pi_m\big(a \mid s_m,\, z,\, \text{history},\, k\big), \qquad q_{\text{target}} = q_{\text{stand},m} + \Delta_{\text{scale}}\cdot a.$$
   Actor、Critic 与物理安全惩罚 $b_t$ 始终直接读取精确低延迟的本体物理状态 $s_m$。

**两空间不对称保守原则：** 保守性（RPF 不确定性惩罚 + 球面支持半径 $\tau_k$ 拉回 + 度量收缩 $w(B_j)$）**只作用在投影后的宏观评价空间 $\mathcal{H}$ 内**；对于目标硬件如何调动自身关节力矩、接触占空比与步态相位来实现满足 $\mathcal{H}$ 要求的运动（即微观实现空间 $\mathcal{S}_m \times \mathcal{A}_m$），系统施加**零 KL 约束与零轨迹模仿偏置**。

### 2.3 核心研究问题（RQ1–RQ5）

| 问题 | 正面支持证据 | 明确的反面/证伪结果 |
|---|---|---|
| **RQ1：冻结 V-JEPA 2 轻量裁判的跨本体与抗捷径能力** | 在留出源 take、未见本体及视频域腐败（抖动/滑步/侧倾/乱序）上保持高排序准确率与高检出 AUROC | 若 V-JEPA 2 外观残留导致跨本体排序崩溃，或腐败样本仍能获高分 |
| **RQ2：三通路注入在 USD 中的防 Reward Hacking 成效** | 相比 v2.0 与纯奖励版，相同预算下**代理-真实背离度显著收窄**，独立盲评合格技能与物理指标同步提升 | 模型分数升高但盲评/物理指标停滞或下滑（即发生视觉视角/动作投机） |
| **RQ3：硬件特化替代实现（核心卖点）** | 在低扭矩（50%–65%）、非对称负载、变尺度或跨机型目标上，涌现出**微观关节/相位分布显著偏移源数据、但宏观 $\mathcal{H}$ 合格且盲评认可**的新技能 | 只能复现源步态并在硬件限制处频繁失稳，或完全学不出稳定推进 |
| **RQ4：相对手写物理、VLM 与平坦模型的不可替代性** | 在具备偏好反转的定性风格语境（Track 1）上，显著优于（a）手写生物力学启发式 $+ b_t$、（b）离线蒸馏冻结 VLM、（c）等参数平坦时序模型 | 若手写物理启发式或 VLM 打平，或平坦模型在偏好反转上等价，则收缩相应主张 |
| **RQ5（v4.0 新增）：偏好注入位置消融（探索 vs. 度量 vs. 奖励）** | 系统揭示 `纯探索` 对抗 $\Delta_{\text{morph}}$ 与破冷启动的优势、`度量扭曲` 对防 Hacking 的作用，以及 `兜底奖励` 在克制型风格中的必要性 | 若纯奖励注入或纯探索注入全面压倒三通路协同，则依实证简化最终方案 |

---

## 3. 文献定位与核心差异（ICML 审稿防线）

### 3.1 直接前作与新增工具的定位边界

| 工作／模型 | 已有贡献／能力 | 本提案的本质差异与额外回答 |
|---|---|---|
| **V-JEPA 2** [C16] | 自监督时空预测世界表征，擅长物理动态与局部姿态编码 | 不作为端到端直接相似度奖励（会泄漏机身外观偏移 $\Delta_{\text{morph}}$）；仅作冻结底座，靠轻量 Attentive RPF 头 + 通路 A 相对排名剥离外观偏置 |
| **CoTracker3** [C17] | 稠密视频像素点轨迹与遮挡掩码追踪 | 用作“完全剥离纹理/轮廓”的跨形态对照视觉前端，检验激进跨形态下点轨迹 vs. V-JEPA 2 语义权衡 |
| **GVHMR** [C18] | 单目人类视频重力对齐世界系 3D 运动恢复 | 用作无关节人类视频源端升维 $\to$ 目标端纯状态 FK 部署的跨链路高效对照 |
| **DoDont** [R01] / **HaSD** [R03] | 视觉二分类乘性调制 METRA / 偏好奖励与多样性相加 | 证明乘性调制会导致符号反转、简单相加会导致探索回报买断或被 $\Delta_{\text{morph}}$ 毒化；改用三通路正交注入与度量扭曲 |
| **CDP** [R02] / **X-RLHF** [R04] | 偏好网络隐层表征 / 混合质量跨本体奖励对齐 | 不宣称“偏好表征”首创；聚焦强探索 USD 下**冻结视觉评价的防 Hacking 与探索雕塑** |
| **METRA** [R05] | 时间可达性度量引导的无监督技能发现 | 通过偏好扭曲 Lipschitz 上界 $w(B_j)$、倾斜 $p_t(z\mid k)$ 与全量 Buffer 解耦，在不破坏势能差分的前提下雕塑探索几何 |
| **RPF（Osband 等 2018）** / **Go-Explore** | 随机先验不确定性估计 / 前沿状态重置破冷启动 | 首次将锚定于冻结 V-JEPA 特征的 RPF LCB 与限时退火 Go-Explore 引入跨本体偏好 USD |
| **RL-VLM-F** [R11] / **RoboCLIP** [R12] | 基础模型反馈 / 视频相似度奖励 | 离线用 VLM 对同批 1,000 对源视频打标蒸馏为公平强基线，实测对比人类偏好精细度与防作弊能力 |
| **AMP** [R17] / **FLD** [R09] / **PEAC** [R10] / **URMA** [R19] | 运动先验模仿、插值跟踪、多本体联合策略预训练 | 均属强先验跟踪或多本体策略训练路线；本方案只迁移**冻结评价标准**，作为硬件特化（RQ3）的正面强参照 |

*(注：仍保留对 Preference Transformer [R06]、XIRL [R07]、XSkill [R08]、PEBBLE [R13]、Bullimore & Donelan [R14]、Christiano 等 [R15]、DOMiNO [R16]、Ng 等 [R18]、CrossBFM [R20]、BFM-Zero [R21]、PHASOR [R22]、QWM [R23] 及 OpenReview 匿名投稿 `Learning Which Changes Matter` 的定位追踪与审慎边界声明。)*

### 3.2 v4.0 拟主张的三大 ICML 核心贡献

1. **探索与奖励协同的“两空间不对称保守”视觉迁移架构**：明确剖析并实证解决冻结视觉表征（V-JEPA 2）在跨本体 USD 中的三大死穴——外观偏移 $\Delta_{\text{morph}}$、单目藏腿作弊与高频推理阻塞，提出**拼缝对齐双视角 + Cache-Once + 相对排名探索 + 度量扭曲**的完整闭环。
2. **揭示“偏好信号注入位置”的科学规律（RQ5）**：通过严格四路对照（纯奖励 / 纯探索 / 探索+度量扭曲 / 三通路协同），阐明探索端注入如何在无视 $\Delta_{\text{morph}}$ 的前提下突破冷启动、度量扭曲如何根除刷分、以及轻量兜底奖励何时仍不可缺少。
3. **跨本体硬件特化（RQ3）的完整可证伪证据链**：以 `< 25 GB` 最小启动源池与 16GB 单卡可复现的工作流，在参数化四足、真实跨机型四足及人形风格反转任务上，证明无需模仿源关节即可实现面向硬件缺陷的替代步态发现。

---

## 4. 已核验数据资产、体量审计与四阶段承载平台

### 4.1 全网可访问数据源实测体量与工程选型（含 `< 25 GB` 启动包）

结合 2026-11-28（Tier A）与 2026-12-01 / 12-04（Tier B 精确体量、文件 layout 与许可核验），核心数据源如下（详细指纹与下载脚本见附录 A）：

| 数据／资产 | 实测体量与内部结构 | 许可与下载摩擦 | 在本提案中的精确职责 |
|---|---|---|---|
| **`100STYLE`** `[D14]` | **1.4 GB 压缩**（解压 3.2 GB），BVH，400万+帧、100 种步态风格 | **CC-BY-4.0**，Zenodo 直连极快 | **Track 1 风格反转主池**（柔顺/敏捷/谨慎），经 GMR `[C15]` 离线定向至 H1 渲染 |
| **`OGBench`** `[D18]` | `antmaze` **23–230 MB**；`humanoidmaze` **102 MB–2.0 GB** | `pip install ogbench` 零摩擦直拉 | **Stage 0/2 源端非最优导航运动负例池**（与 METRA 同作者团队） |
| **`Unitree LAFAN1`** `[D01]` | 轻量 CSV（单条 ~2–3 MB，G1/H1/H1_2 配对） | 代码 MIT / 上游动作 **CC BY-NC-ND 4.0** | 人形干净动作正例基准；严禁跨 take 泄漏 |
| **`openhe/g1-retargeted`** `[D22]` | 极轻量（174 个 `.pkl`，含 113 条 ACCAD 动作） | MIT（须尊重上游许可） | 轻量扩充人形源与留出测试 take（另备 `Humanoid-X`） |
| **`ExORL` 多算法套件** `[D04]` | 单算法 zip 约 **7.87 GB**（含 10,000 NPZ + 100 MP4，9 种算法：`random` 到 `proto`） | S3 公网直连；注意 NPZ/MP4 编号偏移 1 位 | **仅作 Stage 1A（蜘蛛构型）可选纯算法对照**（与真狗构型严格隔离，**绝不混入哺乳动物四足训练与标注**） |
| **`MIMUW kine2go`** `[D15]` | 全量 **31.4 GB**（41 条 Go2 动作 $\times$ 20 路扰动 = 820 rollout，自带 `.mp4`/`.pkl`/`.pt`） | `multi-license-see-card`（按需拉取，只发脚本） | **Stage 1B 狗形训练集 #1（`Unitree Go2`，~15 kg）**：提供稳态 + 20 路扰动轨迹并经统一 MuJoCo 双视角渲染 |
| **`MuJoCo Playground` + `LocoMuJoCo` 多构型资产** `[C10]` | 四足：**`Barkour vB`、`Go1`、`ANYmal C`、`Unitree A1/Go2`**；人形：**`H1`、`T1`、`Berkeley Humanoid`、`G1`**（已剔除 `Spot`） | Apache 2.0 / MIT | • **四足训练集 #2 & #3（`Google Barkour vB`、`Unitree Go1`）**：Playground 检查点 + `walk-these-ways` 生成多质量阶梯<br>• **人形训练集 #2 & #3（`Booster T1`、`Berkeley Humanoid`）**：补充真实双足多质量与不同躯干比例<br>• **留出 USD 验证集**：四足 **`ANYmal C/D` + `Unitree A1`**；人形 **`Unitree G1` + `DMC Humanoid`** |
| **`MoCapAct` *(已剔除出主实验)*** `[D17]` | 56-DOF CMU 胶囊木偶人形（球窝关节+抽象外形与真实双足差距过大） | — | **已从人形主训练集剔除**（避免木偶构型噪声干扰真实双足偏好学习） |
| **`V-D4RL`** `[D19]` | 全量 **33.2 GB**（64px `.npz` / 84px `.hdf5`），单 `multitask` 约 7.74 GB | HF 镜像 `conglu/vd4rl` 直连 | 专用于设定 V 跨质量视觉表征离线排序与像素评测 |
| **`LocoMuJoCo v0.4.1` / `AMP`** `[D02, D03]` | 147 MB / 345 MB 与数 KB 循环参考 | `v0.4.1` CC BY-ND 4.0；AMP BSD 3-Clause | **留出 `Unitree A1` 离线 LOEO 验证池**（与真狗源池隔离，严禁进入训练）+ **`ANYmal C`** 验证轨迹 |
| **`Uni-RLHF` / 本地协同网页** `[D21, C11]` | 自研 `annotator/`（HTTPS 穿透 + 5 键 1v1） | 本地开源可复现 | 3 人远程盲标采集多构型一致性与双阶段偏好 |
| **`MuJoCo` + `Isaac Lab`（可选）** `[C10]` | 本地 MuJoCo + Menagerie / Playground / MERTA | Apache 2.0 | **本地统一离线双视角渲染器与在线 METRA/LSD/CSD/DoDont 对照主力引擎**（可选对照 ETH `D3` 与 `BFM-Zero`） |

**推荐“最小启动数据包（总计 $< 25\text{ GB}$）”：**  
`100STYLE` (1.4 GB) + `LAFAN1 (H1/H1_2)` CSV + `kine2go` 子集 (~4 GB) + `MuJoCo Menagerie / Playground / LocoMuJoCo`（**四足训练**：`Go2 + Barkour vB + Go1`；**人形训练**：`H1 + Booster T1 + Berkeley Humanoid`；**留出验证**：`ANYmal C + A1 + G1 + DMC Humanoid`）。

### 4.2 严守一次性的多质量源池构造（零目标接触）

- **四足狗形组（`3 训练集 -> 2 留出 USD 验证集`，剔除 `Spot` 与 `DMC 蜘蛛`）：**
  - **3 个训练集**：① **`Unitree Go2`**（~15 kg，`kine2go` 干净+扰动）；② **`Google Barkour vB`**（~14 kg 宽髋敏捷，Playground 多阶段检查点 + 加噪 rollout）；③ **`Unitree Go1`**（~12 kg，Playground `Joystick/Getup/Handstand/Footstand` + MIT `walk-these-ways`）。**全部强制经同一 MuJoCo 离屏双视角渲染器输出视频与软掩码，绝不接触 `ANYmal C/D` 与 `Unitree A1`。**
- **人形双足组（`3 训练集 -> 2 留出 USD 验证集`，剔除 `MoCapAct 56-DOF 木偶` 与原始线框）：**
  - **3 个训练集**：① **`Unitree H1`**（~47 kg / 180 cm，`LAFAN1 H1` + **`100STYLE` 重定向驱动实体 `H1` 渲染** + Playground `H1`）；② **`Booster T1`**（23-DOF 紧凑敏捷，Playground `T1` 阶段检查点）；③ **`Berkeley Humanoid`**（Playground + `LAFAN1 H1_2`）。**全部统一实体双视角渲染，绝不接触 `Unitree G1` 与 `DMC Humanoid`。**

### 4.3 四阶段实验承载与防翻车路线图

1. **Stage 0（平台与流水线校验）：** 本地 3 人 HTTPS 协同标注网页 + `M4-v2` 离线压测 + `OGBench` 自检；跑通四足/人形统一 MuJoCo 实体双视角渲染、软掩码导出与 `MERTA/METRA` 训练闭环。
2. **Stage 1B 主战（四足 `3 标 -> 2 USD 验`）：** 用 **3 个四足训练集（`Go2 + Barkour vB + Go1`）** 训练并冻结多狗一致性 `E=5 M4-v2`，零重标迁移至严格留出的 **2 个验证集：`ANYbotics ANYmal C/D` 与 `Unitree A1`**；正面对比 **`METRA`、`LSD`、`CSD`、`DoDont`** 及已发表强基线 **ETH `D3` (`leggedrobotics/d3-skill-discovery`)、Oxford `CSD/DSD` (`arXiv:2410.07877`)、`Unitree A1 OMoE-USD` (`arXiv:2602.09767`)**。
3. **Stage 1A（可选纯蜘蛛算法消融，独立池）：** 仅当补充单形体机制（RQ5 四路注入）理论消融时在独立 `DMC Quadruped` 上运行，**绝不混入真狗池**。
4. **Stage 2 主战（人形 `3 标 -> 2 USD 验`）：** 用 **3 个人形训练集（`Unitree H1` + `Booster T1` + `Berkeley Humanoid`）** 训练并冻结人形一致性 `E=5 M4-v2`，零重标迁移至严格留出的 **2 个验证集：`Unitree G1`（对标 **`BFM-Zero`** [`arXiv:2511.04131`, `LeCAR-Lab/BFM-Zero`]、**`UFO`**、**`GGSD`** 与 `METRA`）及 `DMC Humanoid`（对标 **`METRA` / `DoDont` / `LSD` / `CSD`**）**，检验风格分化与硬件特化替代步态。

---

## 5. 一次性离线人类标注与 V-JEPA 2 自动打标管线

### 5.1 严格区分“离线人类打标”与“在线自动评估”

- **离线一次性人类标注（仅做一轮）：** 使用 **`Uni-RLHF-Platform`** `[C11]` 展示双视角渲染好的固定源池片段，采集 **200 / 500 / 1,000 次**成对比较（20% 双人复标，保留“平局”和“不可比”），并选定语境合格参照锚点 $\mathcal{A}_k$。此后人类彻底退出闭环。
- **在线零人工自动评估（V-JEPA 2 发挥作用处）：** 在目标新本体上线训练时，系统每收集完一轮 rollout，即调用**冻结的 V-JEPA 2 + 5 个轻量 Attentive 评审头**一次性自动生成全片段缓存标签（边际分 $m_j$、缺口 $D_j$ 与表征 $\bar{h}_{B_j}$），**全过程零人工参与、零模型更新**。

### 5.2 分层采样配比与语境定义（v4.2 双形态 3 标 2 验协议）

- **Phase 1 核心两阶段（Steady vs. Transitional）+ 5 键全键盘 `1v1`：** 先以 `Steady`（稳态全向协调）与 `Transitional`（起步/转向/抗扰动收稳）两档语境完成核心命题闭环；`S` 键显式采集全向平局（`0.5`），`Z` 键显式标注双劣/翻倒边界（`"both_bad"`，封杀“平稳仰躺滑动”）；Phase 2 再按需增补 `Smooth / Agile / Cautious` 风格反转（**Track 1**）。
- **四足与人形双组对称分层采样配比（全部经统一 MuJoCo 实体双视角渲染，严禁混入 `DMC 蜘蛛` 与 `MoCapAct 木偶`）：**
  - **~80% 同构型内比较对：** 四足均等覆盖 `Go2 / Barkour vB / Go1` 各自内部对比；人形均等覆盖 `Unitree H1 / Booster T1 / Berkeley Humanoid` 各自内部对比；
  - **~20% 跨构型桥接比较对：** 四足桥接 `Go2 ↔ Barkour ↔ Go1`；人形桥接 `H1 ↔ T1 ↔ Berkeley`，直接把各自 3 款训练机的效用标尺锚定在同一坐标系上；
  - 严格按原始 `(morphology, dataset, source_take)` 切分 `train / reference / calib / test`（Wave 2 按 5 成员分歧度 $\text{std}_e$ 主动加密），**2+2 留出 USD 验证集（`ANYmal C/D + Unitree A1`；`Unitree G1 + DMC Humanoid`）全程零泄露**。

---

## 6. 模块 A：冻结 V-JEPA 2 视觉运动底座与轻量反捷径裁判头

### 6.1 拼缝对齐双视角渲染与三类表征对照轨道

为公平回答“视觉表征 vs. 运动学表征”的优劣，设定三条清晰解耦的表征输入轨道：

1. **主视觉轨道 `Track V-JEPA`（极简通用视觉底座）：**
   - **渲染标准化：** 仿真统一纯色无纹理地面与跟随机器人质心的固定相对距离跟踪相机，彻底去除背景纹理噪声。
   - **拼缝对齐双视角 $256\times 256$：** 上半幅 $[0:128, 0:256]$ 为**正侧视**，下半幅 $[128:256, 0:256]$ 为**斜后 $45^\circ$ 视**。因为 `V-JEPA 2 ViT-L` (`facebook/vjepa2-vitl-fpc64-256`) 的空间 Patch 大小为 $16 \times 16$，第 `128` 行恰好落在第 8 与第 9 行 Patch 的**精确分界线**上，**绝无任何单个 Patch 横跨两视角产生特征污染**，同时单次前向即可看全左右四肢，封死“侧身藏腿”作弊。
   - **Froude 时钟 16 帧采样：** 固定无量纲窗口 $\tilde H = 3.2$（对应 $H = 32$ 个决策步 $\Delta\tilde t = 0.1$），等距抽取 **16 帧** 送入冻结 `V-JEPA 2 ViT-L`（`torch.no_grad()` + FP16 + SDPA），直接得到时空特征网格 $Z_j \in \mathbb{R}^{8 \times 16 \times 16 \times 1024}$（2,048 个 token，比 64 帧显存与耗时直降 $4\times$ 以上）。

2. **无外观对照轨道 `Track CoTracker3`：**
   - 将同样的双视角 16 帧视频（联合前景机器人掩码）送入冻结 `CoTracker3` `[C17]`，提取纯像素点运动轨迹 `[T, N, 2]` 与可见性掩码 `[T, N, 1]`，经去中心化相对位移/速度/周期变换后喂给轻量 Point/Set 评审头——**100% 剥离机器人的颜色、材质与机身轮廓**，用于激进跨形态对照。

3. **无视觉噪声参照轨道 `Track FK / GVHMR`（沿用 v3.0 设定 K）：**
   - 源/目标直接通过 FK 提取尺度归一化 3D 关键点与质心特征（若源端为野生人类视频则先用冻结 `GVHMR` `[C18]` 一次性升维至重力对齐 3D 骨架），用于隔离评价视觉提取噪声带来的真实性能折损。

### 6.2 轻量级 $E=5$ 语境 **`M4-v2`** 软掩码 RPF 集成（仅此处离线训练，经 Round 6–8 消融定型）

绝不对 V-JEPA 2 的 2,048 个 token 直接做 `mean(dim=1)`（否则空地板背景会淹没机器人四肢）。针对冻结网格 $Z_j \in \mathbb{R}^{8 \times 16 \times 16 \times 1024}$，采用已实证验证的 **`M4-v2`（`U1 + U2 + U3`）** 架构，离线按 `source_take` Bootstrap 抽样训练 $E=5$ 个极轻量裁判成员：

1. **软前景掩码时空解耦 Attentive Pooling（`U2 + U3`，聚焦动态肢体）：**
   利用 MuJoCo 渲染直接导出的 `[8, 16, 16]` 机器人软前景掩码 $M_j$ 对空间网格加权（容忍 ±1 patch 边缘噪声），随后通过 **时空解耦两步交叉注意力**（空间局部聚合 $\to$ 时序查询 $q_k^{(e)}$）聚合各帧肢体动态，输出压缩摘要 $v_{j,k}^{(e)} \in \mathbb{R}^{128}$。
2. **单位超球面瓶颈 + 谱归一化 FiLM 头（`U1`，封死线性外推）：**
   $$h_{B_j,k}^{(e)} = \frac{W_p^{(e)} v_{j,k}^{(e)}}{\|W_p^{(e)} v_{j,k}^{(e)}\|_2 + \varepsilon_0} \in \mathbb{S}^{31}, \qquad \hat{U}_\psi^{(e)}(B_j, k) = \text{SN-MLP}_\psi^{(e)}\!\big(\text{FiLM}_k(h_{B_j,k}^{(e)})\big).$$
3. **锚定冻结特征的不可训练随机先验（RPF，保证 OOD 真分歧）：**
   **关键细节：** 固定不训练的随机先验网络 $f_{\text{prior}}^{(e)}$ **绝不能接在可训练的 $h_B^{(e)}$ 后面**（否则可训练层学成常量即可骗过方差），必须**直接接在冻结 V-JEPA 掩码池化特征向量** $\bar{z}_j = \text{StopGrad}(\text{FGPool}(Z_j, M_j))$ 上：
   $$U^{(e)}(B_j, k) = \hat{U}_\psi^{(e)}(B_j, k) + \gamma_p\, f_{\text{prior}}^{(e)}(\bar{z}_j, k).$$
   在源支持域内部，$\hat{U}_\psi^{(e)}$ 学会吸收抵消先验偏置，5 成员高度一致；一旦 RL 跑进从未见过的宏观怪异姿态，5 个随机先验天然发散，瞬间拉爆集合标准差 $\text{std}_e$。（若同步作 128 维通用状态新奇度表征，则在交叉注意力前端后挂一条解耦的跨背景 `InfoNCE` 投影头防 1D 坍缩。）

### 6.3 多狗形一致性、广谱背景不变性与视频域腐败（$\mathcal{L}_{\text{ood}}$）

1. **视频域三类腐败暴露 + 人类 `both_bad` 锚定（不耗额外人类标注）：**
   从干净源视频出发，纯代码合成三类视觉反例视频过同一冻结 V-JEPA 2 得到网格 $\tilde{Z}$：
   - **时序乱序/高频抽搐（Jitter）：** 窗口内打乱局部帧序或高频往返倒放若干帧；
   - **冻结滑动（Moonwalk / Skating）：** 冻结机器人本体像素帧，仅平移地面背景/裁剪窗口模拟无迈步滑行；
   - **渐进侧倾/坍塌（Tilt Collapse）：** 对视角内的机器人前景施加异常滚转倾角与急速下沉压缩；
   并与人类标注的 `both_bad`（`Z` 键：躺平滑行/双侧翻倒）共同组成双向压低负边界 $\text{softplus}(U - m_{\text{bad}})$。

2. **离线总损失（多狗交叉验证直接优化跨狗形与跨背景一致性）：**
   $$\mathcal{L}^{(e)} = \mathcal{L}_{\text{BT-smooth}}^{(e)} + \alpha\,\mathcal{L}_{\text{BgInv/GRL}}^{(e)} + \beta\,\mathcal{L}_{\text{pref-equiv}}^{(e)} + \gamma_{\text{ood}}\,\mathcal{L}_{\text{ood}}^{(e)} + \omega\,\|\psi^{(e)}\|_2^2.$$
   - $\mathcal{L}_{\text{BT-smooth}}^{(e)}$ 采用带标签平滑（$0.05/0.95$）与平局（$0.5$）的交叉熵（含 20% 跨狗桥接对），阻止效用推向 $\pm\infty$；
   - $\mathcal{L}_{\text{BgInv/GRL}}^{(e)}$ 结合 `U1` 广谱背景/外观随机化不变性与在 **`Go2 / Barkour vB / Go1`（及人形 `H1 / T1 / Berkeley`）** 上的**轻度车型域对抗（GRL）**，在表征侧主动抹除“这是哪款机型”的身份识别特征；
   - $\mathcal{L}_{\text{pref-equiv}}^{(e)}$ 在同语境、同等质量等级的不同训练构型（`Go2 / Barkour vB / Go1` 或 `H1 / T1 / Berkeley` 各自合格步态与低分故障）之间拉近 $\mathbb{S}^{31}$ 余弦距离，直接把跨构型视觉一致性写入权重而非寄望事后泛化；
   - $\mathcal{L}_{\text{ood}}^{(e)}$ 对三类视频腐败施加与参考锚点之间的 Hinge 边界损失 $\max\{0,\, m_{\text{ood}} + U^{(e)}(\tilde B, k) - U^{(e)}(A, k)\}$，训练后期叠加轻度步内 PGD 对抗平滑。
   - **早停与校准纪律：** 严格使用 **LOEO（留出一整款源端狗模型 + 留出 `source_take`）** 的验证集做早停选模；固定权重后在独立 `calib` 集确定 $T_k, q_k^{\min}, \beta_{\text{unc}}$ 与 32 维球面支持半径 $\tau_k$。

---

## 7. 模块 B：冻结裁判输出的三路标准化信号（Cache-Once）

目标交互期间，每个完整片段 $B_j$ 只在回合结束时批量过一次冻结 V-JEPA 2 + 5 评审头，永久产出 **3 个缓存量**写入 Replay Buffer，供探索、度量与奖励三路复用：

1. **过 Sigmoid 前的悲观效用边际 $m_j$（抗跨本体偏移 $\Delta_{\text{morph}}$ 核心信号）：**
   $$\Delta U_k^{(e)}(B_j, A) = U^{(e)}(B_j, k) - U^{(e)}(A, k), \qquad \Delta U_k^{\text{LCB}}(B_j, A) = \mu_e\!\big(\Delta U_k^{(e)}\big) - \beta_{\text{unc}}\,\text{std}_e\!\big(\Delta U_k^{(e)}\big).$$
   加入投影空间 $\mathbb{S}^{31}$ 上超越校准死区 $\tau_k$ 的支持半径惩罚 $d_k^{\text{ood}}(B_j) = \max\{0,\, \text{dist}_{\mathcal{H}}(\bar{h}_{B_j,k}, \mathcal{H}_{\text{src},k}) - \tau_k\}$ 后，定义悲观原分与封顶原分：
   $$m_j = \sum_k g_{jk}\left[\frac{1}{|\mathcal{A}_k|}\sum_{A \in \mathcal{A}_k} \Delta U_k^{\text{LCB}}(B_j, A) - \eta_{\text{ood}}\, d_k^{\text{ood}}(B_j)\right], \qquad m_j^{\text{cap}} = \min\!\big(m_{\text{cap}},\, m_j\big).$$
   其中截断上限 $m_{\text{cap}}$ 对应参考合格线（$q_k^{\min}$ 对应的 logit 阈值）。

2. **总悲观质量缺口 $D_j \ge 0$ 与及格门控 $s_{\text{ok}}(B_j) \in (0, 1]$：**
   $$q_k^{\text{LCB}}(B_j) = \frac{1}{|\mathcal{A}_k|}\sum_{A\in\mathcal{A}_k}\sigma\!\left(\frac{\Delta U_k^{\text{LCB}}(B_j, A)}{T_k}\right), \qquad d_k^{\text{LCB}}(B_j) = \max\big\{0,\; q_k^{\min} - q_k^{\text{LCB}}(B_j)\big\},$$
   $$D_j = \sum_k g_{jk}\Big(\,d_k^{\text{LCB}}(B_j) + \eta_{\text{ood}}\,d_k^{\text{ood}}(B_j)\,\Big), \qquad s_{\text{ok}}(B_j) = \exp\!\big(-\alpha_{\text{warp}} D_j\big).$$
   *(注：若在跨大跨度新本体 Warmup 期诊断出所有靶机动作均因未见外观偏移 $\Delta_{\text{morph}}$ 出现整体恒定抬高 $\bar{D}$，协议预注册记录一次 `Absolute-D` 与 `Relative-Quantile-D` 的切换诊断并单独汇报。)*

3. **语境投影球面嵌入 $\bar{h}_{B_j} = \text{Normalize}\big(\frac{1}{E}\sum_e h_{B_j,k}^{(e)}\big) \in \mathbb{S}^{31}$：**
   专用于衡量视觉宏观层面的行为新奇度 $\text{Novelty}_{\bar{h}}(B_j)$，避免机器人只在看不见的局部关节角上刷探索距离。

---

## 8. 模块 C：METRA 三通路偏好协同注入架构（探索 + 度量 + 兜底奖励）

本方案把冻结偏好拆成三条正交但相互配合的通路接入 METRA，各自承担最擅长的角色：

### 8.1 通路 A：探索策略层注入（主导冷启动破局与 $\Delta_{\text{morph}}$ 免疫）

1. **偏好倾斜技能先验 $p_t(z \mid k)$：**
   维护目标机器人在近期 $M$ 条自身完整片段上的滑动存档 $\mathcal{B}_{\text{recent}}$。计算每条历史片段 $B_i$（对应技能向量 $z_i$）在当前自身批内的**封顶经验分位排名** $\rho_{\text{rank}}^{\text{cap}}(B_i) \in [0, 1]$（由 $m_i^{\text{cap}}$ 排序得来），乘以宏观新奇度（到存档最近 $K$ 个嵌入的球面距离）：
   $$\text{Score}(z_i \mid k) = \exp\!\left(\frac{\rho_{\text{rank}}^{\text{cap}}(B_i)}{\tau_z}\right) \cdot \Big(1 + \beta_{\text{nov}}\,\text{Novelty}_{\bar{h}}(B_i)\Big).$$
   下一回合采样技能 $z$ 时，以 $1 - \varepsilon_{\text{exp}}$ 概率从高斯核平滑后的高优先方向池采样，以 $\varepsilon_{\text{exp}}$ 概率从 $\mathbb{S}^{d_\phi-1}$ 均匀采样防早熟。
   **双重红利：** 哪怕冷启动全员极低分，相对排名也能挑出前 $20\%$ “最不丑的探索苗子”滚雪球；一旦多个技能越过 $m_{\text{cap}}$ 达到合格线，它们在排名上**并列第一**，优先级立刻 100% 移交给 `Novelty`，全力保持步态多样性！

2. **技能邻域级自适应动作探索噪声 $\sigma_{\text{explore}}(z)$（零步中延迟）：**
   不在回合进行中调用 V-JEPA 2，而是按当前采样技能 $z$ 在近期存档中的邻域平均质量缺口 $\hat{d}_k^{\text{LCB}}(z)$，在**回合开始时**一次性设定采集行为策略的噪声尺度：
   $$\sigma_{\text{explore}}(z) = \sigma_{\min} + (\sigma_{\max} - \sigma_{\min})\,\frac{\hat{d}_k^{\text{LCB}}(z)}{q_k^{\min}}.$$
   当前尚丑的技能方向自动加大动作试错扰动以跳出烂局部坑；已经走顺的技能方向立刻降噪稳住精细平衡。

3. **限时退火仿真前沿重置（Annealed Go-Explore，可选用于人形冷启动）：**
   对于双足等易摔本体，维护一个严格满足物理安全（该段零倒地/零超限 $b_t=0$）且处于近期 $\rho_{\text{rank}}$ 前 20% 片段末端的动态物理状态库 $\mathcal{F}_{\text{good}}$。训练前半程以概率 $p_{\text{branch}}(t)$ 从 $\mathcal{F}_{\text{good}}$ 重置继续分叉探索，**在训练进行到 50% 步数前线性退火至 $p_{\text{branch}} = 0$**（后半程与全部评估 100% 从静态直立 $s_0$ 出发，绝不依赖作弊起点）。

### 8.2 通路 B：偏好扭曲 METRA 度量几何（桥梁：根除 Hacking 与往返刷分）

策略内在探索奖励保持未经乘性破坏的纯势能差分 $r_t^M = (\phi_m(s_{t+1}) - \phi_m(s_t))^\top z$，而把质量缺口 $D_j$ 嵌入表征 $\phi_m$ 的 **Lipschitz 度量约束上界**：
$$\|\phi_m(s_{t+1}) - \phi_m(s_t)\|_2 \le w(B_j) = \epsilon_{\text{floor}} + (1 - \epsilon_{\text{floor}})\, s_{\text{ok}}(B_j), \qquad \epsilon_{\text{floor}} \in (0, 0.25].$$
在官方 METRA `[C01]` 实现中，严格隔离 `_update_rewards`，只把 `metra_dual` 对偶损失中的常数距离上界 `1` 替换为转移所属片段的 $w(B_j)$，将劣质与宏观 OOD 区域的探索度量空间指数压扁至 $\epsilon_{\text{floor}}$。

### 8.3 通路 C：延迟开启的有界兜底奖励（克制型风格反转的“刹车”）

$$\boxed{r_t^{\text{policy}} = \gamma_{\text{exp}}(k_j)\,\big(\phi_m(s_{t+1}) - \phi_m(s_t)\big)^\top z - \kappa\, b_t(s_m) - \lambda_m\,\mathbf{1}\{t = e_j\}\,D_j.}$$
- **物理安全项 $b_t(s_m)$** 直接来自本体状态（躯干大倾角、禁止部位触地、扭矩/关节限位违约），每步稠密结算；
- **Warmup 延迟 + 有界对偶乘子 $\lambda_m$：** 在目标交互步数 $t < N_{\text{warm}}$ 期间强制 $\lambda_m = 0$（纯粹靠通路 A 的偏移免疫探索把机器人拉起来），之后按低学习率更新且严格封顶：
  $$\lambda_m \leftarrow \text{clip}_{[0,\,\lambda_{\max}]}\!\Big(\lambda_m + \eta_\lambda \big(\widehat{\mathbb{E}}[D_j] - \delta_{\text{tol}}\big)\Big).$$
  这保证了在 `Smooth / Low-Impact` 这类“要求克制高速度、但猛跑本身能赚更高 $r_M$”的场景下，系统仍具备明确且温和的刹车力。

### 8.4 三条防冲突与防边缘投机铁律

1. **全量 Buffer 均匀喂养 SAC Critic：** 尽管通路 A 倾斜采样了 $z$、通路 B 压缩了坏片段度量，**SAC 的 $(Q_m, \pi_m)$ 更新必须始终从整个 Replay Buffer 均匀采样（包含摔倒、低分与高分全部轨迹）**，确保 Critic 准确认知坏动作与倒地的真实代价，绝不因过滤产生盲目乐观。
2. **整窗随机相位切片 + 严禁残缺帧失真送入 V-JEPA：** 每回合采样偏移 $t_0 \sim \text{Uniform}\{0, \dots, H-1\}$ 切出完整长度 $H=32$ 的非重叠主窗 $B_j$ 渲染 16 帧送入 V-JEPA 2。**前导碎窗 $[0, t_0)$ 与未满末尾碎窗不拉伸送入 V-JEPA**（以免篡改步频导致误判）：前导碎窗记中性 $w=1, D=0$（保留物理 $b_t$）；若因提前摔倒导致末尾未满即终止，则按固定 rollout 视野结算吸收失败物理成本并追加一次固定的跌倒缺口惩罚 $D_{\text{fall}}$，彻底封死“故意早摔逃避末端扣分”漏洞。
3. **残差 PD 动作空间（真实四足/人形标配）：** 全部基线统一使用 $q_{\text{target}} = q_{\text{stand},m} + \Delta_{\text{scale}}\cdot a$，在零步态先验前提下消除随机初始化瞬间坍塌。

---

## 9. 冷启动、人形物理悬崖与五类状态响应表

| 在线情景 | 数学／系统判据 | 通路 A / B / C 联合响应 | 禁止的错误解释 |
|---|---|---|---|
| **冷启动全员劣质期** | 所有候选 $q_k^{\text{LCB}} < q_k^{\min}$，$t < N_{\text{warm}}$ | $\lambda_m=0$ 免除初期躺平重罚；通路 A 相对排名 $\rho_{\text{rank}}$ 挑选前 20% 苗子倾斜 $p_t(z\mid k)$ + $\sigma_{\text{explore}}$ 加大跳坑 | 不靠降低冻结 $q_k^{\min}$ 或回流重训裁判来“凑及格” |
| **宏观支持内低质量** | $d_k^{\text{ood}} = 0$ 且 $d_k^{\text{LCB}} > 0$ | 度量收缩 $w(B_j) < 1$；Warmup 后施加温和缺口惩罚 $\lambda_m D_j$ | 不自动宣称存在物理硬件故障 |
| **宏观分布外（OOD / 腐败 / 怪姿）** | RPF 分歧 $\text{std}_e$ 飙升或 $\text{dist}_{\mathcal{H}} > \tau_k$ | **两空间悲观封堵**：$d_k^{\text{LCB}}$ 与 $d_k^{\text{ood}}$ 双双升高，度量压扁至 $\epsilon_{\text{floor}}$，排名跌底 | **绝不允许出现 v2.0 中 $c_k \to 0$ 导致惩罚归零的逃逸** |
| **微观 OOD 但宏观合格（RQ3 核心区）** | 关节/力矩显著偏离源，但 $D_j \approx 0$ | **零偏好惩罚（$D_j=0$）、$w(B_j)=1$、排名封顶并由 `Novelty` 接管**，全速发掘替代步态 | 严禁加关节空间 KL 或模仿惩罚 |
| **持久化冲突** | 训练末期 $\lambda_m$ 顶格在 $\lambda_{\max}$ 且 $\widehat{\mathbb{E}}[D_j] > \delta_{\text{tol}}$ | 如实记录硬件极限与该风格偏好的不可调和冲突 | 不得线上篡改或放宽冻结参考库 |

---

## 10. 完整架构流程图、伪代码与代码复用说明

```mermaid
flowchart TD
  subgraph Offline["离线一次性源阶段（全部模型、先验与阈值永久冻结）"]
    A["固定多质量源池（100STYLE / ExORL / kine2go / MoCapAct）"] --> B["双轴切分（按原始 take 与本体）"]
    B --> C["Uni-RLHF 一次性人工对比（200-1000 对）与参考锚点 A_k"]
    B --> D["拼缝对齐双视角渲染（256x256, 16帧）+ 视频域三类腐败生成"]
    D --> E["冻结 V-JEPA 2 (ViT-L) 批量提取时空网格 Z_j"]
    C --> F["训练 E=5 语境 Attentive-Pooling + 球面/谱归一化 + RPF 集成"]
    E --> F
    F --> G["LOEO 源验证校准 T_k, q_min, tau_k, beta_unc 与支持库 H_src,k"]
  end

  G --> H["永久冻结知识包（保存 SHA-256，目标期零更新）"]

  subgraph Online["目标新本体在线阶段（三通路注入 METRA + 残差 PD 控制）"]
    I["目标仿真环境（残差 PD + 全量状态物理成本 b_t）"] --> J["收集 rollout：技能 z ~ p_t(z|k), 噪声 sigma(z), 退火重置"]
    J --> K["随机相位偏移切整窗 B_j（段末 Cache-Once 批量过冻结 V-JEPA 2）"]
    H --> K
    K --> L["写入 Buffer 缓存：边际 m_j、缺口 D_j、球面向量 h_bar"]
    L --> M["通路 A：批内相对分位排名 x 视觉新奇度 -> 更新 p_t(z|k) 与重置库"]
    L --> N["通路 B：收缩因子 w(B_j) -> 扭曲更新 METRA phi_m"]
    L --> O["通路 C：Warmup 后更新有界 lambda_m -> 组装纯势能策略奖励 r_policy"]
    N --> O
    O --> P["全量 Replay Buffer 均匀采样更新历史条件化 SAC（actor/critics）"]
    P --> I
  end
```

### 10.1 离线 V-JEPA 2 缓存、视频腐败暴露与 LOEO 校准伪代码

```python
# 严禁使用任何留出目标机器人的视频、状态或人类反馈
train, ref, calib, test = split_by_take_and_embodiment(source_manifest)
pairs_bt, contexts = collect_once_via_uni_rlhf_platform(train)  # 含 35% 反转对 + 20% 跨本体对
anchors = select_adequate_references(ref)
calib_pairs = annotate_once_via_uni_rlhf(calib)

# 1. 视频域程序化腐败暴露（不送人类，仅作负向边界）
corrupt_clips = synthesize_video_corruptions(train)  # 乱序抖动 / 冻结滑动 / 侧倾坍塌

# 2. 离线一次性过冻结 V-JEPA 2 缓存时空特征网格 Z (FP16 + SDPA)
vjepa = load_frozen_vjepa2("facebook/vjepa2-vitl-fpc64-256")
Z_train = cache_dual_view_16frame_tokens(vjepa, train)
Z_corrupt = cache_dual_view_16frame_tokens(vjepa, corrupt_clips)
Z_anchors = cache_dual_view_16frame_tokens(vjepa, anchors)
Z_calib = cache_dual_view_16frame_tokens(vjepa, calib)

# 3. 训练 E=5 轻量 Attentive-Pooling + 球面/谱归一化 + RPF 集成（Bootstrap 按 take 采样）
ensemble = []
for e in range(E):
    prior_fn = init_frozen_rpf_prior(in_dim=1024, seed=e)  # 锚定在 StopGrad(Pool(Z)) 上
    head_e = train_attentive_rpf_head(
        Z_train, pairs_bt, contexts,
        anchors=Z_anchors, corrupt=Z_corrupt, prior_fn=prior_fn,
        bootstrap_by="source_take", label_smoothing=0.05,
        early_stop_metric="loeo_ranking_accuracy",
    )
    ensemble.append((head_e, prior_fn))

support_bank = build_32d_hypersphere_support(ensemble, Z_train, Z_anchors)
calib_stats = calibrate_lcb_and_radius_loeo(ensemble, Z_calib, calib_pairs, Z_anchors, Z_corrupt, support_bank)
knowledge = freeze_all(vjepa, ensemble, Z_anchors, support_bank, calib_stats)
save_sha256_provenance(knowledge)
```

### 10.2 目标本体在线三通路 Warped-METRA 伪代码

```python
for robot in held_out_targets:
    env = make_residual_pd_env(robot, reset="static_upright", dimensionless_stride=True)
    phi, actor, critics, metra_dual = init_target_learner()
    lambda_m = init_capped_dual(init_val=lambda_0, max_val=lambda_max, warmup_steps=N_warm)
    replay = FullSequenceReplayBuffer()
    archive = SlidingSkillArchive(maxlen=M)  # 存近期完整片段的 (z, m_cap, D, d_lcb, h_bar, end_state)

    for step in range(total_steps):
        intent_k = sample_track1_style_intent()
        # 通路 A1：由批内封顶相对排名 x 视觉新奇度构造倾斜先验 p_t(z|k)
        z = archive.sample_tilted_skill(intent_k, eps_uniform=eps_exp)
        # 通路 A2：按邻域历史缺口决定整回合采集噪声（零步中 V-JEPA 延迟）
        noise_scale = compute_skill_neighborhood_noise(archive, z, sigma_min, sigma_max)
        # 通路 A3：前半程限时退火仿真前沿重置（评估与后半程 p_branch=0）
        init_state = archive.sample_frontier_or_static(p_branch=anneal_to_zero(step, 0.5 * total_steps))

        rollouts = collect_parallel_rollouts(env, actor, z, intent_k, noise_scale, init_state)
        phase_offsets = sample_uniform_int(0, H - 1, size=len(rollouts))
        full_blocks, stub_info = slice_random_phase_full_blocks(rollouts, H=H, offsets=phase_offsets)

        # Cache-Once：回合末仅批量调用 1 次冻结 V-JEPA 2 + 5 个轻量头
        dual_view_frames = render_dual_view_16frames(full_blocks)  # 256x256 Seam-Aligned
        m_raw, D_blk, d_lcb_blk, h_bar_blk = evaluate_frozen_batch(knowledge, dual_view_frames, intent_k)

        archive.push(z_batch=z, m_cap=min(m_cap, m_raw), D=D_blk, d_lcb=d_lcb_blk, h_bar=h_bar_blk,
                     safe_end_states=filter_zero_violation_states(rollouts))
        replay.add_with_cached_block_stats(rollouts, stub_info, D_blk, early_fall_penalty=D_fall)

        for batch in replay.sample_uniform_sequences():  # 铁律：SAC 永远均匀采样全量 Buffer
            w_lip = eps_floor + (1.0 - eps_floor) * exp(-alpha_warp * batch.D_per_step)
            # 通路 B：偏好扭曲 METRA 度量约束（只改 Lipschitz 上界，不污染 r_m 势能差）
            update_warped_metra_phi_and_dual(phi, metra_dual, batch, lip_bound=w_lip)

            r_m = (phi(batch.s_next) - phi(batch.s)).mul(batch.z).sum(-1).detach()
            # 通路 C：Warmup 后开启有界惩罚作为克制型风格刹车
            r_policy = gamma_exp(batch.intent) * r_m - kappa * batch.physical_cost
            r_policy[batch.block_end_or_fall] -= lambda_m.active_value(step) * batch.D_end

            update_history_conditioned_sac(actor, critics, batch, r_policy)

        lambda_m.step_after_warmup(step, recent_mean_D=archive.recent_mean_D(), tol=delta_tol)
```

---

## 11. 实验设计、强基线矩阵与核心消融（含“注入位置”四路对照）

### 11.1 三类外推与六大预注册硬件压力测试配置

1. **动力学参数外推：** 名义留出本体、长腿尺度、重躯干、重末端肢体、**低扭矩（50%–65%）**、**左右不对称负载**（共 6 个预注册配置）。
2. **本体身份外推（严格对齐“3 训练集 + 2 留出 USD Baseline 验证集”）：**
   - **四足狗形组：** **3 训练集**（`Unitree Go2` + `Google Barkour vB` + `Unitree Go1`）$\rightarrow$ **2 留出验证集**（`ANYbotics ANYmal C/D` + `Unitree A1`，已剔除 `Spot` 与 `DMC 蜘蛛`）；
   - **人形双足组：** **3 训练集**（`Unitree H1` [`LAFAN1 + 100STYLE 重定向`] + `Booster T1` + `Berkeley Humanoid`）$\rightarrow$ **2 留出验证集**（`Unitree G1` + `DMC Humanoid`，已剔除 `MoCapAct 56-DOF 木偶`）。
3. **观测与光照外推：** 设定 V 下未见视角偏移、局部遮挡与背景材质扰动（另设 `Track CoTracker3` 与 `Track FK` 对照）。

### 11.2 必做强基线矩阵（公平预算对齐 + 双形态公开 USD 基线）

| 基线名称 | 设立目的 | 公平性与算力现实控制 |
|---|---|---|
| **1. 原生 METRA + 残差 PD + $b_t$** | 无人类偏好下界（`MERTA/METRA`） | 完全共享残差 PD 动作空间、$b_t$、历史输入与 MuJoCo 环境交互步数 |
| **2. 四足公开 USD 基线：** **`LSD`** / **`CSD (CSD-locomotion / DSD)`** / **`OMoE-USD`** / **`D3`** | **四足留出靶机（`ANYmal C/D` & `Unitree A1`）文献级 USD 对照** | • 本地 MuJoCo 同一环境直接复现 **`METRA`、`LSD` (`seohongpark/LSD`)、`CSD` (`seohongpark/CSD-locomotion`) 与 `arXiv:2602.09767` (`A1` OMoE-USD)**；<br>• 可选 Linux Isaac Lab `ANYmal-D` 对照 ETH **`D3` (`leggedrobotics/d3-skill-discovery`)** 与 Oxford **`CSD/DSD` (`arXiv:2410.07877`)** |
| **3. 人形公开 USD 基线：** **`BFM-Zero`** / **`UFO`** / **`GGSD`** / **`DoDont`** | **人形留出靶机（`Unitree G1` & `DMC Humanoid`）文献级 USD 对照** | • **`Unitree G1`** 对标 **`BFM-Zero` (`arXiv:2511.04131`, `LeCAR-Lab/BFM-Zero`)**、**`UFO`**、**`GGSD`** 与 **`METRA`**；<br>• **`DMC Humanoid`** 正面复现经典 **`METRA` / `DoDont` / `LSD` / `CSD` / `HaSD`** |
| **4. 手写生物力学启发式 + $b_t$** | **必要性检验**：检验设定 K 中手写运动学公式是否已够用 | 由未见目标数据的研究者调整启发式权重，正面比较物理质量与多样化程度 |
| **5. 离线蒸馏冻结 VLM / RoboCLIP** | **基础模型替代性检验**（算力可控公平版） | 用冻结 VLM 在**完全相同的 3 构型源视频对**上打标并蒸馏同等轻量头后冻结，避免在线调 API 烧穿预算 |
| **6. 论文版 DoDont & Canonicalized DoDont** | 检验乘性二分类调制是否导致符号反转或受 $\Delta_{\text{morph}}$ 崩溃 | 相同渲染输入/特征口径、相同源标注预算 |
| **7. 单机型（`Go2`-only / `H1`-only）vs. 3 构型一致性裁判** | **多本体一致性必要性消融**：对比单机标 vs `Go2+Barkour+Go1` / `H1+T1+Berkeley` 联合标 + GRL/等价对齐 | 验证单机型奖励模型在 `ANYmal C / A1` 与 `G1 / DMC` 上必然产生外观退化 |
| **8. Frozen X-RLHF / HaSD & AMP/FLD 强跟踪** | 对照现有跨本体奖励与轨迹跟踪极限（**RQ3 核心命题**） | 统一参照，验证零关节模仿下的硬件特化替代步态发现 |
| **9. v2.0 架构对照（$c_k d_k$ + 原生 METRA + 固定 $\lambda$）** | 定量证明解决 Reward Hacking | 共享同批源标签与底座，只切换防 hacking 机制 |
| **10. v4.2 完整方案（V-JEPA 2 `M4-v2` + 三通路协同注入）** | 本文主方法 | 全部视觉与评审权重冻结，无目标重标；含在线参考 PEBBLE / 在线 HaSD 单列对照 |

### 11.3 两套王牌消融矩阵（回应审稿人核心关切）

1. **消融矩阵一：偏好注入位置四路对照（RQ5，Stage 1A 全 5 种子实测）**
   - `A. 纯奖励端注入`（原生 METRA + 绝对 $-\lambda D_j$，无倾斜采样与度量扭曲）；
   - `B. 纯探索端注入`（$\lambda_m=0$，**原生未扭曲 $\phi_m$**，只用倾斜 $p_t(z|k)$ + 自适应噪声 $\sigma_{\text{explore}}$）；
   - `C. 探索端 + 度量扭曲`（$\lambda_m=0$，通道 A + 通道 B）；
   - `D. 三通路完整协同（v4.0）`（通道 A + B + Warmup 后兜底通道 C）。
   分别在“大跨度跨本体（高 $\Delta_{\text{morph}}$）”与“克制型风格反转（`Smooth`）”上测量 **冷启动速度、Proxy-vs-True 代理背离度、盲评质量与多样性**。

2. **消融矩阵二：视觉防作弊与底座组件消融**
   - **视觉前端对比**：`V-JEPA 2 双视角` vs. `V-JEPA 2 单侧视角`（检验藏腿作弊是否被双视角消灭）vs. `CoTracker3 点轨迹` vs. `纯净 FK (Track K)`；
   - **架构/反 Hacking 组件**：逐项消融 **Attentive vs. Mean Pooling**、**锚定冻结特征的 RPF 先验**、**$\tau_k$ 支持半径拉回**、**视频域腐败暴露**、**随机相位偏移切片**、**全量均匀 Critic vs. 过滤 Critic**，以及在人形上对比 **有无退火 Go-Explore 前沿重置**。

### 11.4 评估指标与统计纪律

- **核心指标：** 代理-真实背离曲线（模型 $q_k^{\text{LCB}}$ vs. 物理违规率 vs. 盲评质量）、外部运动学多样性（根速度-转向-占空比-无量纲频率直方图熵，不单用 $\phi_m$ 距离）、风格反转盲评辨识率、RQ3 微观分布偏移（关节峰值力矩/相位比 Wasserstein 距离 vs. 宏观 $\mathcal{H}$ 达标率）。
- **统计报告：** 先导 3 种子，主力对照与消融至少 **5 个独立种子**，置信区间按独立种子/配置计算。

### 11.5 数据集—训练—实验全流程落地规划矩阵

| 实验阶段 | 冻结源数据组合 | 源端 $\rightarrow$ 留出目标 | 训练配方与算力剪枝策略 | 阶段核心交付与通过标准 |
|---|---|---|---|---|
| **Stage 0：管线校验** | 本地 MuJoCo + 3 人 HTTPS 标注系统 + `OGBench` `[D18]` | 渲染/缓存/特征自检 | CPU MuJoCo + 单卡 4090 | 跑通统一双视角渲染、V-JEPA 2 + 软掩码缓存、P2.5 攻击 AUROC $> 0.95$ |
| **Stage 1B 主战：四足 `3 标 -> 2 USD 验`（已剔除 `Spot` 与蜘蛛）** | **`Unitree Go2`** (`kine2go`) + **`Google Barkour vB`** (`Playground`) + **`Unitree Go1`** (`Playground / walk-these-ways`) 统一渲染 | **严格留出 `ANYmal C/D`（50 kg X 膝）+ `Unitree A1`（12 kg）** + 压力变体 | 本地 MuJoCo (`MERTA/METRA`) 正面对比 **`METRA` / `LSD` / `CSD` / `DoDont` / `A1-OMoE`** + **单机型 vs 3 狗消融**（可选 Isaac Lab 对照 ETH **`D3`**） | **核心主战**：验证多狗一致性评审团零重标驱动 `ANYmal C` & `A1` 发现稳健多样技能，超越现有 USD 基线 |
| **Stage 1A：可选蜘蛛纯算法消融** | `ExORL quadruped` (`random/icm/diayn/proto`)（**独立不混真狗**） | DMC Quadruped 名义 $\rightarrow$ `CEURL` 6 组压力配置 `[C08]` | PyTorch `[C01]`（RQ5 四路消融） | 证实通路 A 破冷启动且通路 B/C 协作消除代理-真实背离 |
| **Stage 2 主战：人形 `3 标 -> 2 USD 验`（已剔除 `MoCapAct 木偶`）** | **`Unitree H1`** (`LAFAN1 + 100STYLE 重定向`) + **`Booster T1`** (`Playground`) + **`Berkeley Humanoid`** (`Playground / H1_2`) 统一渲染 | **严格留出 `Unitree G1` + `DMC Humanoid`** | 残差 PD + 退火前沿重置；正面对比 **`BFM-Zero` (`LeCAR-Lab/BFM-Zero`) / `UFO` / `GGSD` / `METRA` / `DoDont`** $\times$ 3–5 种子 | 同台留出 `G1` 与 `DMC Humanoid` 跑通稳健步态、风格分化与硬件特化替代步态 |
| **设定 V 专项验证** | `V-D4RL` `[D19]` + 统一渲染跨外观变体 | 同/跨视角、体型比例扰动与遮挡 | 离线跨质量/跨外观排序 + `CoTracker3` vs `V-JEPA 2` 对照 | 量化纯视觉相对 FK 的精度落差与遮挡失效极限 |

---

## 12. 理论分析（严格命题与诚实边界）

### 12.1 命题 1：偏好扭曲 METRA 的无往返刷分性与度量收缩上界

**命题 1（Zero-Oscillation & Exponential Metric Compression）：**  
*在固定技能向量 $z$（$\|z\|_2=1$）下，若目标表征 $\phi_m$ 满足通路 B 约束 $\|\phi_m(s_{t+1}) - \phi_m(s_t)\|_2 \le w(B_j) = \epsilon_{\text{floor}} + (1 - \epsilon_{\text{floor}})\exp(-\alpha_{\text{warp}} D_j)$，而探索奖励 $r_t^M = (\phi_m(s_{t+1}) - \phi_m(s_t))^\top z$ 保持纯势能差分，则：（1）对任意状态空间闭环轨迹 $s_0 \to \dots \to s_K = s_0$，累积内在回报恒为 $\sum_{t=0}^{K-1} r_t^M = 0$（根除原地往返刷分与乘性符号反转）；（2）对长度为 $H$ 的片段 $B_j$，内在探索回报上界满足 $\sum_{t \in B_j} r_t^M \le H\big[\epsilon_{\text{floor}} + (1-\epsilon_{\text{floor}})e^{-\alpha_{\text{warp}} D_j}\big]$，随 $D_j$ 指数收缩至底噪水平。*

### 12.2 命题 2（v4.0 新增）：排名探索通路 A 对跨本体外观偏移的严格不变性

**命题 2（Morphological Offset Invariance of Rank-Based Exploration Channel A）：**  
*设 V-JEPA 2 及冻结投影头在目标新本体 $m$ 上产生任意满足单调保序的未知宏观外观偏移 $\Delta_{\text{morph}}(m)$（即所有片段的悲观原分被整体平移为 $m_j' = m_j + \Delta_{\text{morph}}(m)$，或经过任意严格单调递增变换 $g_m(m_j)$）。只要比较集合均来自同一目标本体近期批内探索片段 $\mathcal{B}_{\text{recent}}^{(m)}$，且截断阈值对应于目标批内自身相对标尺（或在未达绝对上限的冷启动全阶段 $m_j < m_{\text{cap}}$ 内），任意两个片段的批内分位排名严格满足：*
$$\rho_{\text{rank}}(m_i') \equiv \rho_{\text{rank}}(m_i), \qquad p_t'(z \mid k) \equiv p_t(z \mid k).$$
*从而通路 A 的技能采样优先级与前沿筛选在数学上对跨本体常量视觉偏移**完全免疫**。*

**诚实推论：** 该不变性严格依赖于“$\Delta_{\text{morph}}(m)$ 在同一新本体的不同动作间近似满足顺序保持”的假设。若某种新形态的视觉外观变化剧烈扭曲了不同动作之间的相对排序（非单调畸变），仍需依赖 `Track CoTracker3`（剥离外观）或 `Track FK` 弥补。

### 12.3 命题 3：两空间零模仿偏置与有界次优分解

**命题 3（Zero Imitation Bias & Suboptimality Decomposition）：**  
1. 当目标新硬件的替代实现 $\tau_{\text{new}}$ 在微观空间偏离源分布、但在投影宏观球面空间 $\mathcal{H}$ 内满足 $\text{dist}_{\mathcal{H}}(\bar{h}_{\tau_{\text{new}}}, \mathcal{H}_{\text{src},k}) \le \tau_k$ 且 $q_k^{\text{LCB}} \ge q_k^{\min}$ 时，有 $D(\tau_{\text{new}}) \equiv 0$ 与 $w(\tau_{\text{new}}) \equiv 1$，不施加任何向源关节动作坍缩的模仿偏置。
2. 当 $\lambda_m \le \lambda_{\max}$ 且真实人类累计缺口 $C_m^*(\pi)$ 与冻结模型估计 $\hat C_m(\pi)$ 在目标可达策略类 $\Pi_m$ 上的最大一致偏差不超过 $\epsilon$（SAC 优化误差为 $\delta$）时，学得策略相对真实正则化目标的次优差上界为 $2\lambda_{\max}\epsilon + \delta$。
*失效边界声明：* 该界不保证全局无条件收敛；当（i）目标可达集 $\mathcal{R}_m(\mathcal{H})$ 与冻结支持集无有效交集、（ii）所有 RPF 集成在某狭窄未见视觉伪影上发生相关性一致误判、或（iii）$\phi_m, \pi_m, \lambda_m$ 耦合引致强非平稳振荡时，方法可能退化并由 P2.5/P3 门禁如实暴露。

---

## 13. 基于 RTX 4090 (16GB) 实测的现实算力规划与 P0–P5 里程碑

### 13.1 关键超参数起点与硬件实测约束表

| 组件／参数 | 建议起点 | 依据与工程约束 |
|---|---|---|
| 冻结视觉骨干 | `facebook/vjepa2-vitl-fpc64-256`（FP16 + SDPA）；双视角 $256\times 256 \times 16$ 帧 | 实测本机 **RTX 4090 Laptop (16GB)** 推理占 ~6–8 GB 显存；每轮段末批量评估 96 块耗时 ~1–1.5 s（占总训练时间 15%–25%） |
| 轻量评审集成 | $E=5$，1 层语境 Attentive Pooling + 32 维球面 + Spectral Norm MLP + 锚定 `Pool(Z)` 的固定 RPF（$\gamma_p = 1.0$） | **全套离线缓存 + 5 成员训练 + P2.5 压测在本机约 15–30 分钟全部完成** |
| 校验与支持半径 | $\beta_{\text{unc}} \in \{0.5, 1.0, 2.0\}$（LOEO 定）；$\tau_k$ 取合法留出源样本 $K=5$ NN 余弦距离 95% 分位；$\eta_{\text{ood}} \in [0.5, 2.0]$ | 支持库构建在投影后 32 维 $\mathbb{S}^{31}$ 上，绝不直接在 1024 维原网格算 $K$-NN |
| 通路 A 探索注入 | $\tau_z = 0.25$，$\beta_{\text{nov}} = 0.5$，$\varepsilon_{\text{exp}} = 0.2$；$\sigma_{\min}=0.05, \sigma_{\max}=0.35$；人形 $p_{\text{branch}}: 0.4 \to 0$（前 50% 步线性归零） | 仅在训练前 50% 使用物理安全前沿重置；评估期 100% 从静态直立出发 |
| 通路 B & C 耦合 | $\epsilon_{\text{floor}} = 0.15$，$\alpha_{\text{warp}} = 3.0$；Warmup $N_{\text{warm}} = 20\%$ 总步数；$\lambda_0 = 0.2, \lambda_{\max} = 2.0, \delta_{\text{tol}} = 0.05$ | 保留轻量有界 $\lambda_{\max}$ 仅作克制型风格刹车，避免盖过探索信号 |
| 仿真与硬件选型 | Stage 1A：CPU `dm_control` + PyTorch；Stage 1B/2：**WSL2 下 MuJoCo Playground (MJX/Warp) + GPU 端 Learner** | **避坑声明**：16GB 笔记本显存运行重型 Isaac Lab + RTX 渲染易 OOM；务必走 WSL2 + Playground 且将 Learner 驻留 GPU |

**算力现实分级策略（严禁盲目硬跑 300 路无剪枝大表）：**
- **离线数据与裁判全套**（生成源多质量池 <1h + 渲染 1,500 片段 15 min + 离线 V-JEPA 2 缓存与 RPF 训校 20 min）：在单张 **RTX 4090 Laptop (16GB)** 上 **1 个工作日内 100% 可完成**。
- **在线主实验剪枝**：单张 16GB 笔记本足以跑通全部 Stage 0、Stage 1A 关键消融与 Stage 1B 先导；对于全量 Stage 1A/1B（Top 5 基线 $\times$ 6 配置 $\times$ 5 种子 = 150 次运行）及 Stage 2 人形并行矩阵，先完成 3 种子先导淘汰弱基线，再在实验室多卡服务器或云端 RTX 4090/A100 节点批量跑满 5 种子，且在 Playground 上严禁使用慢速 PyTorch CPU 单步循环。

### 13.2 带止损门槛的里程碑计划（P0–P5）

| 阶段 | 核心交付物 | 进入下一阶段的硬性门槛 |
|---|---|---|
| **P0：双形态 3+2 统一渲染与协同标台** | 集齐 **四足 3 训（`Go2 + Barkour vB + Go1`）→ 2 验（`ANYmal C + Unitree A1`）** 与 **人形 3 训（`H1 + Booster T1 + Berkeley Humanoid`）→ 2 验（`G1 + DMC Humanoid`）**；构建统一 MuJoCo 双视角 + 软掩码渲染器；3 人 HTTPS 协同标台就位 | 确认 3 源构型相机/背景完全统一；确认 `ANYmal C`、`Unitree A1`、`Unitree G1` 与 `DMC Humanoid` 零训练泄露 |
| **P1：底座复现与 V-JEPA 2 全量表征缓存** | 本地 MuJoCo 跑通 **`ANYmal C / Unitree A1`** 下 `METRA / LSD / CSD / DoDont` 及 **`G1 / DMC Humanoid`** 下 `BFM-Zero / METRA / DoDont`；全量抽取统一渲染片段 `V-JEPA 2` 网格与 `[8,16,16]` 软掩码 | 基线 USD 趋势可复现；确认双视角 `row=128` 对齐与软掩码零错位 |
| **P2：多构型一致性标注与冻结 `M4-v2` 评审团** | 3 人协同完成四足（v2.1 `1,230` 净对）与人形标定（均含 ~80% 同机型 + ~20% 跨机型桥接 + 主动加密）；训练 $E=5$ `M4-v2`（+ GRL + $\mathcal{L}_{\text{pref-equiv}}$ + $\mathcal{L}_{\text{BgInv}}$）并 LOEO 校准 | **开训前硬门槛**：在留出 `ANYmal C` & `Unitree A1`（以及人形 `G1` & `DMC`）离线轨迹上的 Zero-Shot 排序精度保持高位 |
| **P2.5：离线反 Hacking 压力测试（关键门禁）** | **跑任何目标 RL 前**，用视频域三类腐败 + 换肤/比例扰动 + 白盒对抗攻击检测冻结评审团（同步比对 `CoTracker3`） | 腐败与对抗样本稳定触发高 $D_j$（AUROC $> 0.95$），RPF 方差在 OOD 显著放大 |
| **P3：跨构型迁移先导验证与 RQ5 消融** | 本地 MuJoCo `Unitree A1` & `ANYmal C` 先导验证（对比单机型裁判 vs 3 构型一致性裁判 + 注入位置对照） | 证实多构型一致性模型跨本体排序稳定、v4.2 显著压低代理-真实背离 |
| **P4：全量 USD 基线对比与 RQ3 硬件特化** | **`ANYmal C/D` & `Unitree A1`** + 6 组动力学压力变体 $\times$ 5 种子，正面对比 **`METRA` / `LSD` / `CSD` / `OMoE` / `DoDont`**（可选 Isaac Lab 对照 **`D3`**） | 跑赢现有 USD 基线与手写启发式；在重/轻/X-膝/低扭矩构型呈现定量“微观偏移 + 宏观达标” |
| **P5：人形 3+2 验证与设定 V 对比** | **`H1 + Booster T1 + Berkeley` $\rightarrow$ `Unitree G1` & `DMC Humanoid`** 正面对标 **`BFM-Zero` / `UFO` / `GGSD` / `METRA` / `DoDont`** + `V-D4RL` / `CoTracker3` 对比 | 在严格留出 G1 与 DMC 上实现稳定多样技能发现并如实报告失效边界 |

---

## 14. 预期贡献与明确非目标

**拟争取的 ICML 核心贡献：**
1. **提出并验证“冻结 V-JEPA 2 + 三通路协同注入”的跨本体 USD 新范式**：解决单纯视觉奖励迁移动辄遭遇的 $\Delta_{\text{morph}}$ 漂移、藏腿作弊与算力瓶颈，在零目标标注回流与零关节模仿下实现高质量技能探索。
2. **揭示“探索端 vs. 度量端 vs. 奖励端”偏好注入的机理差异（RQ5）**：从理论（偏移不变排名与指数度量压缩）和消融实验证明探索雕塑与度量扭曲如何协同根除 Reward Hacking，并界定兜底奖励的适用边界。
3. **提供硬件特化（RQ3）与抗捷径冻结评估的完整开源可复现基准**：建立从 `< 25 GB` 开源数据源到 16GB 单卡可运行的标准化评测流程，给出真实跨机型与动力学极限下的成立条件与诚实失败边界。

**明确非目标：** 不宣称 V-JEPA 2 可在无人监督下零样本凭空定义人类审美；不宣称所有形态间完全不存在非单调外观畸变；不从单目视频直接恢复物理力矩与质量；不承诺零交互直接生成策略或真机无条件安全；不引入 Flow Matching 或强行跨越任意物种组合。

---

## 附录 A. 数据访问与小样本指纹（继承 v2.0 Tier A 并合并 v4.0 体量审计）

以下保留 2026-11-28 实测字节读取与 SHA-256 核验记录（Tier A），以及 2026-12-01 / 12-04 全网公开体量、结构与许可核验记录（Tier B）。原始第三方数据不随本提案直接再分发。

### A.1 直接可访问的样本与下载入口（Tier A）

| 资产 | 官方入口／样本 URL | 核验结果 |
|---|---|---|
| Unitree G1 连续动作 | [G1 walk1_subject1.csv](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/g1/walk1_subject1.csv) | 2,670,866 字节，7,840×36 |
| Unitree H1 对应动作 | [H1 walk1_subject1.csv](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/h1/walk1_subject1.csv) | 1,940,499 字节，7,840×26 |
| AMP trot | [trot0.txt](https://raw.githubusercontent.com/escontra/AMP_for_hardware/main/datasets/mocap_motions/trot0.txt) | 19,401 字节，33×61，Wrap |
| AMP pace | [pace1.txt](https://raw.githubusercontent.com/escontra/AMP_for_hardware/main/datasets/mocap_motions/pace1.txt) | 286,962 字节，492×61，Wrap |
| AMP hop/turn | [hopturn.txt](https://raw.githubusercontent.com/escontra/AMP_for_hardware/main/datasets/hopturn/hopturn.txt) | 52,721 字节，90×61，Wrap |
| Loco 历史小样本 | [v0.4.1 walk_straight.npz](https://raw.githubusercontent.com/robfiras/loco-mujoco/v0.4.1/loco_mujoco/datasets/quadrupeds/real/mini_datasets/walk_straight.npz) | 562,200 字节，1,500 帧、39 数组 |
| ExORL 四足 random | [官方 ZIP](https://dl.fbaipublicfiles.com/exorl/quadruped/random.zip) | 7,868,802,766 字节；仅范围读取目录与 2 个成员，校验 CRC |
| ExORL 其他来源 | [官方 download.sh](https://github.com/denisyarats/exorl/blob/main/download.sh) | 支持 `quadruped / walker / cheetah` 等域与 9 种探索算法 |
| 历史 Loco 整套数据 | [Zenodo 13737593](https://zenodo.org/records/13737593) | 已核对两个 quadruped ZIP：147,016,527 与 344,759,135 字节 |
| MQME 混合质量数据 | [作者发布的 Drive 归档](https://drive.google.com/file/d/1xvUv3LlrBzVJDhE3zk3W_e8mK9lv5ckU/view?usp=sharing) | 入口可定位；未验证全量归档 |
| DoDont 官方代码包 | [论文附录的 Drive 链接](https://drive.google.com/file/d/1tayXSno9dEPazH-m85fkYHk6f3KZEc5q/view?usp=sharing) | 访问受限，未取得代码；复现须标注“按论文实现” |
| XSkill 操作视频 | [kitchen.zip](https://xskill.cs.columbia.edu/data/kitchen.zip)、[real_kitchen_data.zip](https://xskill.cs.columbia.edu/data/real_kitchen_data.zip) | 官方入口已定位；非腿式运动主数据 |

注：ExORL `quadruped/random.zip` 目录含 10,000 个 NPZ 与 100 个 MP4，且视频名 `episode_000001.mp4` 与状态名 `episode_000000_1000.npz` 存在编号偏移，使用前须做严格版本与帧对齐审计。

### A.2 小样本 SHA-256 指纹

```text
Unitree G1 walk1_subject1.csv
68c7887438e94f1f3d9ebacd3a8ce59251a22c7b05129a0f5d7cacaedc48c28d

Unitree H1 walk1_subject1.csv
539586b61812dd8d0b4761aadd0ec76fbb5e4d820a51063b85d8ecc5a3ed9297

AMP trot0.txt
1c87e643e88c0730575884593bc6bee22815924eac09232d67e2eeb7d044d231

AMP pace1.txt
b848f2ddb0ff48a845d7b3856e9cd9149af5963458953fa7396636c458021016

AMP hopturn.txt
f9e20eb3641005fa83062bb249bdd6272bbf439d13ed951f656b35ba004ad508

Loco v0.4.1 walk_straight.npz
e631a248c45bbc182392147ad38b0c62ab8eac81fc212605ccdf04b7a1a421db

ExORL video/episode_000001.mp4 — 402,282 bytes
6087ff71d1e82c692a769970185b48606c40222e898bc1f4ab2ee12390ec2e56

ExORL buffer/episode_000000_1000.npz — 782,086 bytes
5d8b940cd720814c5d3ab59801862597e34348c994dff28e1035d408505bbb96
```

### A.3 许可边界记录

| 来源 | 核验许可信息 | 对本项目的发布要求 |
|---|---|---|
| Unitree LAFAN1 衍生数据 | 代码 MIT，上游 LAFAN1 为 CC BY-NC-ND 4.0 | 不得称“MIT 动作数据”；默认不直接随论文分发衍生视频 |
| LAFAN1 原始 | 软件与数据条款分开；源动作 CC BY-NC-ND 4.0 | 保留 take 与来源 ID，发布下载脚本与标签而非原始包 |
| 历史 Loco Zenodo 13737593 | [API 元数据](https://zenodo.org/api/records/13737593) 为 CC BY-ND 4.0 | 不可与新版条款混用或忽略 ND（禁止衍生再分发） |
| 当前 Loco HF 数据 | 数据卡 CC BY-NC-ND 4.0；代码 MIT | 分版本独立台账记录 |
| AMP_for_hardware | 根代码 BSD 3-Clause；上游犬类 mocap 含 AI4Animation CC BY-NC 4.0 | 不假设运动文件自动遵循 BSD |
| ExORL | 代码 MIT / DeepMind Apache 2.0；S3 数据未见独立授权文件 | 仅引用官方下载入口，不打包再分发 |
| FLD motions | 未核验运动文件独立许可 | 不作无条件再分发依赖 |

### A.4 全网新增可访问数据集体量与许可台账（Tier B，2026-12-04 核验更新）

| 索引 | 数据集与公开入口 | 实测体量与结构明细 | 核验许可条款 | 在本提案中的用途 |
|---|---|---|---|---|
| **[D14]** | **100STYLE**（[Zenodo 8127870][D14] / [主页](https://ianmason.ai/100style/) / [HF GLB](https://huggingface.co/datasets/codepawl/100style-glb) / [Retarget](https://github.com/orangeduck/100style-retarget)） | **1.4 GB 压缩**（解压 **3.2 GB**），BVH，400万+帧、100 种步态风格 | **CC-BY-4.0** | Track 1 风格偏好反转主池；经 `[C15]` 离线定向至 H1 |
| **[D15]** | **kine2go**（[HF `MIMUW-Robotics/kine2go`][D15]） | **31.4 GB**，41 个参考动作 $\times$ 20 路扰动 = 820 rollout（`motion.npy` / `traj.pkl` / `.mp4` / `.pt`） | `multi-license-see-card` | **Stage 1B 四足源池**（建议按 clip 子集拉取） |
| **[D16]** | **go2_object_approach_v1**（[HF `dancher00/go2_object_approach_v1`][D16]） | LeRobot Parquet 遥测 + 基座速度 + H.264 前视视频 | HF 公开数据卡 | Stage 1B / Track 2 实操接近-停止参照 |
| **[D17]** | **MoCapAct**（[GitHub `microsoft/MoCapAct`][D17] / HF `microsoft/mocapact-data`） | 全量 657 GB；**`sample/small.tar.gz` 2.88 GB**，`all/small` 46 GB（HDF5 + 专家 `.pt`） | **代码 MIT / 数据 CDLA-Permissive-2.0** | 只拉 `sample/small` 或单分卷作物理人形对比池 |
| **[D18]** | **OGBench**（[Berkeley 镜像][D18] / [GitHub `seohongpark/ogbench`][C12]） | `antmaze` **23–230 MB**；`humanoidmaze` **102 MB–2.0 GB** | MIT / 开源数据镜像 | Stage 0/2 源端非最优导航轨迹补池 |
| **[D19]** | **V-D4RL**（[HF `conglu/vd4rl`][D19] / [GitHub](https://github.com/conglu1997/v-d4rl)） | 全量 **33.2 GB**（`multitask` 7.74 GB；64px `.npz` / 84px `.hdf5`） | 公开科研基准数据 | **设定 V 真视觉跨质量排序评测主力池** |
| **[D20]** | **Minari**（[GitHub `Farama-Foundation/Minari`][D20]） | 标准化离线 RL 集合（HF 原生拉取，几百 MB 级） | MIT | 轻量环境与管线调试备选 |
| **[D21]** | **Uni-RLHF**（[项目主页][D21] / [Offline RLHF](https://github.com/pickxiguapi/Clean-Offline-RLHF)） | 平台代码在 GitHub（轻量）；~15M 步原始轨迹视频在 Google Drive | 开源研究平台 | **直接复用 Vue/Flask 标注平台完成一次性人工比较** |
| **[D22]** | **G1 / Humanoid 扩展定向池**（[HF `openhe/g1-retargeted-motions`][D22] / HF `USC-PSI-Lab/Humanoid-X`） | `g1-retargeted` 仅 **174 个 `.pkl`**（含 113 条 ACCAD 动作） | MIT（注意上游 ACCAD/Motion-X 非商用条款隔离） | 轻量扩充人形 take 多样性备选 |

---

## 附录 B. 代码与开源视觉模型复用台账

| 仓库／模型 | 访问与许可状态 | 可复用组件与移植改造点 |
|---|---|---|
| [METRA][C01] | 官方源码可读（MIT / 上游 garage 保留文件头） | PyTorch 探索表征、对偶与 SAC；核心修改 `iod/metra.py` 隔离 `_update_rewards`、接入偏好扭曲 Lipschitz 上界 $w(B_j)$ 与三通路注入 |
| [Preference Transformer][C02] | 官方源码可读（MIT） | 时序偏好基准对照与 BT 损失结构参考 |
| [BPref][C03] | 官方源码可读（MIT） | 离线偏好比较格式与分段数据管线 |
| [X-RLHF / xpref][C04] | 链接可定位，源码读取待完成 | 依据 RLC 2024 论文按冻结设定复现参照基线 |
| [Google XIRL][C05] | 官方源码可读（Apache 2.0） | 视频表征对比参照 |
| [CDP][C06]、[HaSD][C07] | 官方仓库可定位，根许可待核 | 依据 AAMAS 论文实现冻结对比适配版 |
| [PEAC / CEURL][C08] | 官方源码可读（MIT） | 复用 DMC 质量/阻尼参数化变体生成脚本，剥离多本体策略预训练 |
| [Menagerie][C09]、[Playground][C10] | 官方模型/代码可访问（Apache 2.0） | **WSL2 下主力 GPU 仿真环境**；强制替换为残差 PD 动作空间并删除自带速度追踪奖励 |
| [AMP_for_hardware][D03]、[FLD][R09] | 可读（AMP BSD 3-Clause；FLD 许可待细核） | 分别作为强运动先验与插值跟踪参照，独立环境运行 |
| [URMA][R19] | 可读（MIT） | 参考跨本体通用关节/足部观测与 Set 编码思路 |
| [RL-VLM-F][R11]、[RoboCLIP][R12] | 入口可访问，根许可待核 | 离线在同批 1,000 对源视频上蒸馏轻量化 VLM 评价头作公平强基线 |
| [Uni-RLHF-Platform][C11] | 官方源码可访问（2026-12-01 核对） | **直接复用 Vue/Flask 多反馈比较标注界面** |
| [OGBench][C12] / [Minari][C13] / [MoCapAct][C14] | 官方源码可访问（MIT） | 离线多质量轨迹读取与物理回放生成 |
| [GMR (`robrosinc/GMR`)][C15] | 官方源码可访问（另见 `[D13]`） | 离线将 `100STYLE` 动作批量重定向至源本体 H1 |
| **[V-JEPA 2][C16]** | 官方源码与 `transformers` 权重公开可读（`facebook/vjepa2-vitl-fpc64-256`） | **v4.0 核心冻结视觉运动底座**：双视角 16 帧 Cache-Once 提取 2,048 维时空网格 |
| **[CoTracker3][C17]** | 官方源码与 `torch.hub` 权重公开可读（`facebook/cotracker3`） | **无外观干扰视觉对照轨道**：提取前景稠密像素轨迹与遮挡掩码 |
| **[GVHMR][C18]** | 官方源码可读（SIGGRAPH Asia / TPAMI） | 用于野生人类单目 RGB 源视频世界重力系 3D 骨架升维对照 |

---

## 附录 C. 参考文献与官方数据／代码索引

### C.1 研究文献

- **R01. Do’s and Don’ts: Learning Desirable Skills with Instruction Videos.** NeurIPS 2024；[全文][R01]；[项目](https://mynsng.github.io/dodont/)。
- **R02. Controlled Diversity with Preference: Towards Learning a Diverse Set of Desired Skills（CDP）.** AAMAS 2023；[会议全文][R02]；[arXiv 2303.04592](https://arxiv.org/abs/2303.04592)。
- **R03. Human-Aligned Skill Discovery: Balancing Behaviour Exploration and Alignment（HaSD）.** AAMAS 2025；[全文][R03]。
- **R04. Representation Alignment from Human Feedback for Cross-Embodiment Reward Learning from Mixed-Quality Demonstrations.** Mattson、Aribandi、Brown，RLC/RLJ 2024；[会议全文][R04]；[arXiv](https://arxiv.org/abs/2408.05610)；[项目与数据入口](https://sites.google.com/view/cross-irl-mqme/home)。
- **R05. METRA: Scalable Unsupervised RL with Metric-Aware Abstraction.** ICLR 2024；[会议页][R05]。
- **R06. Preference Transformer: Modeling Human Preferences using Transformers for RL.** ICLR 2023；[论文][R06]。
- **R07. XIRL: Cross-embodiment Inverse Reinforcement Learning.** CoRL 2021，PMLR 2022；[会议页][R07]。
- **R08. XSkill: Cross Embodiment Skill Discovery.** CoRL 2023；[会议页][R08]；[代码](https://github.com/real-stanford/xskill)。
- **R09. FLD: Fourier Latent Dynamics for Structured Motion Representation and Learning.** ICLR 2024；[论文][R09]；[项目与 fallback 说明](https://sites.google.com/view/iclr2024-fld/home)。
- **R10. PEAC: Unsupervised Pre-training for Cross-Embodiment Reinforcement Learning.** NeurIPS 2024；[会议页][R10]。
- **R11. RL-VLM-F: Reinforcement Learning from Vision Language Foundation Model Feedback.** ICML 2024；[会议页][R11]。
- **R12. RoboCLIP: One Demonstration is Enough to Learn Robot Policies.** NeurIPS 2023；[会议页][R12]。
- **R13. PEBBLE: Feedback-Efficient Interactive Reinforcement Learning via Relabeling Experience and Unsupervised Pre-training.** ICML 2021；[会议页][R13]。
- **R14. Criteria for dynamic similarity in bouncing gaits.** Bullimore 与 Donelan，Journal of Theoretical Biology，2008；[作者存档全文][R14]。
- **R15. Deep Reinforcement Learning from Human Preferences.** Christiano 等，NeurIPS 2017；[会议全文][R15]。
- **R16. Discovering Policies with DOMiNO: Diversity Optimization Maintaining Near Optimality.** 2022；[论文][R16]。
- **R17. Adversarial Motion Priors Make Good Substitutes for Complex Reward Functions.** Escontrela 等，IROS 2022；[论文][R17]；[作者项目](https://xbpeng.github.io/projects/AMP_Locomotion/)。
- **R18. Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping.** Ng、Harada、Russell，ICML 1999；[作者存档全文][R18]。
- **R19. One Policy to Run Them All: an End-to-end Learning Approach to Multi-Embodiment Locomotion（URMA）.** CoRL 2024，PMLR 2025；[会议页][R19]。
- **R20. CrossBFM.** 2026；[官方项目][R20]。
- **R21. BFM-Zero.** ICLR 2026；[官方仓库][R21]。
- **R22. PHASOR.** 2026；[作者公开论文列表][R22]。
- **R23. Morphology-Conditioned World Model for Cross-Embodiment Quadrupedal Locomotion（QWM）.** 2026；[作者项目][R23]。

另持续追踪近期匿名投稿 *Learning Which Changes Matter: Preference-Conditioned Skill Discovery*（[OpenReview](https://openreview.net/forum?id=pgXNS4eMwy)），在检索范围受限时不做排他性首创断言。

### C.2 数据与模型资产

- **D01.** [Unitree LAFAN1 Retargeting Dataset][D01]。
- **D02.** [LocoMuJoCo 历史数据，Zenodo 13737593][D02]。
- **D03.** [AMP_for_hardware 数据与实现][D03]。
- **D04.** [ExORL 官方仓库与下载机制][D04]。
- **D05.** [MQME / Cross-IRL-MQME 项目][D05]。
- **D06.** [LAFAN1 原始数据与许可][D06]。
- **D07.** [PHUMA 公开数据卡][D07]。
- **D08.** [LocoMuJoCo 当前数据说明][D08]；[HF 数据卡](https://huggingface.co/datasets/robfiras/loco-mujoco-datasets)。
- **D09.** [AI4Animation][D09]。
- **D10.** [AMASS][D10]；[许可入口](https://amass.is.tue.mpg.de/license.html)。
- **D11.** [MuJoCo Menagerie 模型集合][D11]。
- **D12.** [Motion247 数据卡][D12]；待审计备选。
- **D13.** [GMR 人形重定向工具][D13]。
- **D14.** [100STYLE 风格运动捕捉数据集，Zenodo 8127870][D14]。
- **D15.** [MIMUW-Robotics/kine2go 四足运动与扰动数据集][D15]。
- **D16.** [go2_object_approach_v1 四足遥操作数据集][D16]。
- **D17.** [MoCapAct 人形物理 rollout 与专家库][D17]。
- **D18.** [OGBench 离线轨迹镜像][D18]。
- **D19.** [V-D4RL 像素级离线控制数据集][D19]。
- **D20.** [Minari 离线 RL 标准库][D20]。
- **D21.** [Uni-RLHF 众包偏好平台与数据集][D21]。
- **D22.** [G1 / Humanoid 扩展定向数据集][D22]。

### C.3 实现与开源视觉底座入口

- **C01.** [METRA 官方实现][C01]；关键文件 `iod/metra.py`。
- **C02.** [Preference Transformer 官方实现][C02]。
- **C03.** [BPref][C03]。
- **C04.** [X-RLHF / xpref 作者链接][C04]；源码读取待完成。
- **C05.** [Google Research XIRL][C05]。
- **C06.** [CDP 作者实现][C06]。
- **C07.** [HaSD 作者实现][C07]。
- **C08.** [PEAC / CEURL][C08]。
- **C09.** [MuJoCo Menagerie][C09]。
- **C10.** [MuJoCo Playground][C10]。
- **C11.** [Uni-RLHF-Platform 标注平台][C11]。
- **C12.** [OGBench 官方实现][C12]。
- **C13.** [Minari 官方实现][C13]。
- **C14.** [MoCapAct 官方实现][C14]。
- **C15.** [GMR (`robrosinc/GMR`) 通用运动重定向框架][C15]。
- **C16.** [V-JEPA 2 官方仓库 (`facebookresearch/vjepa2`)][C16]。
- **C17.** [CoTracker3 官方仓库 (`facebookresearch/co-tracker`)][C17]。
- **C18.** [GVHMR 官方仓库 (`zju3dv/GVHMR`)][C18]。

[R01]: https://arxiv.org/html/2406.00324v2
[R02]: https://aamas.csc.liv.ac.uk/Proceedings/aamas2023/pdfs/p1135.pdf
[R03]: https://arxiv.org/html/2501.17431v1
[R04]: https://rlj.cs.umass.edu/2024/papers/RLJ_RLC_2024_228.pdf
[R05]: https://proceedings.iclr.cc/paper_files/paper/2024/hash/516593a423838642a2eb4e9c5b9c7f44-Abstract-Conference.html
[R06]: https://arxiv.org/abs/2303.00957
[R07]: https://proceedings.mlr.press/v164/zakka22a.html
[R08]: https://proceedings.mlr.press/v229/xu23a.html
[R09]: https://arxiv.org/abs/2402.13820
[R10]: https://proceedings.nips.cc/paper_files/paper/2024/hash/62203a74e233e933b160711e791e1a02-Abstract-Conference.html
[R11]: https://proceedings.mlr.press/v235/wang24bn.html
[R12]: https://proceedings.neurips.cc/paper_files/paper/2023/hash/ae54ce310476218f26dd48c1626d5187-Abstract-Conference.html
[R13]: https://proceedings.mlr.press/v139/lee21i.html
[R14]: https://www.sfu.ca/locomotionlab/assets/criteriafordynsim2008.pdf
[R15]: https://proceedings.neurips.cc/paper_files/paper/2017/file/d5e2c0adad503c91f91df240d0cd4e49-Paper.pdf
[R16]: https://arxiv.org/abs/2205.13521
[R17]: https://arxiv.org/abs/2203.15103
[R18]: https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf
[R19]: https://proceedings.mlr.press/v270/bohlinger25a.html
[R20]: https://dotandung.github.io/crossbfm/
[R21]: https://github.com/LeCAR-Lab/BFM-Zero
[R22]: https://jhkim-snu.github.io/
[R23]: https://modanesh.github.io/papers/qwm/
[D01]: https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset
[D02]: https://zenodo.org/records/13737593
[D03]: https://github.com/escontra/AMP_for_hardware
[D04]: https://github.com/denisyarats/exorl
[D05]: https://sites.google.com/view/cross-irl-mqme/home
[D06]: https://github.com/ubisoft/ubisoft-laforge-animation-dataset
[D07]: https://huggingface.co/datasets/DAVIAN-Robotics/PHUMA
[D08]: https://loco-mujoco.readthedocs.io/en/latest/user_guide/datasets.html
[D09]: https://github.com/sebastianstarke/AI4Animation
[D10]: https://amass.is.tue.mpg.de/
[D11]: https://github.com/google-deepmind/mujoco_menagerie
[D12]: https://huggingface.co/datasets/Motion247/Motion247
[D13]: https://github.com/YanjieZe/GMR
[D14]: https://zenodo.org/records/8127870
[D15]: https://huggingface.co/datasets/MIMUW-Robotics/kine2go
[D16]: https://huggingface.co/datasets/dancher00/go2_object_approach_v1
[D17]: https://github.com/microsoft/MoCapAct
[D18]: https://rail.eecs.berkeley.edu/datasets/ogbench/
[D19]: https://huggingface.co/datasets/conglu/vd4rl
[D20]: https://github.com/Farama-Foundation/Minari
[D21]: https://uni-rlhf.github.io/
[D22]: https://huggingface.co/datasets/openhe/g1-retargeted-motions
[C01]: https://github.com/seohongpark/METRA
[C02]: https://github.com/csmile-1006/PreferenceTransformer
[C03]: https://github.com/rll-research/BPref
[C04]: https://github.com/anurag-src/xpref
[C05]: https://github.com/google-research/google-research/tree/master/xirl
[C06]: https://github.com/HussonnoisMaxence/CDP
[C07]: https://github.com/HussonnoisMaxence/HaSD-AAMAS
[C08]: https://github.com/thu-ml/CEURL
[C09]: https://github.com/google-deepmind/mujoco_menagerie
[C10]: https://github.com/google-deepmind/mujoco_playground
[C11]: https://github.com/pickxiguapi/Uni-RLHF-Platform
[C12]: https://github.com/seohongpark/ogbench
[C13]: https://github.com/Farama-Foundation/Minari
[C14]: https://github.com/microsoft/MoCapAct
[C15]: https://github.com/robrosinc/GMR
[C16]: https://github.com/facebookresearch/vjepa2
[C17]: https://github.com/facebookresearch/co-tracker
[C18]: https://github.com/zju3dv/GVHMR
