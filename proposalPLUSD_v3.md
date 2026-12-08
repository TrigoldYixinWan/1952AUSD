# Pessimistic Evaluative Metric Warping: Frozen Cross-Embodiment Preference Abstractions for Embodiment-Specific Skill Discovery

## 悲观评价度量扭曲：面向硬件特化技能发现的冻结跨本体偏好抽象

**研究提案 v3.0（ICML 定向重构版） · 2026-12-01**  
**性质：**经过文献、代码入口与数据小样本复核的研究设计；尚无本方案的训练结果。  
**关键词：**跨本体奖励迁移、两空间不对称保守、偏好扭曲度量探索、防 Reward Hacking、硬件特化技能发现。

---

## 摘要

跨本体机器人学习通常依赖策略、潜空间动作或参考轨迹的直接迁移。然而，当目标机器人在质量分布、肢体尺度、扭矩上限或负载对称性上与源本体显著不同时，源轨迹往往不再可行或不再最优。本文考察一个更具迁移韧性的命题：**能否从一次性获取的同类机器人运动档案及人类偏好反馈中，学习一个冻结的、具有语境条件的时间评价接口，在未来新本体上不重新标注、不更新偏好模型、不模仿源关节轨迹的前提下，仅通过目标自身的强化学习交互，发现既符合人类审美/质量偏好又适配自身动力学的新颖多样技能？**

这一设定的核心科学障碍是**冻结评价器的分布外悖论（The Frozen-Evaluator OOD Paradox）**：一方面，冻结奖励模型在无监督技能发现（USD）的强探索驱动下极易遭遇严重的 Reward Hacking——策略只需钻入评价器不认识的怪异姿态（OOD），即可逃避惩罚或利用线性特征外推骗取高分；另一方面，若照搬传统离线 RLHF 的全局保守正则（如强迫动作或状态分布贴近源数据），又会扼杀新硬件发明替代性控制实现（硬件特化）的自由度。

为打破这一悖论，本提案提出**两空间不对称保守原则（Asymmetric Conservatism Across Two Spaces）**与**悲观评价度量扭曲（Pessimistic Evaluative Metric Warping）**框架：在去除了本体专属控制细节的**宏观评价空间** $\mathcal{H}$ 内保持严格悲观保守，而在底层的**微观控制实现空间** $\mathcal{S}_m \times \mathcal{A}_m$ 内保持完全开放。具体由三个协同机制实现：
1. **有界宏观抽象与离线反捷径护栏**：在尺度归一化与统一观测口径之上构建单位球面有界、谱归一化的轻量时序评价集成（Ensemble），并仅在抽象特征空间执行程序化腐败暴露（OOD Exposure）以提前封堵抖动、滑步、相位断裂等 RL 投机捷径；
2. **悲观下置信界（LCB）缺口与支持半径平滑拉回**：废除“低置信度放行惩罚”的漏洞，改用参考锚定效用差的集合下置信界与校准死区外支持距离惩罚共同构造片段级质量缺口 $D_j$；
3. **偏好扭曲度量探索与有界拉格朗日约束**：将 $D_j$ 嵌入目标 METRA 表征 $\phi_m$ 的 Lipschitz 度量上界中，按指数因子压缩低质量或宏观 OOD 区域的探索度量容量，同时保持策略内在探索回报为严格的势能差分以根除往返刷分与符号反转，并配合每回合随机相位切片及有界对偶乘子 $\lambda_m \in [0, \lambda_{\max}]$。

实验将主叙事聚焦于具有**偏好反转特性的主动运动风格/质量语境**（避免手写物理惩罚即可替代的常规站走控制），采用分阶段平台验证（高吞吐参数化运动家族先行验证核心机制与全量消融，再向 Unitree G1/H1 扩展），并与手写生物力学启发式、冻结基础模型（VLM/RoboCLIP）、v2.0 消融版本及强迁移/跟踪基线进行严格对照，公开成功条件及全部失败边界。

---

## 1. 本轮重构的关键决定（v2.0 $\rightarrow$ v3.0 升级对照）

本版保留 v2.0 全部学术诚实度边界与文献/数据核验结论，并针对 ICML 审稿核心关切（算法洞见聚焦度、OOD 逃逸漏洞、主设定必要性及工程可行性）进行系统性重构：

| 维度 | v2.0 设定 | v3.0 决定 | 核心动机与防 Hacking 理由 |
|---|---|---|---|
| **核心命题与新颖性定位** | 三个组件围绕迁移命题；偏重流程设计与工程防漏 | 聚焦**“冻结评价 OOD 悖论”**与**两空间不对称保守原则** | 将分散的工程修复提炼为单一尖锐的 ML 算法洞见：宏观评价保守 $\mathcal{H}$ 与微观实现开放 $\mathcal{S}_m \times \mathcal{A}_m$ 的解耦 |
| **Unknown / OOD 处理** | $D_j = \sum_k g_{jk}\,c_k(B_j)\,d_k(B_j)$；低置信度 $c_k \to 0$ 时惩罚归零 | **Ensemble LCB 缺口 $d_k^{\text{LCB}}$ + 校准死区支持拉回 $d_k^{\text{ood}}$** | 堵死“跑进 Unknown 即可免费白嫖 METRA 回报”的合谋漏洞；在支持半径 $\tau_k$ 内保持零模仿偏置，半径外提供不饱和梯度 |
| **METRA 与偏好的耦合** | $\phi_m$ 按原始 METRA 无差别更新；策略层加固定权重 $-\lambda D_j$ | **偏好扭曲 Lipschitz 度量** $\|\Delta\phi_m\|_2 \le w(B_j)$ + **有界对偶乘子** $\lambda_m \in [0, \lambda_{\max}]$ | 抽干坏姿态和 OOD 区域的探索容量，避免策略“交小额固定罚款买断高探索回报”；保留势能差分以严格禁止 `(+a, -a)` 往返刷分 |
| **离线反捷径与表征有界** | 无界 $h_B$；无针对 RL 典型投机行为的离线边界暴露 | **单位球面归一化 $\|h_B\|_2=1$ + 谱归一化** + **离线抽象特征腐败暴露** | 封死线性特征外推骗分；不采新机器人轨迹、不增人类标注，仅靠抽象序列腐败提前堵死高频抖腿、滑步、怪姿捷径 |
| **语境设计与主叙事聚焦** | 将五阶段 FSM（站立/启动/稳态/转换/停止）与偏好反转混作主线 | **Track 1（主叙事）：主动运动风格/质量偏好反转语境**；Track 2（可选扩展）：五阶段 FSM + 探索门控 $\gamma_{\text{exp}}(k)=0$ | 彻底消除 `站立/停止` 与 METRA 位移探索的直接对冲；证明人类偏好在难以公式化的定性风格上相对手写 $b_t$ 与 VLM 的不可替代性 |
| **切片边界与数据/平台推进** | 固定对齐非重叠块；直接规划 540M 步人形全量矩阵并依赖 LAFAN1 | **回合随机相位偏移切片** $t_0 \sim \text{Uniform}\{0,\dots,H-1\}$；明确多质量离线源负样本池；**两阶段平台推进** | 消除块尾固定位置“装模作样”投机；补齐 LAFAN1 缺乏低质量负例的缺口；先在高吞吐参数化家族完成 5 种子机制验证再扩至 G1/H1 |

**保留全部研究约束：**固定源离线档案；一次性离线标注与评价模型训练；不让源机器人重新训练或为修复缺陷而采集反事实新动作；目标机器人从零独立学习自己的策略、价值函数、探索表征 $\phi_m$ 及自适应标量乘子 $\lambda_m$；绝对不把目标机器人的新行为送回人类修改冻结评价模型；暂不引入 Flow Matching。

---

## 2. 问题定义、两空间不对称原则与可证伪假设

### 2.1 数据、交互与冻结权限边界

设机器人配置为 $m \in \mathcal{M}$，对应底层动力学 $P_m(s'|s,a)$。源离线档案为固定动作集合 $\mathcal{D}_{\text{src}}$，目标机器人来自未参与偏好训练的配置集合 $\mathcal{M}_{\text{tgt}}$。允许已知目标的运动学模型（URDF/MJCF）、关节限制及物理仿真接口；“未知本体”指没有该配置的成功运动示范或人类偏好训练数据，不代表连身体拓扑也未知。

| 信息／对象 | 离线源阶段 | 新目标在线阶段 |
|---|---|---|
| 源视频、已有离线轨迹与程序化特征腐败 | 可用于训练与校准（腐败不送人类） | 只读（仅保存冻结支持集 $\mathcal{H}_{\text{src},k}$ 与参考集 $\mathcal{A}_k$） |
| 人类语境、比较偏好与合格参考标签 | 一次性离线建立 | 绝对不追加、不回流重训 |
| 特征提取器 $C$、集成编码器 $E_\psi^{(e)}$、偏好头 $R_\psi^{(e)}$ | 训练与源验证集校准 | **完全冻结**（保存权重与统计哈希） |
| 温度 $T_k$、参考阈值 $q_k^{\min}$、支持半径 $\tau_k$、$\beta_{\text{unc}}$ | 仅用独立源验证集确定 | 不用目标交互或目标人工标签重定标 |
| 目标本体状态与在线交互轨迹 | 不用于源偏好训练 | 用于训练 $\phi_m$、策略 $\pi_m$、critic 及更新有界对偶乘子 $\lambda_m$ |
| 目标策略、价值函数与 METRA 表征 | 无需跨本体预训练 | 从随机初始化独立学习 |
| 目标成功轨迹／参考策略 | 不要求 | 仅增强信息参照基线可用，必须单列 |
| 目标人工评价 | 不用于训练或调参 | 仅用于冻结实验结束后的最终盲评 |

严格定义本问题为**冻结偏好引导的跨本体无监督技能发现（Frozen Preference-Guided Cross-Embodiment USD）**，而非纯无监督学习或零样本策略迁移。主研究范围为同一形态家族内（如不同动力学/尺度参数的四足族，或 G1/H1 类双足人形族）的参数与本体外推；跨足数、四足到人形的跨物种泛化不作为必要承诺。

### 2.2 两个空间与两空间不对称保守原则

本方案严格区分两个数学空间：

1. **宏观评价空间 $\mathcal{H} \subset \mathbb{S}^{d_h - 1}$（跨本体共享、完全冻结）：**
   通过尺度与观测口径规范化映射 $C(o_{t:t+H})$ 剥离原本体关节索引、电机力矩与机器人 ID 后，由集成时序编码器映射到单位超球面：
   $$h_B^{(e)} = \frac{E_\psi^{(e)}(C(o_{t:t+H}))}{\|E_\psi^{(e)}(C(o_{t:t+H}))\|_2} \in \mathbb{S}^{d_h-1}, \qquad U_\psi^{(e)}(B, k) = R_\psi^{(e)}(h_B^{(e)}, k), \quad e=1,\dots,E.$$
   该空间只保留人类评价可见运动质量与风格所需的宏观协调、姿态平衡、重心推进趋势与周期/瞬态特征。

2. **微观实现空间 $\mathcal{S}_m \times \mathcal{A}_m$ 与本体专属探索潜空间 $\Phi_m$（目标专属、完全开放）：**
   $$\phi_m : \mathcal{S}_m \to \mathbb{R}^{d_\phi}, \qquad \pi_m\big(a \mid s_m,\, z,\, \text{history},\, k\big).$$
   目标策略和 critic 仍读取自身完整本体状态 $s_m$ 进行闭环动力学控制；$\phi_m$ 刻画该硬件自身的技能多样性进展。两者不要求同维，也不要求与 $h_B$ 逐坐标对应。

**核心设计公理——两空间不对称保守原则：**
> 冻结评价的保守性只能施加在**宏观评价空间 $\mathcal{H}$** 上（惩罚集成认知分歧与支持半径 $\tau_k$ 之外的宏观怪异轨迹），而对从 $\mathcal{S}_m \times \mathcal{A}_m \to \mathcal{H}$ 的**多对一原像（即微观关节角、接触力分配、相位差与步态对称性等实现路径）不设任何 KL 或轨迹模仿约束**。只要新硬件在宏观空间 $\mathcal{H}$ 中处于受支持且低分歧的合格流形内，无论它采取何种未曾在源数据中出现过的物理控制策略，都应当被允许并受 METRA 鼓励。

### 2.3 核心研究问题（RQ1–RQ4）与可证伪标准

| 问题 | 正面支持证据 | 明确的反面/证伪结果 |
|---|---|---|
| **RQ1：抗捷径的宏观偏好充分性** | 在留出源 take、未见本体及视角/特征扰动上保持比较排序准确率；同时对程序化腐败轨迹（抖腿、滑步、怪姿）稳定触发高缺口 $D_j$ | 排序准确率高，但面对无物理意义的抽象特征腐败仍给出高分，或在未见动力学下无法区分人类明确排斥的行为 |
| **RQ2：抑制 Reward Hacking 的迁移增益** | 相比 v2.0（$c_k d_k$ + 未扭曲 METRA）及无偏好 METRA，相同交互/标注预算下**独立盲评合格技能覆盖度提高**，且代理分数与盲评/物理质量的背离度（Proxy-vs-True Divergence）显著收窄 | 模型得分 $q_k^{\text{LCB}}$ 持续升高，但独立盲评质量或物理指标同步下降（即发生 Reward Hacking） |
| **RQ3：硬件特化替代实现（核心卖点）** | 在低扭矩、重躯干、长腿、非对称负载等**源轨迹直接跟踪崩溃或严重退化**的目标配置上，目标本体涌现出关节/相位统计显著偏离源分布、但宏观 $\mathcal{H}$ 合格且物理稳健的新技能 | 只能低效复现源步态并在约束处持续失稳，或者被迫退化为完全依赖模仿的保守姿态 |
| **RQ4：学习型语境偏好的不可替代性** | 在具备偏好反转的定性风格语境（Track 1）中，显著优于（a）手写生物力学启发式 $+ b_t$、（b）冻结 VLM/RoboCLIP 零样本打分，以及（c）等容量平坦时序偏好模型 | 若手写启发式或冻结 VLM 在盲评与多样性上已打平，或平坦时序模型在偏好反转上等价，则必须收缩相应创新主张 |

---

## 3. 文献定位与核心差异（ICML 审稿防线）

### 3.1 最直接前作与边界界定

| 工作 | 已有贡献／可借鉴部分 | 本提案的本质差异与额外回答 |
|---|---|---|
| **DoDont**，NeurIPS 2024 [R01] | 冻结视觉转移二分类器乘性调制 METRA 探索奖励 | 我们证明乘性调制在带符号 $r_M$ 上存在符号反转漏洞，且不具备跨本体尺度/语境条件能力；改用宏观悲观 LCB 缺口扭曲 METRA 度量 |
| **CDP**，AAMAS 2023 [R02] | 偏好决定探索区域；奖励网络隐层作为技能表征 | 不将“抽象偏好表征”本身列为新贡献；聚焦于**冻结后跨未见动力学的 OOD 防护与延迟特化** |
| **HaSD**，AAMAS 2025 [R03] | 联合偏好奖励与距离型多样性目标 | 指出“简单相加 + 固定探索度量”会诱发探索回报买断偏好罚款；提出度量扭曲耦合与有界对偶控制 |
| **X-RLHF / MQME**，RLC 2024 [R04] | 混合质量、混合本体视频奖励表征对齐与留出迁移 | 原工作侧重任务回报衍生标签与操作环境；本方案解决强探索 USD 下的**真人类/定性偏好冻结迁移防 hacking** |
| **METRA**，ICLR 2024 [R05] | 基于 Wasserstein/时间可达性度量的无监督技能发现 | 修改其表征 Lipschitz 约束上界为偏好敏感函数 $w(B_j)$，在保持纯势能差分不刷分的同时按质量重塑探索几何 |
| **Preference Transformer**，ICLR 2023 [R06] | 非 Markov 片段偏好与时序注意力建模 | 不把注意力权重当因果归因；引入单位超球面有界瓶颈、谱归一化与平坦时序强基线对照 |
| **XIRL / XSkill**，CoRL 2021 / 2023 [R07, R08] | 视频任务进度对齐或跨本体技能原型 | 不假设任务单调进度（循环与风格运动不适用），也不依赖目标动作示范或跟踪模仿 |
| **FLD / AMP**，ICLR 2024 / IROS 2022 [R09, R17] | 周期潜动力学插值回退与对抗运动先验 | 承认二者在可跟踪硬件上的强表现与回退能力，用它们作为**“先验跟踪 vs. 自由再特化”**的公平强参照 |
| **PEAC / URMA**，NeurIPS 2024 / CoRL 2024 [R10, R19] | 多本体联合交互预训练与共享运动策略架构 | 它们需要多本体在线联合策略训练；本方案只迁移**冻结评价接口**，目标策略完全独立从零特化 |
| **RL-VLM-F / RoboCLIP**，ICML 2024 / NeurIPS 2023 [R11, R12] | 冻结基础模型反馈或视频相似度奖励 | 必须作为正面强基线实测对比，检验人类定性风格比较是否优于零样本基础模型 |
| **PEBBLE / DOMiNO**，ICML 2021 / 2022 [R13, R16] | 人在环重标与质量约束下多样化 | PEBBLE 依赖目标在线持续查询（列为增强信息参照）；DOMiNO 启发性支撑质量下限思想，不宣称首创 |

### 3.2 v3.0 真正拟主张的 ICML 级核心贡献边界

本提案**不主张**“无 decoder 表征”“METRA + 偏好相加”“Transformer 偏好建模”为新发明，而是将贡献严格聚焦于以下三点可实证、可证伪的科学推进：

1. **界定并解决跨本体技能发现中的“冻结评价 OOD 悖论”：** 首次系统剖析了冻结偏好表征与求新探索目标合谋导致的 OOD 逃逸（`c_k -> 0`）、固定罚款买断与往返刷分病灶，并提出“宏观评价悲观、微观实现开放”的两空间不对称保守框架。
2. **提出偏好扭曲度量探索（Preference-Warped METRA）：** 通过将片段质量缺口嵌入 $\phi_m$ 的 Lipschitz 约束 $w(B_j)$ 并保持纯势能差分探索回报，在数学上同时保证**闭环零净探索收益（防往返刷分）**、**无符号反转**以及**低质量区域度量压缩**，配合有界对偶乘子 $\lambda_m$ 自动识别硬件-偏好冲突。
3. **建立可审计的抗捷径冻结接口与硬件特化证据链：** 结合单位球面/谱归一化有界瓶颈、离线抽象特征腐败暴露与校准死区支持半径，证明在不回流目标标注、不模仿源动作的条件下，受限新硬件能够涌现异于源分布的替代物理实现。

*(注：仍保留对相邻工作 CrossBFM [R20]、BFM-Zero [R21]、PHASOR [R22]、QWM [R23] 及 OpenReview 近期同主题匿名投稿 `Learning Which Changes Matter` 的定位追踪与审慎边界声明，不宣称排他性“首次提出”。)*

---

## 4. 数据资产、多质量负样本策略与分阶段承载平台

### 4.1 已核验数据资产与全网可访问资源矩阵

沿用经实际字节读取与 CRC/SHA-256 核验的访问分级（**A**：已下载解析小样本；**B**：官方清单、数据卡或公开下载/Hub 入口已核对；**C**：入口受阻或待审计；详细指纹见附录 A）。下表在 v2.0 已核验资产基础上，补全了 **2026-12-01 全网检索核对** 的公开可访问运动、多质量离线 RL 与偏好数据资源（新增项均严守学术诚实标注为 **B**，待本地拉取与 SHA-256 审计后升级为 A）：

| 数据／资产 | 模态与用途 | 访问 | 关键限制、许可与在本项目中的精准定位 |
|---|---|---|---|
| **Unitree LAFAN1 Retargeting** [D01] | G1/H1/H1_2 的 30 fps 关节及根位姿 CSV | A | 高质量重定向运动学片段；**缺低质量/失败负例，无动力学可行性保证** |
| **ExORL 多算法探索套件** [D04] | 覆盖 `quadruped / walker / cheetah` 的 9 种探索算法（`proto / rnd / diayn / smm / aps / icm_apt / disagreement / icm / random`）轨迹 NPZ 与 MP4 | A（`random` 小样本）/ B（其余算法与域） | **天然多质量梯度谱（random $\to$ proto）**，同时带物理状态与 RGB MP4；NPZ 与 MP4 存在索引偏移需对齐 |
| **LocoMuJoCo v0.4.1** [D02] | 历史 A1 与人形轨迹（147 MB / 345 MB） | A（小样本） | 新旧 API 不混用；`real` 目录含 MPC 来源，非真机硬件遥测 |
| **AMP_for_hardware** [D03] | A1 参考步态 61 维 Wrap 循环序列 | A（7文件） | 全为循环片段，不能充当自然起停样本 |
| **`100STYLE`** [D14] | 超 400 万帧、100 种人类运动风格 mocap（BVH / GLB / 重定向版；含平走、跑、侧步、起停过渡及多种步态质感） | **B**（2026-12-01 核对 Zenodo 8127870 & HF） | **CC-BY-4.0（可公开引用与脚本衍生）**；**Track 1 风格偏好反转主池**：提供天然且可明确对比的柔顺/敏捷/谨慎风格，经 `[D13]` 离线定向至 H1 |
| **`MIMUW-Robotics/kine2go`** [D15] | Unitree Go2（12-DoF）运动学参考步态（canter/trot 等）+ PPO 策略 + **每段 20 条扰动 rollout** | **B**（2026-12-01 核对 HF Hub） | **可直接解决 Stage 1B 真实四足“正例 + 扰动/次优负例”双缺口**；仅作源本体 Go2 离线池 |
| **`MoCapAct`** [D17] | 超 3 小时 `dm_control` CMU Humanoid 物理仿真专家策略与 HDF5 rollout 数据 | **B**（2026-12-01 核对 HF & GitHub） | **代码 MIT / 数据 CDLA-Permissive-2.0**；填补 LAFAN1 纯运动学无物理动力学轨迹的空白，支持在源物理引擎衍生次优人形对比池 |
| **`OGBench`** [D18] | `antmaze` / `humanoidmaze` 离线目标条件 RL 轨迹（`pip install ogbench` 自动拉取） | **B**（2026-12-01 核对 GitHub & Berkeley 镜像） | 与 METRA 同作者团队，原生对齐 `mujoco >= 3.1.6` / `dm_control`；含大量非最优点对点拼接运动，适合源端多质量导航运动补池 |
| **`V-D4RL`** [D19] | DMC `walker_walk / cheetah_run / humanoid_walk` 的 `random / medium / medium_replay / expert` 像素轨迹（64px/84px） | **B**（2026-12-01 核对 HF `conglu/vd4rl`） | **扩展设定 V（真视觉迁移）主力离线池**：自带不同质量等级与纯像素输入 |
| **`Minari`（D4RL 现代继任）** [D20] | 标准离线 RL 库（`antmaze-medium-play/diverse` 等，HF Hub 原生拉取） | **B**（2026-12-01 核对 Farama GitHub） | 适合 **Stage 0 快速管线调试** 与低算力端到端 sanity check |
| **`Uni-RLHF` 套件** [D21] | ~15M 步众包人类偏好轨迹 + 开箱即用 Vue/Flask 多反馈标注平台 | **B**（2026-12-01 核对 GitHub） | **强烈推荐直接复用其标注前端/后端平台**完成 200–1,000 对一次性离线人工打标，大幅降低工程开发耗时 |
| **G1 / 人形扩展重定向上游** [D22] | `openhe/g1-retargeted-motions`、`USC-PSI-Lab/Humanoid-X` | **B**（2026-12-01 核对 HF） | 可作扩充 take 多样性备选；注意上游关联 AMASS/Motion-X 的非商用条款（`CC-BY-NC-SA 4.0`）隔离 |
| **MuJoCo Playground / Menagerie** [C10, D11] | 内置 **Unitree Go1 / G1 / H1、Google Barkour、Spot、Booster T1** 高吞吐 MJX/Warp 仿真资产 | B | 模型与物理仿真载体；**必须剥离内置速度追踪奖励**，留出配置作跨本体测试靶机 |
| **PHUMA 公开部分 / 当前 LocoMuJoCo** [D07, D08] | G1/H1_2 扩展运动档案与人形管线 | B | 数据卡声明非全量；当前 LocoMuJoCo 文档提示四足暂缺内置 motion data |
| **MQME / X-MAGICAL** [D05] | 多本体混合质量视觉操作基准 | B | 仅作低成本奖励迁移快速诊断，**不冒充腿式运动结论** |
| **LAFAN1 原始 / AI4Animation / AMASS** [D06, D09, D10] | 人体 BVH / 犬类 mocap / 人体参数档案 | B | 许可条款差异大（含 CC BY-NC-ND 4.0）；跨物种数据不混入“纯同形态”主声明 |

### 4.2 补齐多质量负样本缺口（严守一次性离线约束）

v2.0 样本审计暴露了一个关键陷阱：Unitree LAFAN1 与 `100STYLE` 均属于干净、高质量的运动捕捉数据源，若仅用它们训练，偏好模型见不到“平庸、摇晃、拖沓、半失败”的中间态与负例，无法学出有效的拒绝边界 $q_k^{\min}$。借助本次核对的可访问资源，v3.0 在**严守“不向目标机器人采集、不生成反事实欺骗训练”**的前提下，为各阶段构筑天然的多质量离线源池：

- **Stage 1A（DMC 四足/双足经典家族源端）：** 直接利用 **`ExORL`** `[D04]` 天然存在的多算法质量光谱——同一 `quadruped` / `walker` 域下同时提供 `random`（极差/瘫倒抽搐）、`icm / disagreement`（初级晃动探索）、`diayn / smm`（局部周期行为）到 `proto`（较协调动态推进）的现成离线轨迹与 MP4，无需额外跑源端 RL 即可直接构成完整质量阶梯。
- **Stage 1B（真实四足跨本体家族源端 — Unitree Go2 / A1）：** 以 **`MIMUW-Robotics/kine2go`** `[D15]` 自带的 **Go2 优质步态 + 每条动作 20 路扰动 rollout** 为骨干，辅以 `LocoMuJoCo v0.4.1 / AMP` `[D02, D03]` 的 A1 标准循环参考，以及在**仅限源本体 Go2** 上冻结保存的若干欠拟合/噪声策略离线 rollout。**绝不接触留出目标 Go1、Barkour、Spot 及其硬件变体。**
- **Stage 2（高自由度人形家族源端 — H1/H1_2 $\rightarrow$ G1）：** 正例与**强风格反转对比材料**取自 **`100STYLE`** `[D14]`（许可最干净的 `CC-BY-4.0`）中精选的 3 组代表性风格子集 + `Unitree LAFAN1 / PHUMA` `[D01, D07]`（经 GMR `[D13]` 离线重定向到源 H1）；物理模拟下的中等质量与失败负例则来自 **`MoCapAct`** `[D17]`（CMU Humanoid 物理回放与噪声策略扰动）、**`OGBench humanoidmaze`** `[D18]` 的非最优导航片段，以及**仅限源本体 H1** 预先采集冻结的欠收敛/高抖动策略离线池。
- **离线抽象特征腐败（OOD Exposure，不耗人类标注）：** 从上述已冻结的源摘要序列 $x_{1:H}$ 出发，纯数学程序合成四类典型 RL 投机腐败序列 $\tilde{x}_{1:H}$，专门用于约束抽象支持边界（详见第 6.4 节）。

### 4.3 四阶段实验承载与跨本体迁移路线图

为严格控制算力风险并逐级建立科学证据链，实验采用“先轻后重、先仿真高吞吐家族后高维人形”的四段式推进结构：

1. **Stage 0（管线与标注平台验证，低成本快速闭环）：**
   基于 **`Uni-RLHF-Platform`** `[D21]` 搭建对比打标界面，利用 **`Minari`** `[D20]`（`antmaze-medium-play/diverse`）与 **`ExORL (walker)`** `[D04]` 跑通“离线训练 $E=5$ 球面集成 $\to$ P2.5 白盒反 Hacking 测试 $\to$ Warped-METRA 在线对齐”全链路（可选 `MQME` `[D05]` 作操作域快速迁移验证）。
2. **Stage 1A（算法机制与全量消融主战场 — DMC 参数化四足）：**
   源端冻结 `ExORL quadruped` 多算法池；目标端沿用 `PEAC/CEURL` `[C08]` 的 6 组动力学参数变体（名义、长腿、重躯干、重末端、低扭矩、左右不对称负载）。PyTorch 版 Warped-METRA 可直接复用官方 `[C01]`，低成本跑满 **10 基线 $\times$ 5 种子 + 7 项反 Hacking 专项消融**。
3. **Stage 1B（真实四足跨本体主实验 — MuJoCo Playground GPU 高吞吐线）：**
   源端冻结 **Unitree Go2 (`kine2go` `[D15]`) + A1**；目标端直接采用 **MuJoCo Playground `[C10]` 内置的未见真实四足本体（Unitree Go1、Google Barkour、Boston Dynamics Spot）** 以及 Go2 的 6 组硬件受限变体。凭借 MJX/Warp GPU 并行加速，在短时间预算内验证**跨本体身份外推**与 **RQ3 替代性硬件特化实现**。
4. **Stage 2 & 设定 V（高维人形风格反转与真视觉扩展验证）：**
   仅当 Stage 1A/1B 全部通过 P0–P4 门禁后，将冻结框架扩展至 **H1/H1_2（`100STYLE` `[D14]` + `LAFAN1` + `MoCapAct` `[D17]`）$\rightarrow$ MuJoCo Playground 未见目标 Unitree G1 / Booster T1** 验证 Track 1 风格偏好反转与高自由度特化；同步利用 **`V-D4RL`** `[D19]` 与 **`ExORL MP4`** 验证设定 V（纯像素/关键点输入）的观测外推边界。

---

## 5. 一次性离线数据与标注协议

### 5.1 原始池防泄漏切分与预算核算

每条源片段记录完整元数据：`source_dataset / source_take / embodiment / time_start / time_end / fps / metric_scale_known / modality / render_camera / context / quality_tier / annotation_version / license`。

**双轴严格切分：**先按**原始动作 take** 切分训练、参考、校准、最终测试四组，再做视角渲染与时间滑窗；同一原始动作的不同本体重定向（如同一 `walk1_subject1` 的 H1 与 G1 版本）绝不能跨越训练与测试集。同时按**本体配置**留出测试本体，确保任何留出目标的数据都不参与编码器归一化和校准。

以 **200 / 500 / 1,000 次比较决策** 构建试点标注预算曲线；随机抽取 20% 比较由独立标注员复标，报告平局率、不可比较率、标注者间一致率及按语境分层的置信区间。冻结复用总成本显式核算为：
$$C(N) = C_{\text{data}} + C_{\text{labels}} + C_{\text{offline\_train}} + \sum_{m=1}^{N} C_{\text{target\_learning}}(m).$$

### 5.2 语境设计：主推“偏好反转风格语境（Track 1）”

为了突出人类定性偏好相对于手写物理惩罚 $b_t$ 的不可替代性，同时消除静止意图与 METRA 位移探索的冲突，本版将语境明确分为两轨：

- **Track 1（ICML 主实验轨道）：具备偏好反转的主动运动风格与质量语境**
  定义 2–3 个均为“主动持续运动”但存在清晰人类偏好反转的语境，例如：
  - `Smooth / Low-Impact`（柔顺低冲击：偏好平稳重心高度、小垂直冲击、协调步幅，厌恶剧烈弹跳与急刹）；
  - `Agile / Energetic`（敏捷高机动：偏好快速转向响应、果断推蹬与大动态摆动，容忍更高瞬时姿态倾角）；
  - `Cautious / High-Margin`（稳健高裕度：偏好低重心、宽支撑相与低摔倒风险步频）。
  **关键优势：** 同一段高动态奔跑视频在 `Agile` 下胜过保守碎步，但在 `Smooth/Low-Impact` 或 `Cautious` 下会**反转落败**。这种“相同物理状态下由意图决定优劣反转”的定性标准，既无法被单一标量手写物理成本 $b_t$ 替代，又使所有语境都与 METRA 的主动技能发现方向一致。

- **Track 2（可选时序扩展轨道）：起停与模式转换语境**
  仅当 P0 审计确认源档案中**启动、稳态、停止、转换**各自拥有 $\ge 20$ 个独立自然动作 take（且覆盖“意图启动但仍站立 / 尝试启动 / 完成启动”等完整对照组合）时才启用。在 `stand` 与 `stop` 阶段必须强制开启探索门控 $\gamma_{\text{exp}}(k)=0$（详见第 8.3 节），防止 METRA 驱动静止状态逃逸。

### 5.3 标注的三类核心问题

| 标签类型 | 面向人类标注员的问题 | 后续用途 |
|---|---|---|
| **语境适用性与质量层级** | 该片段是否物理协调自然？最符合哪种运动风格语境，还是属于退化/不可判定片段？ | 辅助语境判别头；过滤不可比样本 |
| **同语境相对偏好** | 在**指定当前意图 $k$**（如“要求保持低冲击柔顺行进”）下，A 与 B 哪一段过程更合适？（允许平局 / 不可比较） | 训练语境条件化片段效用 $U_\psi^{(e)}(B,k)$ |
| **语境内合格参考锚点** | 哪些现有源片段可以作为当前语境下**“已足够合格、无需再苛求”**的基准参照？ | 构造固定参考库 $\mathcal{A}_k$，校准 $q_k^{\min}$ |

对渲染视频，人类仅评估画面可见的协调性、流畅度、节奏感与意图契合度；真实能量消耗、关节扭矩饱和、滑移与抗扰动留给目标端物理仿真指标独立检验。

### 5.4 离线采样配比与标注工程落地建议

为使 200 / 500 / 1,000 次有限预算发挥最大样本效率，建议直接复用 **`Uni-RLHF-Platform`** `[C11]`（Vue 前端 + Flask 后端）搭建本地双视频并排对比界面，并按以下分层配比生成固定离线对比对：

1. **40% 跨质量梯度对比对（建立质量下限与拒止感）：** 将高质量源参考（如 `ExORL proto` / `kine2go` 原始步态 / `100STYLE` 干净动作）与对应同域低质量或扰动片段（`ExORL random & icm` / `kine2go` 20 路扰动 rollout / `MoCapAct` 欠拟合或噪声片段）配对，快速锚定“协调 vs. 失稳拖沓”边界。
2. **40% 跨风格偏好反转对比对（强化语境条件 $k$）：** 在 **`100STYLE`** `[D14]`（或 `ExORL` 不同探索行为簇）中抽取速度、冲击度或姿态裕度迥异的两段**均物理协调**的片段，在指定 Track 1 意图提示（`Smooth` vs. `Agile` vs. `Cautious`）下让标注员作答，确保模型真正学出“同一动作在不同语境下排序反转”的语境条件，而非退化成单一质量分。
3. **20% 近边界困难对比对（精细校准 $q_k^{\min}$ 与温度 $T_k$）：** 专门在“中等偏合格”与“标准参考锚点”之间采样（含允许勾选“平局”与“不可比”的样本），防止模型过拟合为极端好坏二分类器。
4. **跨数据集混池防偏差约束：** 当混合 `100STYLE`、`LAFAN1` 与 `MoCapAct` 等多来源时，必须在相同渲染视角、统一背景材质与相同无量纲时长 $\tilde H$ 下重新渲染成一致风格的视频片段，并按原始 `source_take` 分层抽样，避免标注员或模型仅凭画面渲染风格（而不是动作本身）猜出数据集来源。

---

## 6. 模块 A：有界偏好充分抽象与离线反捷径护栏

### 6.1 统一观测口径与两条实验设定

令跨本体共享的关键点集合（按身体解剖角色选取：躯干、髋/肩、膝/肘、足/手等）在世界/地面参照下的位置为 $p_i$，根坐标系旋转矩阵为 $R_{\text{root}}$，特征尺度 $L$ 为一致定义的名义腿长或躯干高度。在主设定 K（运动学先验）与扩展设定 V（纯视觉管线）中严格分栏报告：

- **主设定 K（运动学特征接口）：** 源离线轨迹与目标仿真状态均通过各自 FK 提取统一定义的关键点集合与质心根运动学量。人类通过源视频渲染进行离线标注。明确表述为**“视频标注的跨本体运动学偏好迁移”**。
- **扩展设定 V（视觉关键点管线）：** 源视频与渲染后的目标仿真帧均经过同一冻结的视觉姿态/关键点提取器，单独检验视角变化、遮挡与估计噪声下的迁移鲁棒性。不混同设定 K 与设定 V 的性能结论。

每步提取的抽象特征向量包含（且**刻意剥离**目标专属关节角、关节编号、电机力矩及机器人 ID）：
$$x_t = \big[\tilde p_{1:K,t},\; g_{\text{local},t},\; \tilde v_{\text{root},t},\; \tilde \omega_{\text{yaw},t},\; \tilde z_{\text{root},t},\; \text{contact\_proxy}_t,\; \text{phase\_features}_t,\; \text{vis\_mask}_t\big].$$
其中不可靠的低幅度窗口不得伪造相位频率，而应输出零值与对应置信度 mask；缺少地面参照时删除全局位移特征并声明受限范围。

### 6.2 Froude 无量纲归一化与时钟一致

当源与目标均已知度量尺度 $L$ 时，采用 Froude 尺度归一化消除可预测的尺寸-重力尺度偏差：
$$\tilde p_i = \frac{R_{\text{root}}^\top (p_i - p_{\text{root}})}{L}, \qquad \tilde v = \frac{v}{\sqrt{gL}}, \qquad \tilde t = t\sqrt{\frac{g}{L}}, \qquad \tilde f = f\sqrt{\frac{L}{g}}.$$
评价窗口长度以无量纲时长 $\tilde H$（如 $\tilde H = 3.2$，对应 $32$ 个决策步 $\Delta\tilde t = 0.1$）定义，按各本体控制时钟重采样，保留真实时间戳而绝不人为变速视频。同时沿用 Bullimore & Donelan [R14] 的物理警示：Froude 相似**不能**消除质量分配、无量纲惯量、执行器扭矩与摩擦差异；这正是为何底层控制实现必须在目标本体上重新发现（RQ3），而不能直接照搬源关节轨迹。

### 6.3 单位球面有界集成编码器与谱归一化偏好头

为从结构上封堵特征数值无限拉大导致的高分外推（线性特征 Reward Hacking），构建 $E=5$ 个独立初始化的轻量时序评价模型 $\{E_\psi^{(e)}, R_\psi^{(e)}\}_{e=1}^E$（并保留直接解析统计特征 + 小型 MLP 作为对照基线）：

1. **时序骨干：** 逐帧线性投影 + 无量纲时间编码 $\rightarrow$ 2 层因果/片段 Transformer（128 维隐藏层，4 注意力头，32 采样 token）$\rightarrow$ masked pooling $\rightarrow$ 原始嵌入 $\hat{h}_B^{(e)} \in \mathbb{R}^{32}$。
2. **单位超球面瓶颈（Bounded Evaluative Bottleneck）：**
   $$h_B^{(e)} = \frac{\hat{h}_B^{(e)}}{\|\hat{h}_B^{(e)}\|_2 + \varepsilon_0} \in \mathbb{S}^{31}.$$
   将片段抽象强行约束在紧致有界球面上，彻底消除任意模长放大造成的效用爆炸。
3. **谱归一化偏好头（Spectrally Normalized Utility Head）：**
   将 $h_B^{(e)}$ 与语境意图嵌入 $e_k$ 拼接后输入含**谱归一化（Spectral Normalization）**的轻量 MLP，输出标量片段效用 $U_\psi^{(e)}(B, k)$。因为输入在单位球面上且每层权重谱范数受控，效用函数及其对抽象特征的梯度严格全局 Lipschitz 有界。

### 6.4 离线抽象特征腐败暴露（Offline Abstract-Feature Corruption Exposure）

针对干净 mocap 源数据缺乏 RL 早期常见投机伪影的痛点，在不新增任何机器人采集、不增加任何人类标注的约束下，于**抽象序列空间 $x_{1:H}$** 程序化生成四类代表性 RL 投机腐败样本 $\tilde{B} \in \mathcal{D}_{\text{corrupt}}$：
1. **高频机械抖动（Jitter）：** 在足端/膝部相对关键点上叠加高频率、低净位移振荡；
2. **无接触滑步/漂移（Moonwalk / Skating）：** 冻结肢体相对关节摆动，强行平移根速度 $\tilde v_{\text{root}}$；
3. **极端失稳倾角（Extreme Tilt / Collapse）：** 将重力投影向量与躯干高度缓慢或突变拉向非直立危险区；
4. **时序相位撕裂（Temporal Shuffling / Snap）：** 在窗口内打乱局部时间顺序或制造非物理瞬时跳变。

**关键纪律：** 这些腐败样本**绝不**伪造为人类偏好比较送入 $\mathcal{L}_{\text{BT}}$，而是作为**非自然/分布外先验边界样本**，通过 Hinge 负向暴露损失约束所有集成成员在其上给出低效用并拉开与合格参考的边界：
$$\mathcal{L}_{\text{ood}}^{(e)} = \mathbb{E}_{\tilde B \sim \mathcal{D}_{\text{corrupt}},\, A \sim \mathcal{A}_k,\, k}\Big[\max\big\{0,\; m_{\text{ood}} + U_\psi^{(e)}(\tilde B, k) - U_\psi^{(e)}(A, k)\big\}\Big],$$
同时通过独立成员对腐败样本的随机初始化/独立子样本训练自然保持认知分歧。最终每个集成成员的离线总训练目标为：
$$\mathcal{L}^{(e)} = \mathcal{L}_{\text{BT}}^{(e)} + \alpha\,\mathcal{L}_{\text{context}}^{(e)} + \beta\,\mathcal{L}_{\text{matched}}^{(e)} + \gamma_{\text{ood}}\,\mathcal{L}_{\text{ood}}^{(e)} + \omega\,\|\psi^{(e)}\|_2^2.$$
其中 $\mathcal{L}_{\text{BT}}^{(e)}$ 为 Bradley-Terry 偏好交叉熵（平局设为软目标 $0.5$，不可比样本剔除）；$\mathcal{L}_{\text{context}}^{(e)}$ 为语境识别辅助头损失；$\mathcal{L}_{\text{matched}}^{(e)}$ 仅在确认同源、同评价语义的配对动作上拉近 $h_B^{(e)}$ 的余弦距离（若无可靠配对或语义冲突则令 $\beta=0$）；严格不加全运动重构或动力学预测损失。

---

## 7. 模块 B：悲观下置信界（LCB）片段缺口与支持半径拉回

### 7.1 废除 $c_k \cdot d_k$，改用集合效用差下置信界（LCB）

在 v2.0 中，置信度门控 $c_k(B) d_k(B)$ 允许策略通过逃逸到低支持区域（$c_k \to 0$）把惩罚归零。v3.0 将不确定性从“免罚开关”反转为**“悲观惩罚项”**。

对于任意片段 $B$ 与语境 $k$ 中的第 $r$ 个合格参考片段 $A \in \mathcal{A}_k$，计算 $E$ 个集成成员上的效用差：
$$\Delta U_k^{(e)}(B, A) = U_\psi^{(e)}(B, k) - U_\psi^{(e)}(A, k).$$
直接在该差值分布上（**在过 Sigmoid 之前**，避免 Sigmoid 饱和压扁方差）构造下置信界（Lower Confidence Bound）：
$$\Delta U_k^{\text{LCB}}(B, A) = \mu_e\!\big(\Delta U_k^{(e)}(B, A)\big) - \beta_{\text{unc}}\,\text{std}_e\!\big(\Delta U_k^{(e)}(B, A)\big).$$
随后以在独立源验证集上校准的温度 $T_k > 0$ 计算相对参考库 $\mathcal{A}_k$ 的悲观胜出倾向与铰链质量缺口：
$$q_k^{\text{LCB}}(B) = \frac{1}{|\mathcal{A}_k|}\sum_{A\in\mathcal{A}_k}\sigma\!\left(\frac{\Delta U_k^{\text{LCB}}(B, A)}{T_k}\right), \qquad d_k^{\text{LCB}}(B) = \max\big\{0,\; q_k^{\min} - q_k^{\text{LCB}}(B)\big\}.$$
**三重性质：**
1. 若动作令评价集成产生认知分歧（宏观 OOD），$\text{std}_e$ 升高 $\implies \Delta U_k^{\text{LCB}}$ 降低 $\implies d_k^{\text{LCB}}$ **严格增大**而非归零；
2. 一旦动作**被集成一致确认**达到语境合格参考线（$q_k^{\text{LCB}} \ge q_k^{\min}$），缺口严格锁定为 $0$，防止代理分数无限攀比（Goodhart 防火墙）；
3. 因为 $h_B^{(e)}$ 不含目标本体关节与力矩信息，目标硬件发明的新颖微观控制实现只要在宏观协调与风格上达到参考水准，便不会触发 $d_k^{\text{LCB}}$ 惩罚。

### 7.2 校准死区外的支持半径平滑拉回（解决冷启动零梯度与一致盲区）

仅靠 LCB 仍有两类极端风险：（i）早期策略在远离源分布的极差区域可能陷入 Sigmoid 饱和区，导致 $d_k^{\text{LCB}} \approx q_k^{\min}$ 平坦无梯度；（ii）少量集成成员在极端未见特征方向上可能出现“相关性一致误判（Correlated Extrapolation）”。

为此，利用冻结源档案及源验证集中合格/可评价片段的平均归一化嵌入构成支持参考库 $\mathcal{H}_{\text{src},k} = \{\bar{h}_A\}_{A \in \mathcal{D}_{\text{src},k}}$（其中 $\bar{h}_B = \text{Normalize}(\frac{1}{E}\sum_e h_B^{(e)})$），定义球面 $K$-NN 余弦距离：
$$\text{dist}_{\mathcal{H}}(\bar{h}_B, \mathcal{H}_{\text{src},k}) = \frac{1}{K_{\text{nn}}} \sum_{h' \in \text{KNN}_K(\bar{h}_B, \mathcal{H}_{\text{src},k})} \big(1 - \langle \bar{h}_B, h' \rangle\big).$$
在留出源验证集上统计合格样本的距离分位数（如 95% 分位）并验证腐败样本在其外侧，从而校准并冻结**支持半径 $\tau_k > 0$**，定义**校准死区支持缺口**：
$$d_k^{\text{ood}}(B) = \max\big\{0,\; \text{dist}_{\mathcal{H}}(\bar{h}_B, \mathcal{H}_{\text{src},k}) - \tau_k\big\}.$$
最终语境加权总质量缺口为：
$$D_j = \sum_k g_{jk}\Big(\,d_k^{\text{LCB}}(B_j) + \eta_{\text{ood}}\,d_k^{\text{ood}}(B_j)\,\Big).$$

**为什么该死区设计不破坏硬件特化直觉？**
在支持半径 $\tau_k$ **以内**，$d_k^{\text{ood}} \equiv 0$，评价器对目标动作与源轨迹的微距差异完全“失明”，**绝不产生向源均值坍缩的模仿偏置**；只有当目标策略飞出人类宏观经验的合理半径 $\tau_k$ 之外时，$d_k^{\text{ood}}$ 才激活为一个平滑且不饱和的向心拉回梯度，引导冷启动策略迅速回到可评价的宏观动作流形附近。

### 7.3 冻结边界与防篡改哈希

离线训练与源端校准完成后，以下全部资产**永久冻结**并计算 SHA-256 存档：特征预处理口径与归一化统计、全部 $E$ 个 $\{E_\psi^{(e)}, R_\psi^{(e)}\}$ 权重、语境头、参考集合 $\mathcal{A}_k$、支持库 $\mathcal{H}_{\text{src},k}$、校准参数 $\{T_k, q_k^{\min}, \tau_k, \beta_{\text{unc}}\}$。目标端任何在线训练阶段不得更新或微调上述任何参数。

---

## 8. 模块 C：偏好扭曲度量探索（Preference-Warped METRA）与有界拉格朗日约束

### 8.1 为什么抛弃 DoDont 乘性与分段倍率，且不能仅用静态加性罚款

回顾 METRA 内在探索奖励：
$$r_t^M = \big(\phi_m(s_{t+1}) - \phi_m(s_t)\big)^\top z.$$
- **直接乘以评价分数 $p(s_t, s_{t+1}) r_t^M$（DoDont）** 会在 $r_t^M < 0$ 时把低评价变成惩罚减缓甚至偏好反转；
- **分段放缩 $w [r_t^M]_+ + [r_t^M]_-$** 在两步往返循环 $(+a, -a)$ 上产生净奖励 $(w-1)a > 0$，诱发原地抖动刷分；
- **原版 v2.0 固定加性扣分 $r_t^M - \lambda \mathbf{1}\{t=e_j\} D_j$** 虽然避免了符号反转，但若 $\phi_m$ 仍按原生 METRA 约束 $\|\Delta \phi_m\|_2 \le 1$ 无差别展开度量，则在硬件受限或 $r_M$ 尺幅较大时，策略只需交出有界小罚款 $\lambda D_j$，即可在劣质/怪异姿态空间中大肆扩张 $\phi_m$ 距离以“买断”更高的总探索回报。

### 8.2 核心算法：偏好扭曲度量探索 + 有界拉格朗日乘子

v3.0 保持策略端探索回报为**未经乘性扭曲的纯势能差分**，转而把片段缺口 $D_j$ 直接嵌入目标表征 $\phi_m$ 的 **Lipschitz 度量约束上界**中：

1. **偏好扭曲的 METRA 度量约束（Preference-Warped Metric）：**
   对于落在片段 $B_j$ 内的每个转移 $(s_t, s_{t+1})$，定义质量收缩因子 $w(B_j) \in [\epsilon_{\text{floor}}, 1]$：
   $$w(B_j) = \epsilon_{\text{floor}} + (1 - \epsilon_{\text{floor}})\exp\!\big(-\alpha_{\text{warp}} D_j\big), \qquad \epsilon_{\text{floor}} \in (0, 0.25].$$
   目标表征 $\phi_m$ 与其对偶变量 $\lambda_{\text{metra}}$ 在学习时，将原本常数 1 的度量步长上限替换为 $w(B_j)$：
   $$\mathcal{L}_{\text{METRA}}(\phi_m) = -\mathbb{E}\Big[\big(\phi_m(s_{t+1}) - \phi_m(s_t)\big)^\top z - \lambda_{\text{metra}}\,\max\!\big\{0,\;\|\phi_m(s_{t+1}) - \phi_m(s_t)\|_2^2 - w(B_j)^2\big\}\Big],$$
   （或等价采用官方 METRA 对偶松弛项 $\min(\epsilon_{\text{slack}},\, w(B_j)^2 - \|\phi_m(s_{t+1}) - \phi_m(s_t)\|_2^2)$，确保与原仓库 `[C01]` 对偶形式一致，只将约束半径从 $1$ 替换为 $w(B_j)$）。

   **机制直观解释：**
   - 当片段完全合格（$D_j = 0$）时，$w(B_j) = 1$，目标本体享受全额 METRA 探索度量空间，技能多样性毫无折扣；
   - 当片段质量低或宏观 OOD（$D_j > 0$）时，该区域的潜在空间被按指数压扁至 $\epsilon_{\text{floor}}$，**从几何根源抽干了策略在劣质或怪异动作区寻找多样性的探索收益**；
   - 保留极小探索底噪 $\epsilon_{\text{floor}} > 0$（如 $0.15$），确保冷启动全军覆没时策略依然保有微弱度量梯度去跳出当前局部极小，不会完全冻结。

2. **有界拉格朗日自适应策略奖励：**
   $$\boxed{r_t^{\text{policy}} = \gamma_{\text{exp}}(k_j)\,\big(\phi_m(s_{t+1}) - \phi_m(s_t)\big)^\top z - \kappa\, b_t - \lambda_m\,\mathbf{1}\{t=e_j\}\,D_j.}$$
   其中 $b_t \ge 0$ 为公开可审计的物理边界/倒地成本，$\gamma_{\text{exp}}(k_j) \in \{0,1\}$ 为探索门控（Track 1 主动风格全为 $1$；Track 2 若启用则 `stand/stop` 置 $0$）。为适配不同本体的探索回报尺度差异，目标端维护一个**严格有界**的自适应惩罚乘子 $\lambda_m$：
   $$\lambda_m \leftarrow \text{clip}_{[0,\,\lambda_{\max}]}\!\Big(\lambda_m + \eta_\lambda \big(\widehat{\mathbb{E}}_{\text{recent}}[D_j] - \delta_{\text{tol}}\big)\Big).$$
   上限 $\lambda_{\max}$ 的存在至关重要：若硬件能力确实无法同时满足人类要求（冲突不可达），$\lambda_m$ 会在 $\lambda_{\max}$ 处饱和并触发“硬件-偏好冲突”诊断警报，绝不会因无限暴涨而摧毁数值优化或掩盖失败。

### 8.3 抗边界投机切片、时序信用分配与无量纲时钟

1. **随机相位偏移窗口切片（Anti-Boundary-Gaming）：**
   固定在 $t = 0, H, 2H, \dots$ 切块会让策略学会只在块尾几步“装出合格姿态”。v3.0 在每个 episode 开始时独立采样随机相位偏移 $t_0 \sim \text{Uniform}\{0, 1, \dots, H-1\}$，按 $[0, t_0), [t_0, t_0+H), [t_0+H, t_0+2H), \dots$ 划分非重叠窗口（首尾不足整窗的边界片段按实际有效帧覆盖或以填充 mask 严格对齐，不跨 episode 边界，不重复计账；或者在对照中验证半步长滑动加 $0.5\times$ 权重归一化）。策略无法预知哪一步会成为末端记账步 $e_j$，迫使整个运动过程持续维持质量。

2. **序列 Replay 与历史条件化 SAC：**
   Actor/Critic 接收完整本体状态 $s_m$、当前意图 $k$、窗口相对位置进度及显式有限历史缓存；Replay Buffer 存储连续子序列用于计算 $\phi_m$ 与 SAC 更新。注意 `METRA` 源码 `[C01]` 中 `_update_rewards` 被表征损失共享调用的工程陷阱：**必须将偏好缺口 $D_j$ 与物理成本 $b_t$ 严格隔离在策略更新阶段计算**，保证 $\phi_m$ 仅受 $w(B_j)$ 度量约束扭曲，而不被 $-\lambda_m D_j$ 反向污染梯度。

3. **无量纲决策时钟与早死防逃逸：**
   所有本体通过物理子步/插值对齐无量纲决策步长 $\Delta\tilde t$（试验起点 $\Delta\tilde t = 0.1$，每窗 $H=32$ 步），折扣率按 $\gamma_{m,t} = \exp(-\rho\,\Delta\tilde t_{m,t})$ 定义。若机器人提前摔倒触发终止，不能通过“截断回合丢弃未满窗口”来逃避成本，必须按固定 rollout 视野结算吸收态剩余物理惩罚与该未完成窗口的悲观缺口 $D_j$，且所有基线采用完全一致的终止结算逻辑。

---

## 9. 冷启动、适用条件与四类状态区分

### 9.1 缓解冷启动的工程闭环

在 v2.0 中，由于缺少面向不可达区域的平滑梯度，冷启动阶段一旦落入 Unknown 就既得不到好坏反馈，又容易被强行探索拉走。v3.0 通过两条机制协同破局，且不违背任何冻结原则：
1. **向心支持拉回（$d_k^{\text{ood}}$）：** 当早期随机策略产生扭曲爬行或原地抽搐并飞出支持半径 $\tau_k$ 时，$d_k^{\text{ood}}$ 立即提供线性不饱和梯度把策略拉回人类先验流形内；
2. **底噪度量保障（$\epsilon_{\text{floor}} > 0$）：** 保证即便起步全部不合格，METRA 仍保留基础探索驱动力去搜索不同的姿态尝试，直到偶遇低缺口走廊后，该区域探索空间骤然放大（$w \to 1$），实现正反馈自举。

### 9.2 四类典型在线状态的严格区分与响应

| 在线情景 | 数学判据 | 系统处理方式 | 禁止的错误归因 |
|---|---|---|---|
| **宏观支持内低质量** | $d_k^{\text{ood}} = 0$ 且 $d_k^{\text{LCB}} > 0$ | 施加 LCB 缺口惩罚 + 压缩局部度量 $w(B_j)$ | 不自动等于物理危险 |
| **宏观分布外（OOD / Unknown）** | 集成高分歧或 $\text{dist}_{\mathcal{H}} > \tau_k$ | **悲观惩罚**（$d_k^{\text{LCB}}$ 与 $d_k^{\text{ood}}$ 双双升高，度量压缩至 $\epsilon_{\text{floor}}$） | **严禁如 v2.0 般放行归零** |
| **微观实现 OOD 但宏观合格（RQ3 核心区）** | 关节/力矩分布偏离源，但 $d_k^{\text{LCB}} \approx 0, d_k^{\text{ood}} = 0$ | **零偏好惩罚，全额释放度量 $w(B_j)=1$**，全速发现多样技能 | **严禁加关节/动作空间模仿惩罚** |
| **物理边界违约** | 触碰禁止接触面 / 超限 / 倒地 | 由透明公开的物理惩罚项 $\kappa b_t$ 扣除并结算吸收成本 | 不假装来自人类视频美学判断 |
| **持久化冲突** | $\lambda_m$ 长期顶格在 $\lambda_{\max}$ 且 $\widehat{\mathbb{E}}[D_j] > \delta_{\text{tol}}$ | 在最终报告中诚实记录“硬件极限与偏好存在不可调和冲突” | 不在线修改或松弛冻结偏好 |

### 9.3 主协议允许的冷启动先验与早期止损

延续 v2.0 透明公开的先验边界：（1）目标端从静态直立 keyframe + 小扰动 reset，不依赖源动态轨迹热启动，主实验不承诺从完全趴地学会起身；（2）环境执行真实关节/扭矩限制及透明物理惩罚 $b_t$，不开隐蔽的步态周期或速度追踪作弊奖励；（3）在源档案中保留多质量样本以覆盖起跑初期的笨拙/中间状态。在预注册试点预算内，若宏观支持域覆盖率与首次合格动作时间始终低于门槛，则提前终止并如实报告**“现有固定源抽象不足以跨越该目标冷启动鸿沟”**。

---

## 10. 完整架构流程图、伪代码与代码复用接口

```mermaid
flowchart TD
  subgraph Offline["离线一次性源阶段（全部输出永久冻结）"]
    A["固定多质量源档案 D_src"] --> B["双轴切分（按原始 take 与本体）"]
    B --> C["一次性人类标注（语境 + 比较 + 参考锚点 A_k）"]
    B --> D["统一尺度与观测抽象 C(o)"]
    D --> D2["抽象特征空间腐败暴露（不送人类）"]
    C --> E["训练 E=5 球面有界 + 谱归一化时序集成"]
    D2 --> E
    E --> F["源验证集校准 T_k, q_min, tau_k, beta_unc 与 H_src,k"]
  end

  F --> G["冻结知识包（保存 SHA-256 哈希，禁止目标更新）"]

  subgraph Online["目标新本体在线交互阶段（微观实现空间完全开放）"]
    H["目标物理环境（动态参数 / 形态变体）"] --> I["随机相位偏移切片窗口 B_j"]
    G --> J["计算悲观缺口 D_j = d_LCB + eta_ood * d_ood"]
    I --> J
    J --> K["计算度量收缩因子 w(B_j)"]
    I --> L["更新目标 METRA 表征 phi_m（Lipschitz 上限 = w(B_j)）"]
    K --> L
    J --> M["更新有界对偶乘子 lambda_m in [0, lambda_max]"]
    L --> N["纯势能探索回报 r_M - kappa * b_t - lambda_m * D_j"]
    M --> N
    N --> O["历史条件化序列 SAC 更新目标策略 pi_m"]
    O --> H
    O --> P["独立物理指标 & 最终盲评技能库"]
  end
```

### 10.1 离线训练、腐败暴露与校准伪代码

```python
# 严禁使用任何留出目标机器人的轨迹或人类反馈
train, reference, calib_set, test = split_by_take_and_embodiment(source_manifest)
labels, contexts = annotate_once_with_intent_reversals(train)
anchors = select_adequate_references(reference)
calib_labels = annotate_fixed_pool(calib_set)

abstractor = build_froude_consistent_abstractor(train)  # 剥离关节ID与力矩
corrupted_seq = synthesize_abstract_corruptions(train)   # 仅特征空间：抖动/滑步/倾角/撕裂

ensemble = []
for seed in range(E):  # 默认 E=5，球面归一化 + 谱归一化
    model_e = train_bounded_sequence_preference(
        abstractor, labels, contexts,
        anchors=anchors,
        corrupted_ood=corrupted_seq,
        matched_pairs=train.matched_pairs,
        seed=seed,
    )
    ensemble.append(model_e)

support_bank = extract_normalized_support_embeddings(ensemble, train, anchors)
calibration = calibrate_lcb_and_support_radius(
    ensemble, calib_set, calib_labels, anchors, support_bank,
    corrupted_ood=corrupted_seq,  # 用于核验 tau_k 与 beta_unc 可分开合法样本与腐败样本
)
knowledge = freeze_all(abstractor, ensemble, anchors, support_bank, calibration)
save_sha256_provenance(knowledge)
```

### 10.2 目标本体在线发现伪代码（Preference-Warped METRA）

```python
for robot in held_out_configurations:
    env = make_robot_env(robot, reset="static_upright", dimensionless_stride=True)
    phi, actor, critics, metra_dual = init_target_learner()
    lambda_m = init_capped_dual(init_val=lambda_0, max_val=lambda_max)
    replay = SequenceReplayBuffer()

    for round_idx in training_budget:
        intent_k = sample_active_style_intent()  # Track 1 风格语境（Track 2 另含门控）
        z = sample_metra_skill()
        phase_offset = sample_uniform_int(0, H - 1)  # 每回合随机相位防边界投机
        rollout = collect_rollout(env, actor, z, intent_k, knowledge.history_features)

        blocks = slice_with_phase_offset(rollout, H=H, offset=phase_offset)
        # 仅调用冻结接口计算 D_j = sum_k g_jk * (d_LCB + eta_ood * d_ood)
        blocks.D = evaluate_frozen_pessimistic_deficit(knowledge, blocks, intent_k)
        blocks.w = eps_floor + (1.0 - eps_floor) * exp(-alpha_warp * blocks.D)
        replay.add(rollout, blocks)

        for batch in replay.sample_sequences():
            # 1. 在表征更新中使用偏好扭曲度量约束 ||Delta phi|| <= w(B_j)
            update_warped_metra_phi_and_dual(phi, metra_dual, batch, lip_bound=batch.w)

            # 2. 保持 r_m 为纯势能差分；绝对不在 _update_rewards 中混入偏好惩罚
            r_m = (phi(batch.s_next) - phi(batch.s)).mul(batch.z).sum(-1).detach()
            r_policy = gamma_exp(batch.intent) * r_m - kappa * batch.physical_cost
            r_policy[batch.block_end] -= lambda_m.value * batch.D_end

            update_history_conditioned_sac(actor, critics, batch, r_policy)

        # 3. 更新有界拉格朗日乘子并记录是否触及饱和警报
        lambda_m.step(mean_deficit=recent_mean(blocks.D), tol=delta_tol)
        evaluate_independent_physics_and_external_diversity_without_refitting()
```

### 10.3 代码复用与移植注意事项

沿用经核验的代码资产矩阵（详细路径见附录 B）：
- **METRA + SAC 主干（`[C01]`）：** 基于官方 PyTorch `iod/metra.py` 改造；必须将表征损失与策略奖励拆分为两个独立路径，严禁修改公共 `_update_rewards` 影响 $\phi_m$ 对纯距离约束的梯度；将 `metra_dual` 中的常数距离上限 `1` 向量化替换为每转移对应的 $w(B_j)^2$。
- **时序偏好结构（`[C02]`）：** Preference Transformer 官方仓库为 JAX/Flax，须在 PyTorch 中按其时序结构轻量化复现（加入单位球面投影与 `torch.nn.utils.spectral_norm`），并与导出基准做数值对齐校验。
- **对比基线与环境（`[C03]`–`[C10]`）：** DoDont 因原 Drive 代码包受限按论文 Algorithm 1 独立复现并明确注明；X-RLHF / CDP / HaSD 若开源许可或入口未全核验则按论文复现冻结适配版；PEAC 的 CEURL 仓库 `[C08]` 与 MuJoCo Playground `[C10]` 仅复用参数变体生成与高速物理环境，剥离多本体策略预训练及现成速度奖励。

---

## 11. 实验设计、强基线与反 Reward Hacking 专项审计

### 11.1 三类外推与六大预注册硬件压力测试配置

严格将三种外推轴分开测量、分表报告：
1. **动力学参数外推：** 同一拓扑下未见的质量分配、惯量、扭矩削减（低扭矩至原值 50%–65%）、重躯干、重末端肢体、长腿尺度变化及左右不对称负载（共 6 个预注册测试配置，由源开发端先排除完全无法静态支撑的退化参数，不在出结果后挑选子集）。
2. **本体身份外推：** 源为某形态/机型（如 Unitree H1/H1_2），目标为未参与任何偏好训练的新本体（如 G1 及其受限变体）。
3. **观测外推：** 在扩展设定 V 下测试未见相机角度、局部遮挡与姿态估计噪声对冻结接口的影响。

### 11.2 必做强基线矩阵（正面回应 ICML 核心质疑）

| 基线名称 | 设立目的 | 公平性控制 |
|---|---|---|
| **1. METRA + $b_t$** | 无人类偏好下界 | 相同 reset、物理成本 $b_t$、历史输入与交互步数 |
| **2. 手写生物力学启发式 + $b_t$** | **ICML 关键必要性检验**：检验设定 K 中手写运动学奖励是否已足够 | 给定同样可观测特征 $x_t$（躯干直立、速度、对称性/平稳性等），由未见目标数据的专家调好一套启发式权重对比偏好反转 |
| **3. 冻结 VLM / RoboCLIP 零样本评价** | **基础模型替代性检验**：检验 2026 年强视觉/语言模型是否已足够 | 固定模型版本、提示词、帧采样频率与推理预算，不在线调优 |
| **4. 论文版 DoDont & Canonicalized DoDont** | 验证乘性调制与单纯特征规范化是否已足够 | 相同抽象特征、相同源标注预算与目标初始化 |
| **5. Frozen Flat Sequence Preference** | 检验语境条件化与偏好反转学习的真实贡献 | 使用完全相同的 LCB + 支持拉回 + Warped METRA，仅移除语境条件嵌入 |
| **6. Frozen X-RLHF / HaSD adaptation** | 对照最接近的跨本体偏好奖励/技能发现方法 | 统一使用相同固定源数据训练并冻结，注明为适配版 |
| **7. AMP / FLD-inspired 强跟踪基线** | 检验**“直接运动先验跟踪 vs. 延迟硬件特化”**的 RQ3 核心命题 | 给予充分调参及原论文插值/fallback 机制，不人为制造崩塌 |
| **8. v2.0 架构直接对照（$c_k d_k$ + 原生 METRA + 固定 $\lambda$）** | **定量证明 v3.0 真正解决了 Reward Hacking** | 共享同一套离线源标签与特征抽象，只切换防 hacking 机制 |
| **9. v3.0 完整方案（本文主方法）** | 核心待验证方案 | 全部参数冻结、无目标重标 |
| **10. 在线反馈参照（PEBBLE / 在线 HaSD）** | 仅作增强信息参照（非同权限基线） | 单列额外目标人工查询数量与时间成本 |

### 11.3 专项消融与反 Reward Hacking 审计实验

1. **逐项防 Hacking 机制消融：** 分别消融（a）LCB 不确定性惩罚 $\beta_{\text{unc}} = 0$、（b）支持半径拉回 $\eta_{\text{ood}} = 0$、（c）METRA 度量扭曲 $\alpha_{\text{warp}} = 0$、（d）球面与谱归一化、（e）离线抽象特征腐败暴露 $\gamma_{\text{ood}} = 0$、（f）有界对偶 $\lambda_m$ 对比固定 $\lambda$、（g）随机相位偏移切片对比固定边界切块。
2. **代理-真实背离曲线（Proxy-vs-True Divergence Curve）：** 沿训练步数等距保存 checkpoint，同时绘制**冻结模型预测评分 $q_k^{\text{LCB}}$**、**独立物理违规率/能量效率**与**盲评人类质量得分**三条曲线。若模型预测飙升而物理/盲评停滞或下滑，即判定出现 Reward Hacking；成功标准是两条真实曲线随模型曲线同步抬升或保持稳定。
3. **硬件特化（RQ3）微观偏移诊断：** 对低扭矩与非对称负载目标，定量统计发现技能的关节峰值力矩、相位对称比、占空比（duty factor）与步频相对源数据的分布偏移量（如 Wasserstein 距离），同时证明其宏观抽象嵌入 $\bar{h}_B$ 依然落在支持半径 $\tau_k$ 内并获盲评认可——以数据同时证成“微观偏离 + 宏观达标”。

### 11.4 评估指标与统计纪律

- **偏好与抗捷径：** 留出 take/本体排序准确率、偏好反转语境区分度、腐败样本检出率（AUROC）及对抗特征梯度攻击下的分数上限稳定性。
- **技能发现与物理：** 外部运动学覆盖度（根速度-转向-占空比-无量纲频率直方图熵，**不以 $\phi_m$ 距离作为唯一多样性指标**）、首次出现经独立判定的合格技能所需环境步数、合格技能数、跌倒率、关节/扭矩饱和率、滑移代理与扰动恢复率。
- **统计报告：** 初期先导 3 种子，Stage 1 正式对照及关键消融 **至少 5 个独立随机种子**；置信区间按独立种子/配置计算（绝不把帧数当样本量）；公开报告全部 6 个预注册配置（含失败与冲突案例）。

### 11.5 数据集—训练—实验全流程落地规划矩阵

下表将全网可访问数据源精准映射至各阶段训练方案与实验验证目标，确保每一份数据都有明确的离线与在线职责：

| 实验阶段 | 源端冻结数据源 | 源端 $\rightarrow$ 留出目标本体 | 核心验证任务与必跑基线 | 训练配方、并行度与预算建议 | 阶段通过标准（Go / No-Go） |
|---|---|---|---|---|---|
| **Stage 0：管线与平台校验** | `ExORL (walker)` `[D04]` + `Minari (antmaze)` `[D20]` + `Uni-RLHF` `[D21]` | 单源参数 $\rightarrow$ 轻度质量/阻尼微调目标 | 跑通 `Uni-RLHF-Platform` 标注、球面 $E=5$ 集成、P2.5 白盒抗攻击、Warped-METRA 闭环 | PyTorch 单卡 1–2M 步；3 种子快速测试 | 腐败样本 AUROC $> 0.95$；代理-真实背离无发散 |
| **Stage 1A：DMC 核心机制主战场** | `ExORL quadruped` (`random / icm / diayn / proto`) `[D04]` | DMC Quadruped 名义 $\rightarrow$ `CEURL` 6 组动力学压力配置 `[C08]` | **全量 10 基线 + 7 项反 Hacking 消融**（RQ1, RQ2, RQ3, RQ4 风格对照） | PyTorch `[C01]` 复现并接入序列 SAC；每配置 1.5–2M 步 $\times$ **5 种子** | 代理-真实背离显著低于 v2.0；优于手写启发式及平局 |
| **Stage 1B：真实四足跨本体迁移** | `MIMUW kine2go`（Go2 + 20 路扰动）`[D15]` + `Loco v0.4.1 / AMP` `[D02, D03]` | Unitree Go2 / A1 $\rightarrow$ **Go1、Google Barkour、Spot**（Playground `[C10]`）+ Go2 压力变体 | **跨本体身份外推 + RQ3 硬件特化替代实现**（对比 AMP/FLD、VLM、v2.0、METRA） | MuJoCo Playground GPU 并行 rollout（MJX/Warp）；若用 JAX-METRA，须先与 `[C01]` 做单卡数值一致性校准；**5 种子** | Go1/Barkour/Spot 无需重标即实现风格化发现；低扭矩/非对称构型呈现“微观偏移 + 宏观合格” |
| **Stage 2：高维人形风格反转** | **`100STYLE`（CC-BY-4.0 3 风格子集）** `[D14]` + `LAFAN1 / PHUMA` `[D01, D07]` + **`MoCapAct`** `[D17]` + `OGBench humanoid` `[D18]` | Unitree H1 / H1_2 $\rightarrow$ **Unitree G1、Booster T1**（Playground `[C10]`）+ G1 受限变体 | 验证 `Smooth vs. Agile vs. Cautious` **偏好反转（RQ4）** 与高自由度硬件特化（RQ3） | 先用 GMR `[D13]` 离线重定向 `100STYLE` 至 H1；目标端基于 GPU 加速 rollout 训练核心强基线（v3.0、v2.0、平坦时序、手写启发式、VLM、FLD-inspired），**3–5 种子** | 同一目标 G1 在不同语境提示下涌现可盲评分辨的反转型步态技能 |
| **设定 V：真视觉迁移边界** | `ExORL MP4` `[D04]` + **`V-D4RL`**（`walker / cheetah / humanoid` 像素级）`[D19]` | 原视角无遮挡 $\rightarrow$ 未见视角、光照与遮挡噪声目标 | 验证冻结视觉/关键点管线下的观测外推与噪声容限 | 固定冻结姿态/视觉编码器提取 `x_t` 后端接同一 LCB 框架；目标仿真先渲染再推理；3–5 种子 | 清晰刻画设定 V 相对设定 K 的性能落差与噪声失效阈值 |

---

## 12. 理论分析（诚实边界与可证性质）

本方案不堆砌空洞定理，只给出直接支撑核心算法设计的两个明确数学性质，并清晰界定它们成立的前提与失效边界。

### 12.1 命题 1：偏好扭曲 METRA 的无往返刷分性与度量收缩上界

**命题 1（Zero-Oscillation & Metric-Compression Upper Bound）：**  
*在固定技能向量 $z$（$\|z\|_2 = 1$）与当前冻结片段缺口 $\{D_j\}$ 下，设目标策略奖励按第 8.2 节定义，且表征 $\phi_m$ 满足偏好扭曲约束 $\|\phi_m(s_{t+1}) - \phi_m(s_t)\|_2 \le w(B_j)$。则：*
1. *对于任意状态空间中的闭环周期振荡轨迹 $s_0 \to s_1 \to \dots \to s_K = s_0$，若 $\phi_m$ 在该局部步段保持定常，累积 METRA 内在探索回报严格满足：*
   $$\sum_{t=0}^{K-1} r_t^M = \big(\phi_m(s_K) - \phi_m(s_0)\big)^\top z = 0.$$
   *从而彻底消除分段倍率 $(w[r_M]_+ + [r_M]_-)$ 造成的 `(+a, -a)` 原地往返净增益漏洞与乘性 DoDont 的符号反转问题。*
2. *对于长度为 $H$ 步且处于片段 $B_j$ 的任意子轨迹，该窗口内策略所能获得的累积内在探索回报上界受控于质量缺口 $D_j$：*
   $$\sum_{t \in B_j} r_t^M \le \sum_{t \in B_j} \|\phi_m(s_{t+1}) - \phi_m(s_t)\|_2 \|z\|_2 \le H\Big[\epsilon_{\text{floor}} + (1 - \epsilon_{\text{floor}})\exp(-\alpha_{\text{warp}} D_j)\Big].$$

**直觉推论：** 与未扭曲的 METRA 相比，低质量或宏观 OOD 区域的探索天花板随 $D_j$ 指数级塌缩至 $H \epsilon_{\text{floor}}$；只要 $\lambda_m D_j + H (1-\epsilon_{\text{floor}})(1 - e^{-\alpha_{\text{warp}} D_j}) > 0$ 的复合机会成本大于收益，策略便不再有动机通过“缴纳少量罚款换取无限扩充劣质区域探索回报”来 hack 评价器。

### 12.2 命题 2：两空间不对称保守的零模仿偏置与有界次优分解

**命题 2（Realization-Invariant Support & Perturbation Decomposition）：**  
1. *（支持内无模仿偏置）：* 设目标配置 $m$ 存在某新颖微观实现轨迹 $\tau_{\text{new}} \in (\mathcal{S}_m \times \mathcal{A}_m)^H$，其关节与力矩分布可完全异于源数据 $\mathcal{D}_{\text{src}}$；若其在去本体化抽象映射下满足 $\text{dist}_{\mathcal{H}}(\bar{h}_{\tau_{\text{new}}}, \mathcal{H}_{\text{src},k}) \le \tau_k$ 且 $q_k^{\text{LCB}}(\tau_{\text{new}}) \ge q_k^{\min}$，则总质量缺口 $D(\tau_{\text{new}}) \equiv 0$ 且 METRA 收缩因子 $w(\tau_{\text{new}}) \equiv 1$，目标学习目标与无偏自由探索完全一致，**不引入向源控制动作坍缩的模仿偏置**。
2. *（次优性扰动界与失效边界）：* 限定在线自适应乘子 $\lambda_m \le \lambda_{\max}$，在固定探索表征项与目标策略类 $\Pi_m$ 上，若冻结评估估计累计缺口 $\hat C_m(\pi)$ 与目标真实人类评判累计缺口 $C_m^*(\pi)$ 在策略可达抽象集上的最大偏差为 $\sup_{\pi \in \Pi_m} |C_m^*(\pi) - \hat C_m(\pi)| \le \epsilon$，且 SAC 策略优化相对正则化目标的次优差为 $\delta$，则学得策略相对真实正则化目标的次优差满足标准扰动界：
   $$J_m^*(\pi^*) - J_m^*(\hat\pi) \le 2\lambda_{\max}\epsilon + \delta.$$

**诚实的边界声明：** 命题 2 只是三角不等式级别的紧致度诊断工具，而非全局收敛保证。它清楚指出了本方案可能失败的三大情形：（i）若目标本体宏观可到达集合 $\mathcal{R}_m(\mathcal{H})$ 与冻结支持集合 $\mathcal{S}_{\text{pref}}(\mathcal{H})$ 的交集为空或超出预算难以触及，模型将因缺乏有效梯度而停滞；（ii）集成成员在极窄未见方向上若产生高度相关的乐观外推误差，$\epsilon$ 仍可能放大；（iii）在线阶段 $\phi_m$、$\pi_m$ 与 $\lambda_m$ 三者耦合的非平稳动力学仍需靠实证消融（而非静态定理）检验其训练稳定性。

---

## 13. 工程配置、分阶段算力规划与里程碑止损门槛

### 13.1 关键超参数建议起点

| 组件／参数 | 建议起点 | 性质与调参纪律 |
|---|---|---|
| 集成规模 $E$ 与瓶颈 | $E=5$；2 层 Transformer，128 维 hidden，32 维球面 $h_B$ + Spectral Norm | 新方案配置，在源开发端确定后全部冻结 |
| LCB 惩罚系数 $\beta_{\text{unc}}$ | 从 $\{0.5, 1.0, 2.0\}$ 中按源验证集“正当样本 vs. 腐败样本分离度”选定 | 绝不使用目标样本或目标测试调整 |
| 支持半径 $\tau_k$ & $\eta_{\text{ood}}$ | $\tau_k$ 取留出源验证合格样本 $K=5$ NN 余弦距离的 95% 分位；$\eta_{\text{ood}} \in [0.5, 2.0]$ | 保证 95% 合法跨源本体样本在死区内不受拉回 |
| 离线腐败曝光权重 $\gamma_{\text{ood}}$ | 边界 $m_{\text{ood}} = 2.0$，$\gamma_{\text{ood}} \in [0.2, 1.0]$ | 仅使用抽象序列腐败，严禁引入目标数据 |
| METRA 扭曲参数 | $\epsilon_{\text{floor}} = 0.15$，收缩斜率 $\alpha_{\text{warp}} \in [2.0, 5.0]$ | 在 Stage 1 源开发配置验证后锁定 |
| 有界对偶乘子 $\lambda_m$ | 初始 $\lambda_0 = 0.5$，上限 $\lambda_{\max} = 5.0$，容忍缺口 $\delta_{\text{tol}} = 0.05$ | 触发上限即诚实记录硬件冲突 |
| 决策时钟与切片 | $\Delta\tilde t = 0.1$，$H = 32$ 步；回合随机相位偏移 $t_0 \sim \text{Uniform}\{0,\dots,31\}$ | 物理子步不整除时记录时间离散化误差 |
| 在线训练框架对齐 | Stage 1A：PyTorch `[C01]`；Stage 1B/2：MuJoCo Playground `[C10]`（MJX/Warp 并行） | 若采用 JAX 端并行加速训练 Warped-METRA，**必须先与 PyTorch `[C01]` 在相同 DMC 任务上验证曲线数值一致性** |
| 在线算力与预算 | Stage 0–1A：单卡 24–48GB GPU 可完成；Stage 1B/2：先实测 Playground GPU FPS 与 learner update-to-data ratio 再定总小时数 | 不凭空估计总工时，所有计算按实测吞吐回填 |

### 13.2 带止损门槛的里程碑计划（P0–P5）

| 阶段 | 核心交付物 | 进入下一阶段的硬性门槛（不通过即收缩或重构） |
|---|---|---|
| **P0：全网数据拉取与本地指纹审计** | 完成 `100STYLE`、`kine2go`、`ExORL`（多算法）、`MoCapAct`、`V-D4RL` 下载审计并生成 SHA-256 与取样清单；部署 `Uni-RLHF-Platform` `[C11]` | 确认 Stage 1A/1B/2 多质量正负池齐全、跨 take 划分无泄漏；确定 Track 2 起停是否达标或彻底砍掉 |
| **P1：底层基准与环境对齐** | 原生 PyTorch METRA、DoDont 复现、Playground/CEURL 无速度奖励环境、`手写启发式` 与 `冻结 VLM` 基线打通 | 原版 METRA 趋势可复现；`iod/metra.py` `_update_rewards` 隔离完成；若用 MJX，完成与 PyTorch 版数值对齐 |
| **P2：一次性标注与冻结评价集成训练** | 基于 `Uni-RLHF-Platform` 完成 200/500/1,000 预算标定；训练球面有界 $E=5$ 集成、支持库 $\mathcal{H}_{\text{src},k}$、校准参数并保存哈希 | 未见 take 与留出源本体排序准确率达标，且在 `100STYLE` 风格偏好反转语境上显著优于平局猜测 |
| **P2.5：离线反 Hacking 压力测试（关键门禁）** | **在跑任何目标 RL 前**，用白盒梯度攻击与四类腐败特征（抖动/滑步/倾角/断裂）攻击冻结评价器 | 确认腐败样本与对抗扰动均稳定触发高 $D_j$（AUROC $> 0.95$），无低分高分逃逸盲区 |
| **P3：Stage 0 & Stage 1A 先导验证** | `ExORL quadruped` $\rightarrow$ 3 组动力学压力配置 $\times$ 3 种子对比（v2.0 vs. v3.0 vs. 无偏好） | 证实 v3.0 的代理-真实背离度显著低于 v2.0，且能克服冷启动进入有效技能探索 |
| **P4：Stage 1A/1B 全量主实验与 RQ3 证成** | Stage 1A（10 基线 + 7 项消融 $\times$ 5 种子）+ Stage 1B（Go2/A1 $\rightarrow$ Go1/Barkour/Spot + 压力测试 $\times$ 5 种子）+ 盲评 | 证明优于手写启发式/VLM，并在低扭矩/不对称负载及跨四足本体上给出“微观偏离 + 宏观达标”替代实现证据 |
| **P5：Stage 2 人形扩展与设定 V 视觉验证** | H1 (`100STYLE` + `LAFAN1` + `MoCapAct`) $\rightarrow$ G1/Booster T1 风格反转实验 + `V-D4RL / ExORL MP4` 设定 V 测试 | 按实测成功范围如实撰写主张；失败边界、算力瓶颈与未达标语境完整公开 |

### 13.3 严格的结果解释规则

- 若仅 **Stage 1（参数化四足/简化双足）** 充分跑通而人形端受限于算力或自由度收敛不足：以参数化跨本体家庭作为主实证载体，将人形列为受限探索与失败分析，不夸大扩展成果。
- 若 **手写启发式或冻结 VLM** 在某项指标上与本方法持平：严格将该项排除出优势声明，仅保留其真正胜出的偏好反转风格与动力学适应场景。
- 若 **设定 K（运动学）** 成功而 **设定 V（真视觉）** 因遮挡噪声显著退化：明确把主结论限定为“跨本体运动学偏好迁移”，如实披露视觉提取瓶颈。
- 若模型分数上升但盲评或物理表现下降：一律定性为 **Reward Hacking 未被完全抑制**，禁止通过重训评分器或筛选种子美化曲线。

---

## 14. 预期贡献与明确非目标

**拟争取的 ICML 核心贡献：**
1. **清晰的问题定义与两空间不对称解法：** 提出并形式化了跨本体技能发现中的“冻结评价 OOD 悖论”，以宏观评价悲观保守 + 微观实现完全开放解决防 Hacking 与允许硬件特化之间的根本张力。
2. **偏好扭曲度量探索算法（Preference-Warped METRA）：** 通过质量缺口收缩 Lipschitz 度量上界并保持纯势能差分与有界对偶乘子，在消除往返刷分、符号反转和劣质区域探索逃逸的同时，保持跨本体策略的独立自主探索。
3. **可审计的抗捷径冻结接口与实证结论：** 结合球面谱归一化瓶颈、离线抽象特征腐败暴露、死区支持半径和完整强对照（含手写启发式、VLM 与 v2.0 对照），给出在未见动力学下“评价迁移 + 控制再特化”成立条件与失败边界的扎实实证。

**明确非目标：** 绝不宣称所有机器人拥有同胚运动流形；不从单目视频估计真实质量/惯量/接触力；不承诺零交互直接产出新策略；不宣称视觉评分等价于物理安全保证；不预先承诺任何特定顶会必定录用；不在本阶段引入 Flow Matching 或跨越任意物种（如四足直接迁向人形）的技能组合。

---

## 附录 A. 数据访问与小样本指纹（核验记录继承自 v2.0）

以下为 2026-11-28 实测核验记录。只下载并解析小样本，不代表整套数据已审计；未执行本方案训练与仿真验证。原始第三方数据不随本提案直接再分发，保留精确入口、字节数与 SHA-256 供独立复核。

### A.1 直接可访问的样本与下载入口

| 资产 | 官方入口／样本 URL | 核验结果 |
|---|---|---|
| Unitree G1 连续动作 | [G1 walk1_subject1.csv](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/g1/walk1_subject1.csv) | 2,670,866 字节，7,840×36 |
| Unitree H1 对应动作 | [H1 walk1_subject1.csv](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/h1/walk1_subject1.csv) | 1,940,499 字节，7,840×26 |
| AMP trot | [trot0.txt](https://raw.githubusercontent.com/escontra/AMP_for_hardware/main/datasets/mocap_motions/trot0.txt) | 19,401 字节，33×61，Wrap |
| AMP pace | [pace1.txt](https://raw.githubusercontent.com/escontra/AMP_for_hardware/main/datasets/mocap_motions/pace1.txt) | 286,962 字节，492×61，Wrap |
| AMP hop/turn | [hopturn.txt](https://raw.githubusercontent.com/escontra/AMP_for_hardware/main/datasets/hopturn/hopturn.txt) | 52,721 字节，90×61，Wrap |
| Loco 历史小样本 | [v0.4.1 walk_straight.npz](https://raw.githubusercontent.com/robfiras/loco-mujoco/v0.4.1/loco_mujoco/datasets/quadrupeds/real/mini_datasets/walk_straight.npz) | 562,200 字节，1,500 帧、39 数组 |
| ExORL 四足 random | [官方 ZIP](https://dl.fbaipublicfiles.com/exorl/quadruped/random.zip) | 7,868,802,766 字节；仅范围读取目录与 2 个成员，校验 CRC |
| ExORL 其他来源 | [官方 download.sh](https://github.com/denisyarats/exorl/blob/main/download.sh) | 可按 domain/algo 定位归档 |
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

### A.4 全网新增可访问数据集清单（访问等级 B，2026-12-01 全网检索核对）

以下资产于 2026-12-01 完成全网公开入口、模态结构与许可信息核对，列为访问等级 **B（待本地拉取并生成 SHA-256 指纹后升级为 A）**：

| 索引 | 数据集名称与公开入口 | 模态、规模与结构特征 | 核验许可条款 | 在本提案中的用途 |
|---|---|---|---|---|
| **[D14]** | **100STYLE**（[Zenodo 8127870][D14] / [主页](https://ianmason.ai/100style/) / [HF GLB](https://huggingface.co/datasets/codepawl/100style-glb) / [Retarget](https://github.com/orangeduck/100style-retarget)） | 超 400 万帧、100 种人类运动风格 mocap（BVH / FBX / GLB；涵盖平走、跑、侧步、怠速与过渡） | **CC-BY-4.0** | Track 1 风格偏好反转主池；经 `[D13]` 离线定向至 H1 |
| **[D15]** | **kine2go**（[HF `MIMUW-Robotics/kine2go`][D15]） | Unitree Go2 12-DoF 参考运动（canter/trot/动物定向）+ PPO 策略 + **每段 20 路扰动 rollout** | HF 公开数据卡（待本地复核细则） | **Stage 1B 四足源池**（天然包含正例与扰动次优池） |
| **[D16]** | **go2_object_approach_v1**（[HF `dancher00/go2_object_approach_v1`][D16]） | Unitree Go2 EDU 键盘遥操作接近-停止轨迹（LeRobot Parquet + 基座速度 + H.264 视频） | HF 公开数据卡（待复核） | Stage 1B / Track 2 实机遥操作减速停止补充参照 |
| **[D17]** | **MoCapAct**（[GitHub `microsoft/MoCapAct`][D17] / HF `microsoft/mocapact-data`） | 超 3 小时 `dm_control` CMU Humanoid 物理 rollout（HDF5）与单片段专家策略库 | **代码 MIT / 数据 CDLA-Permissive-2.0** | 填补 LAFAN1 缺物理模拟人形轨迹与次优负例的空白 |
| **[D18]** | **OGBench**（[Berkeley 镜像][D18] / [GitHub `seohongpark/ogbench`][C12]） | `antmaze` / `humanoidmaze` 离线目标条件 RL 轨迹（`pip install ogbench` 自动拉取） | 开源基准代码与公开数据镜像 | Stage 2 源端非最优导航运动补池（对齐 MuJoCo ≥ 3.1.6） |
| **[D19]** | **V-D4RL**（[HF `conglu/vd4rl`][D19] / [GitHub `conglu1997/v-d4rl`](https://github.com/conglu1997/v-d4rl)） | DMC `walker_walk / cheetah_run / humanoid_walk` 像素轨迹（`64px`/`84px`，`random` 到 `expert`） | 公开科研基准数据 | **扩展设定 V（真视觉关键点/像素迁移）主力池** |
| **[D20]** | **Minari**（[GitHub `Farama-Foundation/Minari`][D20]） | 标准化离线 RL 库（`antmaze-medium-play/diverse` 等，HF 原生拉取） | MIT / 开源基准协议 | **Stage 0 快速调试与低算力端到端校验** |
| **[D21]** | **Uni-RLHF**（[项目主页][D21] / [Offline RLHF][C11]） | ~15M 步众包人类偏好轨迹 + Vue/Flask 多反馈 Web 标注平台 | 开源研究平台（MIT / 对应仓库条款） | **直接复用标注平台执行 200–1,000 次对比标注** |
| **[D22]** | **G1 / Humanoid 扩展定向池**（[HF `openhe/g1-retargeted-motions`][D22] / HF `USC-PSI-Lab/Humanoid-X`） | 23-DoF G1 逆运动学重定向动作及大规模人体视频衍生关键点 | 上游含 **CC-BY-NC-SA 4.0**（Motion-X）等非商用条款 | 仅作 Stage 2 源侧多样化扩展备选，严守非商用隔离 |

---

## 附录 B. 代码复用台账

| 仓库 | 访问与许可状态 | 可复用组件与移植改造点 |
|---|---|---|
| [METRA][C01] | 官方源码可读（MIT / 上游 garage 保留文件头） | PyTorch 探索表征、对偶与 SAC；核心修改 `iod/metra.py` 支持序列 replay、偏好扭曲 Lipschitz 上界 $w(B_j)$ 与奖励隔离 |
| [Preference Transformer][C02] | 官方源码可读（MIT） | JAX/Flax 时序偏好结构参考；移植 PyTorch 轻量版并添加球面投影与谱归一化 |
| [BPref][C03] | 官方源码可读（MIT） | 离线偏好比较格式与分段数据管线；关闭在线主动查询 |
| [X-RLHF / xpref][C04] | 链接可定位，源码读取受阻 | 依据 RLC 2024 论文按冻结设定复现参照基线 |
| [Google XIRL][C05] | 官方源码可读（Apache 2.0） | 视频表征对比框架；注意 TCC 假设在循环风格运动上的局限 |
| [CDP][C06]、[HaSD][C07] | 官方仓库可定位，根许可待核 | 依据 AAMAS 论文实现冻结对比适配版，未核许可前不直接复制代码 |
| [PEAC / CEURL][C08] | 官方源码可读（MIT） | 复用质量/阻尼参数化变体环境生成脚本，剥离多本体策略预训练 |
| [Menagerie][C09]、[Playground][C10] | 官方模型/代码可访问 | 高吞吐 MuJoCo/MJX 环境与机器人 MJCF 资产；强制审查并替换内置任务追踪奖励 |
| [AMP_for_hardware][D03]、[FLD][R09] | 可读（AMP BSD 3-Clause；FLD 许可待细核） | 分别作为强运动先验与插值跟踪参照，独立隔离环境运行 |
| [URMA][R19] | 可读（MIT） | 参考无本体ID的通用关节/足部观测描述格式 |
| [RL-VLM-F][R11]、[RoboCLIP][R12] | 入口可访问，根许可待核 | 构造冻结基础模型评价对照，单列 API/推理预算 |
| [Uni-RLHF-Platform][C11] / [Clean-Offline-RLHF](https://github.com/pickxiguapi/Clean-Offline-RLHF) | 官方源码可访问（2026-12-01 核对） | **直接复用 Vue/Flask 多反馈比较标注界面**及偏好数据集格式 |
| [OGBench][C12] | 官方源码可访问（`pip install ogbench`） | 复用 `mujoco >= 3.1.6` 兼容的离线轨迹读取与环境接口 |
| [Minari][C13] | 官方源码可访问（MIT） | Stage 0 快速加载 `antmaze` 等混合质量离线控制数据集 |
| [MoCapAct][C14] | 官方源码可读（MIT / 数据 CDLA-2.0） | 复用 CMU Humanoid 物理回放与噪声 rollout 生成脚本 |
| [GMR (`robrosinc/GMR`)][C15] | 官方源码可访问（另见 `[D13]`） | 用于离线将 `100STYLE` / AMASS 动作批量重定向至源本体 H1 |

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

### C.3 实现入口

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
