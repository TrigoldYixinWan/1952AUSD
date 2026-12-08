# 本地数据集下载与分类整理汇总报告

## 1. 安全与完整性核验结果
- **防泄漏双轴校验（Take 轴 + 留出本体隔离）：** `True`（共锁定 `437` 个独立 `source_take`，`train / reference / calib / test` 重叠为 **0**，留出靶机 `g1` 已完全隔离至 `held_out_quarantine/`）。
- **Tier-A SHA-256 指纹核验：** 全部 `6` 份基准小样本与原提案附录 A.2 完全一致。
- **磁盘去重方式：** `data/organized/` 通过 NTFS 硬链接（`os.link`）指向 `data/raw/`，几乎零额外磁盘占用。

## 2. 四足家族（Quadruped）整理汇总
- **总条目数：** `380`（纳入源端 USD 池 `359` 条，剔除特技动作 `21` 条），有效数据体量 `6438.56 MB`。
- **分类目录与职责：**
  - `data/organized/quadruped/source/steady/a1_amp_and_loco/`：Unitree A1 标准步态参考（`AMP_for_hardware` 标记 `steady_only` + `LocoMuJoCo v0.4.1`）。
  - `data/organized/quadruped/source/steady/go2_kine2go_clean/`：Unitree Go2 多步态干净参考（canter/trot/pace/run/circle_walk/left_turn 等 9 个非特技动作）。
  - `data/organized/quadruped/source/transitional/go2_kine2go_perturbed/`：对应上述 9 个动作的 20 路扰动物理 rollout（含 `.pkl` 与 `.mp4`），专供失稳恢复过渡训练。
  - `data/organized/quadruped/source/transitional/ogbench_antmaze/`：`OGBench antmaze-medium-navigate` 导航与转向过渡轨迹。
  - `data/organized/quadruped/source/mixed_exploration/exorl/{random,icm,diayn,proto}/`：通过 ZIP64 精确抽取的四质量梯度全向探索池（每算法 30 NPZ + 20 MP4，共 200 文件）。
  - `data/organized/quadruped/excluded_non_locomotion/kine2go_tricks/`：已隔离 `ai4_dog_synth_half_flip_jump` 非移动特技动作。

## 3. 人形家族（Humanoid）整理汇总
- **总条目数：** `887`（纳入源端 USD 池 `232` 条，剔除戏剧风格 `626` 条，隔离留出 G1 `29` 条），有效数据体量 `8419.73 MB`。
- **分类目录与职责：**
  - `data/organized/humanoid/source/steady/100style/{smooth_low_impact,agile_energetic,cautious_stable,suboptimal_or_asymmetric}/`：从 `100STYLE` 100 种风格中依据 `Dataset_List.csv` 精选 23 种高物理价值风格，保留全部 `FW/BW/SW/FR/BR/SR/ID` 全向移动并附带 `Frame_Cuts.csv` 裁切区间。
  - `data/organized/humanoid/source/transitional/100style_tr/`：上述精选物理风格的官方过渡录段（`TR1/TR2/TR3`），同样附带裁切区间。
  - `data/organized/humanoid/source/steady/lafan1_h1_h1_2/`：Unitree H1 与 H1_2 配对连续运动 CSV，专门用于跨本体 H1 <-> H1_2 标尺锚定。
  - `data/organized/humanoid/source/mixed_quality_physics/mocapact_sample/`：`MoCapAct sample/small` 18 个 CMU Humanoid 物理模拟 HDF5（每段 20 条不同质量 rollout）。
  - `data/organized/humanoid/source/transitional/ogbench_humanoidmaze/`：`OGBench humanoidmaze-medium-navigate` 全向迷宫导航过渡轨迹。
  - `data/organized/humanoid/excluded_theatrical/`：已隔离 `Zombie / Dinosaur / FairySteps / Drunk` 等 77 种戏剧/表演风格，严防污染支持半径。
  - `data/organized/humanoid/held_out_quarantine/`：**严格隔离区**——存放 `LAFAN1 g1/` 与 `openhe/g1-retargeted` 参考动作，禁止进入任何离线训练与校准。

## 4. 数据索引清单
- [quadruped_index.jsonl](file:///d:/CursorRepos/PLUSD/data/manifests/quadruped_index.jsonl)
- [humanoid_index.jsonl](file:///d:/CursorRepos/PLUSD/data/manifests/humanoid_index.jsonl)
- [dataset_inventory.json](file:///d:/CursorRepos/PLUSD/data/manifests/dataset_inventory.json)
- [download_receipt.json](file:///d:/CursorRepos/PLUSD/data/manifests/download_receipt.json)
