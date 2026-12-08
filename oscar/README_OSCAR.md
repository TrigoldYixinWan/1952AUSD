# PLUSD 在 Brown OSCAR 上运行

## 存储

| 路径 | 配额与用途 |
| --- | --- |
| `~/` | 100 GB，存放代码和 Conda 环境 |
| `~/data` | 课题组共享的长期存储，重要结果复制到 `~/data/plusd/` |
| `/oscar/scratch/$USER` | 512 GB 软配额、12 TB 硬配额，存放模型、缓存、日志和运行结果。文件连续 30 天未被访问可能被清理 |

以 `checkquota` 显示的账户配额为准。[OSCAR 存储文档](https://docs.ccv.brown.edu/oscar/managing-files/filesystem)

## 四步部署

1. **安装 SSH 公钥并测试（仅首次）。** 在 Windows PowerShell 中运行，把 `YOUR_BROWN_ID` 换成自己的 Brown 用户名。已有 `id_ed25519` 密钥时跳过生成命令。

   ```powershell
   ssh-keygen -t ed25519
   Get-Content "$HOME/.ssh/id_ed25519.pub" | ssh YOUR_BROWN_ID@ssh.ccv.brown.edu "umask 077; mkdir -p ~/.ssh && sed 's/\r$//' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
   ```

   连接 Brown 校园网或 VPN，将以下条目加入 Windows 的 `$HOME/.ssh/config`。上传需要在远端执行 `tar`，因此别名指向支持 SSH 命令的校园登录端点。[Brown SSH 公钥配置](https://docs.ccv.brown.edu/oscar/connecting-to-oscar/ssh/ssh-key-login-passwordless-ssh/mac-linux-windows-powershell)

   ```sshconfig
   Host oscar-transfer
       HostName sshcampus.ccv.brown.edu
       User YOUR_BROWN_ID
       IdentityFile ~/.ssh/id_ed25519
   ```

   ```powershell
   ssh oscar-transfer true
   ssh -o BatchMode=yes oscar-transfer true
   ```

   第一次连接时核对主机密钥。若私钥设了口令，先用 `ssh-add` 将它加载到已运行的 Windows `ssh-agent`。

2. **同步项目。** 在本地 PLUSD 根目录运行。

   ```powershell
   ./oscar/sync_to_oscar.ps1
   ```

   本地已有 V-JEPA 2 权重时可加 `-IncludeVjepa`。默认由环境作业下载模型。以下作业命令使用默认目标 `~/projects/PLUSD`。

3. **初始化目录并安装环境。** 用 `ssh oscar-transfer` 登录 OSCAR，然后运行。

   ```bash
   bash ~/projects/PLUSD/oscar/setup_oscar_remote.sh && sbatch ~/projects/PLUSD/oscar/setup_env_slurm.sh
   ```

   等环境作业显示 `COMPLETED` 且退出码为 `0:0`。初始化脚本会在 scratch 中创建 Slurm 日志目录，并保留项目里已有的非空模型或结果目录。若回退到 CUDA 12.1 的 PyTorch wheel，环境作业会安装兼容的 Transformers 5.0.0。[PyTorch wheel 版本](https://pytorch.org/get-started/previous-versions/) · [Transformers 5.0.0 的 PyTorch 版本检查](https://github.com/huggingface/transformers/blob/v5.0.0/src/transformers/utils/import_utils.py)

4. **验证 GPU，再提交正式实验。** 先提交冒烟测试，确认 CUDA、MuJoCo EGL、V-JEPA 2 FP16 前向和 PLUSD 测试均通过。

   ```bash
   sbatch ~/projects/PLUSD/oscar/smoke_gpu_debug.sh
   ```

   冒烟作业成功后运行。可在 `--export` 中添加 `EVAL_EVERY=50` 调整评估频率。

   ```bash
   sbatch --export=ALL,ROBOT=unitree_a1,EPISODES=500,SEED=42 ~/projects/PLUSD/oscar/run_usd_gpu.sh
   ```

## 查看作业和结果

- 用 `myq` 查看自己的队列，`allq gpu` 查看 GPU 分区队列，`condos` 查看 condo 资源，`checkquota` 查看存储使用情况。
- 将 `JOB_ID` 换成提交时获得的编号，运行 `sacct -j JOB_ID --format=JobID,JobName,State,ExitCode,Elapsed`。日志位于 `/oscar/scratch/$USER/plusd/logs/`。
- 正式运行的默认输出位于 `/oscar/scratch/$USER/plusd/results/usd_experiments_v3/$ROBOT/`。作业日志会打印实际路径，完成后把需要保留的产物复制到 `~/data/plusd/`。
- 浏览器中可使用 [Open OnDemand](https://ood.ccv.brown.edu)。
