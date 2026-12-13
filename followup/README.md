# 只运行缺少的 SDE 实验

在 Linux 仓库根目录使用已有 py312 训练环境。需要 Python 3.11/3.12、PyTorch（CUDA 版）、NumPy、SciPy、scikit-learn、pandas，完整版本范围见 [requirements.txt](../requirements.txt) 和 [基础依赖](../envs/requirements-cpu.txt)。新建环境按[根目录说明](../README.md)安装。无需 PyFMI、FMU 或访问旧服务器结果目录。

```bash
cd /root/semiparametric-estimation-SDE
git pull --ff-only
conda activate py312
OUT=/root/sde-confirm-v1 GPU_WORKERS=4 DEVICE=cuda bash run_followup.sh
```

最后一行是完整的增量入口。单张 A800 默认 4 个进程，建议在 tmux 中运行。可调 GPU_WORKERS，建议让正在运行的 HVAC 保留资源。重复同一命令会从已完成轨迹续跑。同一目录有进程锁，代码或环境签名变化时拒绝混合。每条轨迹完成后原子写入 raw/，中断中的轨迹需重算。执行失败会返回非零状态。不要启动旧版 run_all.sh 或重复启动 HVAC。

```bash
OUT=/root/sde-confirm-v1 bash run_followup.sh --plan
OUT=/tmp/sde-smoke-v1 DEVICE=cpu GPU_WORKERS=2 bash run_followup.sh --smoke
```

预览只读。冒烟测试每场景一条、训练一轮、更新一步，只验证流程。须与正式结果分目录。默认输出在 runs/followup。plan.json 保存工作清单、旧估计和代码指纹。执行完看 decision.csv，再按 summary.csv 核对各方法 RMSE、平均有符号相对误差、触边率、求解状态和区间。paired.csv 保存每条轨迹的相对平方误差，逐次估计、历史和标准误见 raw/*.json。

## 预先固定的比较

|场景|N 与种子|主估计量|实验问题|
|---|---|---|---|
|hybrid|2,000，742000–742049|双 L2|强混杂下，换初值、增大参数学习率、延长训练能否消除 Joint 的劣势？|
|excitation|5,000，742100–742149|原 Full|独立激励较明显时，原有点估计精度能否复现？|
|scalarB|10,000，742200–742249|原 Full|固定 h=0.028928119501548284、ρ=0.5，以新种子复核探索中选出的 B。|

前两组令 m=tanh(Z₁Z₂)，D=a m+tanh(U)，g=0.8m+0.5 exp(−(Z₁−Z₂)²)。漂移为 −Y+θD+0.5 tanh(θD)+g，扩散系数 0.1，真值 2。依次取 a=20 和 3。独立二阶振子的频率为 0.4、0.4、2。预热 20 时间单位，每个观测区间十个模拟子步。见 [hybrid.py](hybrid.py)。B 的数据生成和传统方法沿用 [models.py](../experiments/models.py) 与 [estimators.py](../experiments/estimators.py)。

每条新轨迹只模拟一次。比较 Full、双 L2、Joint NN、Physics、Series、SMD、Backfit 和已知 g 的 Oracle。只跑无 CF。两种 DML 固定更新 10 步并拟合末端诊断；每次两个网络各 100 轮。在 [learn.py](learn.py) 与 [iteration.py](iteration.py) 中对标准化目标的 MSE 加 λ 乘各层权重矩阵平方和，不罚偏置。Full 额外惩罚为零，双 L2 的 ε、G 都为 0.001。两者保留原 AdamW weight decay 0.0001。

Joint NN 使用相同的 3×128 SiLU、批量 1,024、网络学习率 0.001；普通初值 1.2 和纯机理初值各配参数学习率 0.01、0.03。每条训练路径只训练一次，记录 100、300、1,000、2,200 轮。最后一档与 DML 含诊断的网络训练轮数相同，实际耗时可不同。按整组 RMSE 取最强 Joint 对照，禁止逐条挑最小误差。

**strong 是本次设定的严格筛选标签。** 主估计量相对 RMSE ≤5%，低于所有同组可行对照（含另一种 DML），最强 Joint 的 RMSE 至少为其两倍，主估计量减各可行对照的配对 95% 区间上端均小于零，且求解状态全部成功。Oracle 不计排名。区间按轨迹重采样 10,000 次，未作多重比较校正。两倍是点估计比值，区间检验的是差异方向。该标签不构成普遍最优的证明。未达标保留 not_confirmed。三个场景分别报告。

## 旧数据的增量筛选

[run.py](run.py) 另读取 [压缩记录](../results/formal/raw.jsonl.xz)。N=20,000 的 A1、B，以及 MM-A/B/C 各取 ρ=0、0.9，共八组各取原始 rep 0–9。按原种子和原模拟器重建 80 条轨迹，仅新增双 L2 和非对称惩罚 (0.0001, 0.01)，共 160 次拟合。旧 Full、Joint 和传统基线直接取归档。多参数误差对各参数先除以真值再平方平均。screen_only 只用于判断是否值得后续验证。未增加 CF、固定样本量步长扫描、Capacity 或 N=50,000。

[HVAC 启动脚本](start_hvac_l2.sh) 单独存档，ε 和 G 惩罚分别为 0.0001、0.001。只有在确实需要恢复该独立任务且原进程已退出时才在原环境执行 `bash followup/start_hvac_l2.sh`，原默认目录 /root/hvac-l2-v1。依赖见根 README 的 FMU 环境部分。
