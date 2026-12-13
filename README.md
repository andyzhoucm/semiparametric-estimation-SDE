# 单条长轨迹下的 SDE 半参数估计

[论文源文件](main.tex) · [参考文献](main.bib) · [实验设计](#实验设计) · [服务器执行说明](AGENTS.md)

沿一条轨迹同时估计机理参数和未知加性漂移。每次 Gauss–Newton 更新前，使用全部区间重新拟合残差和漂移导数的条件均值。论文中的数值实验和数值附录保留自[上一版](https://github.com/andyzhoucm/semiparametric-estimation-dynamic-systems/tree/13434a14866f3266a518dc0e05a21809fa7f58ea)，其中的数字来自旧版分折算法。这里的脚本生成新版实验，运行后不会改写论文。

## 一键续跑 SDE 与 HVAC 历史消融

已归档 [3,630 项 SDE 结果与论文取舍](results/README.md)。在原 A800 的 py312 环境与仓库根目录执行

```bash
nohup bash run_combined.sh > /root/dml-combined.log 2>&1 &
```

[合并运行说明、依赖与五组消融设计](followup/COMBINED.md) · [原 SDE 补跑计划](followup/README.md)

默认复用 /root/sde-confirm-v1 和 /root/hvac-l2-v1/hvac。并行处理 230 个 SDE 任务与 25 个 HVAC 任务，自动跳过已完成工作。主日志出现 DONE 后取 **/root/dml-combined-v1/dml_report.zip**。只预览可用 `bash run_combined.sh --plan`。下文为从头复现旧版的说明。

## 原版完整实验（从头复现时使用）

在仓库根目录、下述训练环境中运行

```bash
bash run_all.sh
```

默认使用 CUDA，依次检查环境、并行启动 SDE 模拟和 HVAC 数据采集、并行拟合 HVAC，自动写入 `results/formal/`。没有 CUDA 或指定版本的 FMU 会退出并报告原因。该命令不安装环境。可用下列命令指定服务器目录和并发数。

```bash
OUT=/root/sde-formal CUDA_VISIBLE_DEVICES=0 GPU_WORKERS=4 CPU_WORKERS=8 HVAC_WORKERS=4 bash run_all.sh
```

- SDE 以“一个设计 × 一个重复”为任务。默认每张可见卡 4 个独立训练进程，按卡轮转。RFF 另开 8 个 CPU 进程，单进程 BLAS 限 1 线程。HVAC 采集调用 PyFMI，单次自然轨迹采集并发 2 条，拟合阶段默认并发 4 组配置。单条轨迹内的时间递推和迭代更新有先后依赖。
- 这些是起始并发数，未在 A800 上调优。显存或主存不足时可调低并发后重跑。默认全套有 3,930 个配对模拟任务，每个设计最多 100 次，另有 5 组 HVAC。训练量较大，建议用 tmux 或调度器。
- 中断后用同一命令、同一 OUT 续跑。已完成的模拟 JSON、采集检查点、HVAC 拟合文件会复用，未完成的单次拟合重新开始。请勿并发写同一目录。更改代码、任务集合、设备类型、重复数或 FMU 路径时使用新 OUT。
- 只运行 SDE 不需要 FMU。如下命令相互独立，缩小测试和正式输出分开。

```bash
bash run_all.sh plan
bash run_all.sh smoke
DEVICE=cuda OUT=/tmp/sde-cuda-smoke bash run_all.sh smoke
bash run_all.sh sde
bash run_all.sh hvac
DEVICE=cpu OUT=/tmp/block-check bash run_all.sh sde --groups blocks mixing capacity --reps 2
OUT=/tmp/sde-pilot bash run_all.sh sde --groups scalar ablation --reps 2
```

`smoke` 默认 CPU，每组取第一个设计，400 个区间、2 次重复、2 次更新、每次训练 2 轮。还检查解析导数、分折、W₂、合成 HVAC 回归与 Neural ODE 的前向和反向计算。它不采集 FMU 数据。指定 `--reps` 可覆盖各组重复数，范围 1 到 100。

## 环境安装

Linux x86-64，Bash、Git、util-linux 的 flock、Conda。下面给出一套训练环境，已有环境可直接自检。CUDA 轮子要与宿主 NVIDIA 驱动兼容。以下采用 CUDA 12.4 版 PyTorch，代码不编译 CUDA 扩展。

```bash
conda create -y -n sde-train python=3.12 pip
conda activate sde-train
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
python envs/check.py full --cuda
```

训练与绘图只需 [requirements.txt](requirements.txt) 及其引用的 [科学计算依赖](envs/requirements-cpu.txt)，包括 PyTorch、NumPy、SciPy、pandas、Matplotlib、scikit-learn。树模型用 sklearn。纯 CPU 可把安装 PyTorch 的索引换成 `https://download.pytorch.org/whl/cpu`，自检去掉 `--cuda`，运行时加 `DEVICE=cpu`。

### HVAC 采集环境与外部文件

PyFMI 使用独立解释器。下列命令在训练环境激活时执行。已有能加载原 FMU 的解释器可直接设置 FMUPY，跳过创建步骤。

```bash
conda env create -f envs/fmu.yml
conda create -y -p "$HOME/.dml-fortran" --override-channels -c conda-forge libgfortran4
export FMUPY="$(conda run -n dml-fmu python -c 'import sys; print(sys.executable)')"
export FMU=/root/boptest-simulator/testcases/bestest_air/models/wrapped.fmu
bash envs/fmu-python envs/check.py fmu --fmu "$FMU"
```

- [envs/fmu.yml](envs/fmu.yml) 包含 Python、PyFMI 2.14.1、NumPy、SciPy、pandas、Matplotlib。包装脚本只为采集进程设置动态库路径。旧 Fortran 库装在别处时设置 FORTRAN_PREFIX 为含 `lib/libgfortran.so.4` 的环境目录。
- 沿用服务器原 [BESTEST Air](https://github.com/ibpsa/project1-boptest/tree/master/testcases/bestest_air) 的 `models/wrapped.fmu`。文件未随仓库发布。默认路径如上，SHA-256 必须为 `158008fa3b635280a67dfed8bab5804d1f9a96d218b467dfebab77e5cbf8b86a`。自检会实际加载模型。其他版本可能改变数据，不能用改哈希的方式替换。
- 五组 Stage 1 校准候选值在仓库中。运行时重新采集自然轨迹与独立干预测试集，沿用校准候选值。详情见 [Stage 1](experiments/hvac_dt5/STAGE1.md)。

## 实验设计

基础步长为 `h = 0.01 (N/2000)^(-0.34)`。每个观测间隔内部模拟 10 步，估计统一取左端点。各方法在同一重复中使用相同数据。重复编号从零开始，种子为 271828 加编号。独立训练轨迹另加 10000。除明确指定外，模拟使用一条轨迹。相同编号在不同设计间复用随机数，不应把这些设计视作独立重复。

| 组 | 设定 | 每格重复 | 研究问题 |
|---|---|---:|---|
| scalar | 二维 Z，A/B/C，N 为 2000、5000、10000、20000、50000。另有一维 A1，N 为 2000、10000、20000 | 100 | 估计误差、正态近似、区间覆盖 |
| ablation | B，N 为 10000、20000，初值 0.6 至 3.4，间隔 0.4 | 30 | 更新条件均值、导数修正和初值的影响 |
| blocks | B，N 为 10000，交替块长 1、10、50、100、500、5000 | 50 | 时间邻近性、训练量与轨迹来源 |
| mixing | 协变量振子的时间倍率 0.25、0.5、1、2、4、8 | 50 | 协变量变化速度对分折的影响 |
| capacity | RFF 维数 16、32、64、128、256、512 | 50 | 学习器容量与样本复用 |
| mm | Michaelis–Menten，三参数，Z 维数 1、2、6，ρ 为 0、0.3、0.6、0.9，N 为 20000 | 50 | 相关性、维度与识别强度 |
| mesh | B，N 为 10000，基础步长乘 1、5、10、100 | 50 | 固定样本数时信息量与离散化偏差 |
| horizon | B，Nh 固定为 100，N 为 2000、5000、10000、20000 | 50 | 固定时长下的采样频率 |
| HVAC | 五秒间隔，五组配置，七个系数，九种方法 | 5 组 | 参数偏差与独立预测表现 |

### 漂移与估计方法

A 沿用加性正弦与双曲正切，A1 只保留第一项。B 使用讨论过的复合振荡函数。C 使用局部高斯峰、斜向凹谷与有理交互项。令 x、y 分别为 Z 的前两个分量。

```text
A = 0.35 sin(x) + 0.2 tanh(y)
B = 0.5 tanh(1.5 sin(2x+y) - 1.2 cos(x-2y)) + 0.3 sin(2xy)
C = 0.7 exp(-2(x-0.6)^2-(y+0.5)^2) - 0.45 exp(-(x+y)^2) + 0.5 xy/(1+x^2+y^2)
```

MM 采用有理函数、局部高斯项和饱和交互，真值为 (1, 2, 0.5)。ρ 控制对数底物浓度与第一协变量的关联。模拟器中的非有界漂移与神经网络用于数值研究，论文的有界性、联合熵及拟合速率条件需另行验证。

- scalar、mm、mesh、horizon 比较已知 g 的 oracle、忽略 g 的 physics、局部线性或加性样条回代、联合级数剖面最小二乘、级数最小距离 SMD、联合训练机理与 MLP 的 joint、ldml_style、全样本 full、对半分折 half。SMD 和 LDML 是本模型下的实现。LDML 将单轨迹分成三段，轮换 pilot、nuisance 和评价角色，固定 nuisance 解分数方程。相邻段存在依赖。
- ablation 比较 full、stop、frozen、joint。stop 每轮重新拟合残差，更新时去掉条件导数修正。frozen 在初值拟合一次两项，此后固定。joint 直接最小化漂移预测损失。
- blocks 的 same 用同一条路径的互补块训练，independent 用第二条独立路径的互补块，own 在每半组上各自训练和评价。三者都用半数样本训练每个回归，再合并全部评价行的矩。full 用全部样本拟合一次。比较 same 和 own 可控制单次训练量。mixing 和 capacity 比较 full、half、奇偶、连续五折以及十块中剔除评价块与左右邻块的方案。后两种的训练量不同。三组均使用样条加 RFF 岭回归，默认 24 个随机特征。
- 神经 nuisance 分别拟合残差与结构导数。训练集标准化，三层各 128 单元，SiLU、AdamW、批量 1024、固定 100 轮，冷启动。以漂移为单位，更新矩阵为 wᵀw/N + I/N，对应增量尺度 λ=h²/N。默认更新 10 次并在终点重新拟合，报告最后一轮。参数投影至预设区间并记录触边。固定轮数与投影是数值设置，理论中的 T_N 依赖未知混合常数。
- HVAC 比较 OLS、样条剖面、随机森林 PLR、梯度提升 PLR、MLP PLR（分折和全样本）、迭代估计（分折和全样本）及 Neural ODE。分折沿用原训练日和隔离区，MLP 固定轮数。全样本只合并已构造好的区间，不跨不同日记录拼接增量。线性结构的导数目标固定，G 只拟合一次。Neural ODE 以五秒 Heun 积分预测 300 秒，最多 300 轮。参数误差以校准候选值为参照，没有物理真值。另报告独立自然日期上的背景重拟合增量误差、独立干预 A/B 增量和累计误差。

## 输出与解读

| 相对 OUT 的路径 | 内容 |
|---|---|
| pipeline.log、environment.txt、risk.txt | 执行日志、训练环境版本、论文风险恒等式与相位积分检查 |
| sde/manifest.json、raw/ 下的 JSON、failures.json | 计划、代码摘要、每次估计和轨迹诊断、失败任务。三者均在 sde/ 内 |
| sde/estimates.csv、iterations.csv | 分参数估计与每轮参数、误差、标准化分数范数、步长、最小特征值 |
| sde/summary.csv、各组 CSV 和 PDF | 偏差、RMSE、经验标准差、覆盖率、W₂、触边率及图形 |
| sde/paired.csv | 每个方法的平方误差减去 full 的平方误差，报告均值及 Monte Carlo 标准误 |
| hvac/comparison.csv、summary.csv、comparison.pdf | 五组共 45 行、分方法汇总和图 |
| hvac/pending/、hvac/code/runs/ | 参数、干预预测曲线、采集数据和 Neural ODE 检查点 |

w2_mc 将估计误差除以 Monte Carlo 样本标准差，保留偏差。w2_centered 另行扣除平均偏差。w2_se 使用逐次估计的标准误。W₂ 用经验分位函数与标准正态分位函数的平方差积分计算。覆盖率使用近似鞅夹心标准误和 1.96 临界值，属于诊断指标。未估计标准误的方法留空。g_rmse 比较评价行上的残差回归预测与真实 g，包含参数误差和离散化影响。success_rate 反映求解器状态或迭代是否执行完，收敛需同时检查 score、步长及触边率。保留所有有限估计，异常任务导致非零退出，修复后重跑。仅重新生成 SDE 汇总可执行 `python experiments/report.py results/formal/sde`。

## 文件与职责

| 文件 | 用途 |
|---|---|
| main.tex、main.bib | 论文主文、原实验、主要证明和参考文献 |
| reuse-proof.tex | 全样本统一界及固定字典的充分条件 |
| risk-main.tex、risk-proof.tex、check-risk.py | 扩散过程分折风险例子、证明与数值校验 |
| run_all.sh、experiments/pipeline.py | 路径、目录锁、自检、阶段调度和 HVAC 汇总 |
| experiments/suite.py | 设计网格、重复配对、进程池和原子检查点 |
| experiments/models.py、estimators.py | SDE 模拟与解析导数、传统基线及冻结分数求解 |
| experiments/learn.py、iteration.py | PyTorch 回归和联合训练、RFF、分折、LDML 与迭代 |
| experiments/report.py、check.py | 表图、距离与数值测试 |
| experiments/hvac.py | 采集、八种回归估计、调用 Neural ODE、独立测试 |
| experiments/hvac_dt5/configs、code/prepare_suite.py | 每组采集及校准配置、校验与创建工作区 |
| hvac_dt5/code/src 下的 simulator、features、stage1 | FMU 调用、热量与时滞特征、A/B 筛选采集和设计矩阵 |
| 同目录 stage2 | generate 采集自然运行，repo_euler 构造左端点，dml 与 g_only 读入特征，cold_refit 划分日期，neural_ode 训练动力学基线 |
| envs/check.py、fmu-python | 训练和采集依赖自检、隔离 FMU 动态库 |

在根目录用 `tectonic main.tex` 编译，或安装含算法宏包的完整 TeX Live 后执行 `latexmk -pdf main.tex`。首次使用 Tectonic 需要下载宏包。
