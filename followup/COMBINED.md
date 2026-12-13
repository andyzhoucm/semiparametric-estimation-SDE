# 一键补跑 SDE 和 HVAC

在已有 A800 的 py312 环境、仓库根目录执行。以前按默认命令启动的 SDE 补跑可以继续运行。只需启动一次合并入口。

```bash
cd /root/semiparametric-estimation-SDE
git pull --ff-only
conda activate py312
nohup bash run_combined.sh > /root/dml-combined.log 2>&1 &
```

第一次执行约定使用下列目录。使用自定义目录时请沿用原 SDE 结果位置，并确保各目录独立。所有路径可在命令前通过环境变量指定。

|环境变量|默认目录|内容|
|---|---|---|
|HVAC_BASE|/root/hvac-l2-v1/hvac|只读。已有自然运行、A/B 对照、配置和参考向量|
|SDE_OUT|/root/sde-confirm-v1|现有 SDE 补跑的断点和结果|
|HISTORY_OUT|/root/hvac-history-v1|历史输入消融的断点和结果|
|REPORT_OUT|/root/dml-combined-v1|两个日志和最终 dml_report.zip|

Linux、Python 3.11/3.12、CUDA 版 PyTorch 2.5+ 及 [科学计算依赖](../envs/requirements-cpu.txt)。具体安装见[根目录说明](../README.md)。无需安装 PyFMI 或加载 FMU。必须保留 HVAC_BASE 下的 code/runs/pending*/raw/*/intervals.csv.gz、五组训练数据对应的 observations.csv.gz、code/configs、references 和 pending 的逐组 CSV 及 validation/pairs.csv.gz。脚本核对时间网格、三处历史锚点、参考参数和原干预指标。若缺文件请先核对 HVAC_BASE，不要用旧七天版数据替代。

## 检查进度和续跑

```bash
tail -n 12 /root/dml-combined.log /root/dml-combined-v1/{sde,hvac}.log
find /root/sde-confirm-v1/raw -name '*.json' | wc -l
find /root/hvac-history-v1/raw -name '*.json' | wc -l
```

总计 230 个 SDE 轨迹任务、25 个 HVAC 训练任务。两组并行，默认 GPU_WORKERS=4、HVAC_WORKERS=2。旧 SDE 进程仍在运行时，合并入口等待同目录的 SDE 锁，HVAC 可同时启动。旧进程结束后检查已有文件、补齐未完成项、重建汇总。中断后原命令续跑，显存不足可先停合并入口，确认其子进程退出后使用 `GPU_WORKERS=2 HVAC_WORKERS=1 bash run_combined.sh`。HVAC 保存 G 和每轮完成记录，SDE 按轨迹保存。配置指纹不一致时会拒绝混合结果。不要直接编辑旧 SDE 脚本。

只有主日志出现 DONE 才取 **/root/dml-combined-v1/dml_report.zip**。包中含汇总、指标差、配对估计、迭代历史、配置和校验值，不含原始 HVAC 观测、模型权重及日志。任一组失败时另一组继续，旧 ZIP 若已存在会保留至下一次成功。

- `bash run_combined.sh --plan` 仅读取清单、输入文件及预计任务数，不训练。
- `bash run_combined.sh --smoke` 使用原有数据，在三个输出目录名后追加 -smoke。SDE 做 11 个缩小任务，HVAC 仅第一个 seed、每个网络一轮、两次更新，结果不可用于论文。
- 单独运行 HVAC 可用 `DEVICE=cuda python -u followup/history.py /root/hvac-l2-v1/hvac /root/hvac-history-v1 --workers 2`。回到合并入口即可复用其结果。

## 研究问题和解释

[SDE 增量方案](README.md) 保持不变，包含 150 条独立新轨迹、80 条旧轨迹的正则化筛选。原 3,630 项不会重新运行。重点看 sde/decision.csv 和 sde/summary.csv。

HVAC 使用原七参数线性漂移，严格左端点 5 秒，使用 20261130、20261201、20261203、20261204、20261205 五组。先固定每种网络内部的结构和学习规则，再改变可见历史。G 与 ε 同时改变输入，不能把效应单独归于 G。主比较为固定第 10 次更新后、两折以外的 Transformer 361 点与 3 点的逐组差值。

|名称|可见外生观测|训练方式|用途|
|---|---|---|---|
|mlp3|3 点|全样本|匹配的稀疏 MLP|
|mlp361|361 点|全样本|MLP 内比较历史信息|
|transformer3|3 点|全样本|匹配的稀疏 Transformer|
|transformer361|361 点|全样本|主要候选方法|
|transformer361_cf|361 点|按原两折划分|比较分折和全量训练的综合差异|

- 稠密组读入过去 30 分钟至当前时刻，每 5 秒一条。稀疏组仅用 −1800、−600、0 秒的观测，按最近可用值向前填充到同一网格，保留相同的输入维度、模型参数量与训练预算。没有 t+5，输入不含室温和加热功率。稀疏组使用与新版相同的信息，但重新匹配训练方式，因此需要补跑。
- MLP 三层宽 128、SiLU。Transformer 将前 360 点切成 72 个五点块，另加当前点，共 73 个 token，4 层 8 头、宽 128。两者 dropout 0.1，AdamW 学习率 0.00015、weight decay 0.001、batch 256。每次冷启动，训练侧整日验证，最多 12 epoch、patience 3。选择轮数后重新初始化并在该侧全部可用行拟合。全样本组留首个训练日选轮数再用全部行重拟合。CF 组按原 fold_plan 留出评价折，训练侧保留原隔离区。CF 改变了可用训练量，且参数跨轮共享。
- 固定 G，每轮重新拟合 ε。主结果 fixed 固定 10 步，另一次拟合只计算终点 score。辅助结果 minscore 取 θ₀ 至 θ₁₀ 最小 score 的输入参数。两种规则共用训练，不能逐组择优。历史版本最多 30 轮，另有不同的特征与停止策略。本次为匹配消融，不声称复刻旧版。
- [历史参数](historical_hvac.csv) 取自[原始归档](https://github.com/andyzhoucm/semiparametric-estimation-dynamic-systems/blob/13434a14866f3266a518dc0e05a21809fa7f58ea/results/hvac_dt5_five_seed_20261203/five_seed_three_method_parameters.csv)的 Iterative DML 行。historical_dml 直接用这五组系数评估，重新校准背景并计算同一 A/B 误差，未重训旧 Transformer。原有十种方法沿用本轮服务器 CSV。Stage 1 校准参数仅用于评价。
- hvac/comparison.csv 提供逐组结果，summary.csv 汇总均值和中位数，iterations.csv 记录评分和更新。contrasts.csv 中每列差值均为左减右，负值表示左边误差更小。重点看校准参考误差和独立 A/B 温度增量、累计 RMSE。五个配置共享天气年和评价数据，胜出次数仅作描述。

[联合调度与打包](combined.py) 和 [历史消融](history.py) 独立于既有 [SDE 执行器](run.py)。一键入口不调用全量 run_all.sh、诊断脚本或单独的稳定性探索。
