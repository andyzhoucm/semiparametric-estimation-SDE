# 服务器实验任务

请在仓库根目录完成新版 SDE 与 BESTEST Air 实验，保留现有论文和历史结果。环境和实验定义以 README.md 为准。

1. 记录 Git 提交、可用 GPU、驱动、CPU 和主存。检查 Conda 环境，优先复用通过 `python envs/check.py full --cuda` 的解释器。若需要安装，按 README 创建独立环境。找到原 wrapped.fmu，指定 FMU、FMUPY 并通过 PyFMI 自检。不要替换校验值或混用 Conda 动态库。
2. 先执行 `DEVICE=cuda OUT=/root/sde-gpu-smoke bash run_all.sh smoke`。这一步不验证真实 FMU。若 FMU 暂不可用，单独执行下一条命令并在末尾加 `sde`，待 FMU 就绪后用同一 OUT 执行 `bash run_all.sh hvac`。
3. 在持久会话内启动 `OUT=/root/sde-formal GPU_WORKERS=4 CPU_WORKERS=8 HVAC_WORKERS=4 bash run_all.sh`。默认按单张 A800 配置。确认已获分配的 CUDA_VISIBLE_DEVICES，监测 nvidia-smi、内存及日志。资源不足可降低进程数并在相同目录续跑。不要改变样本量、固定种子、训练轮数、最终迭代选择、基准模型或每格重复数。不得按结果择优删样本。
4. 运行后核对 sde/manifest.json 中 3,930 个任务与 raw 中的文件一一对应，failures.json 应为空列表。检查每格 completed、边界比例、求解状态、终点 score 和更新幅度。检查 HVAC 五组各九种方法，独立 A/B 与自然运行指标齐全。若有错误，报告首个失败任务、异常和最后一次成功的检查点。代码变更后使用新目录。
5. 输出简短中文报告，注明目录和版本，列出各组相对 RMSE、偏差、W₂、覆盖率和配对差异。单独讨论同轨迹、独立轨迹与等训练量复用的差异，以及多参数弱识别、初值敏感性和 HVAC 校准候选值的局限。不要把缩小测试作为论文结果。保留原始数据及检查点在服务器，除非另有要求，不提交结果或改写论文。

可直接给服务器 Codex 的提示词

> 阅读 README.md 和 AGENTS.md，在已分配的 A800 上按仓库默认设计完成全部实验。先自检并跑 CUDA smoke，再用并行总入口运行，跟踪到完成，验证任务数、失败记录和汇总表，按 AGENTS.md 输出中文结果分析和文件路径。中断后复用已完成任务。
