# 当前服务器任务

阅读 [合并运行说明](followup/COMBINED.md) 和 [归档结果](results/README.md)。在原 py312 环境和仓库根目录执行 `bash run_combined.sh`。只有明确要求从头复现时运行 run_all.sh。保留旧 SDE 执行器、结果和原 HVAC 工作区。不要重复启动旧实验或模拟器。

核对 230 个 SDE 轨迹和 25 个 HVAC 训练任务。等待主日志 DONE 并检查 /root/dml-combined-v1/dml_report.zip。中断后同命令续跑。报告各历史对照的逐组配对差，区分固定轮数、最小 score 和历史参数重评。不得丢弃失败结果或将冒烟测试用作论文证据。未经明确要求不修改论文和发布新结果。
