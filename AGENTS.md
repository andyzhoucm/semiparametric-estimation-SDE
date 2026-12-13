# 当前服务器任务

先阅读 [已有结果](results/README.md) 和 [增量计划](followup/README.md)。原 3,630 项 SDE 已归档，勿默认调用 run_all.sh、重跑 CF 或重复启动独立 HVAC。不要覆盖 results 下的历史数据。

在仓库根目录使用已通过 CUDA 检查的训练环境。先用 --plan 检查 230 个轨迹任务，正式执行如下。

```bash
OUT=/root/sde-confirm-v1 GPU_WORKERS=4 DEVICE=cuda bash run_followup.sh
```

中断后同命令续跑。保留全部种子、边界估计和失败记录。核对 raw 文件、decision.csv、summary.csv 和 paired.csv。分开报告独立复核与旧轨迹筛选，列出最佳 Joint 配置和配对区间。冒烟测试不得作为论文证据。未经明确要求不修改论文或发布新结果。
