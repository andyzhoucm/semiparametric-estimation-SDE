# 论文实验取舍与复核

[补跑方案和命令](../followup/README.md) · [配对比较](analysis/paired_rmse.csv) · [完整汇总](formal/summary.csv) · [诊断图](analysis/SDE_overview.png)

**现有结果支持特定设计下的点估计优势和迭代稳定性。还没有一个案例能证明对充分调参的 Joint NN 稳定领先两倍。** 以下 RMSE 均为参数相对 RMSE，Oracle 已知真实背景函数，单独作参考。主文可围绕清晰的研究问题选例，保留所有设计和失败记录，并注明筛选过程。

## 可以直接写的结论

|证据与位置|已观察到的结果|可写范围|
|---|---|---|
|[初值消融](analysis/median_range.csv)，[精度](formal/ablation.csv)|N=20,000，30 条轨迹各取 8 个初值。第 5 次更新后，估计值跨初值极差的中位数为 Full 0.00000803、Stop 0.10076。|正文展示随迭代次数的初值敏感性。Full 最终 RMSE 约 7.86%，Stop 约 6.22%–6.57%。收敛到相近的估计值不能保证更接近真值。|
|[复杂二维 B 的固定设计](formal/mesh.csv)，N=10,000，h=0.028928119501548284|50 次，Full 2.03%，Joint 3.53%，Series 3.07%，SMD 3.08%，Oracle 1.32%。Full 对 Joint 的绝对误差胜出 35 次，配对 RMSE 差的 95% 区间为 [−2.17, −0.82] 个百分点。|在这组已筛选的设计中，Full 的点估计误差在所列可行方法中最低。可以写成探索性结果，独立复核后再作主比较。名义 95% 覆盖率只有 86%。|
|[时间分块](formal/blocks.csv)，24 维随机傅里叶特征（RFF）|50 次，Full 4.77%，同轨迹前后半分折 23.07%，等训练量的半段内复用 7.24%，奇偶分折 4.94%。Full 减奇偶的区间 [−0.43, 0.08] 跨零。|附录讨论分块方法和训练量。直接对半分折在该设计下明显较差。不能据此声称无 CF 普遍更好，或外推到神经网络。|

固定设计来自旧探索网格。另一组 B 的 Full 为 2.29%，Joint 为 3.62%，覆盖率只有 58%，且两组共享随机种子。保留原表供查验，不在论文中安排固定 N 改变步长的实验，也不把两组当作独立证据。

## 最值得补的两个非线性 SDE 案例

1. **强混杂 Hybrid，优先复核。** [16 条配对轨迹](pilots/hybrid_check.csv)中，双 L2 为 2.01%，原 Full 2.55%，SMD 4.11%，Series 4.05%，Physics 2.61%。[Joint NN 预算对照](pilots/joint_budget.csv)中，普通初值、参数学习率 0.01 的 300 轮为 20.09%，2,200 轮仍为 9.11%。但学习率 0.03 的 300 轮为 2.79%，物理初值 300 轮为 2.19%。双 L2 减物理初值 Joint 的区间 [−0.61, 0.20] 跨零。旧双 L2 有提前停止，先看 8 条再追加 8 条。不能把 16 条当全新盲测。提高背景系数到 5 的反例也在压缩包中。
2. **独立激励 Excitation。** [30 条配对轨迹](pilots/excitation.csv)中，NN Full 1.51%，SMD 2.47%，Series 2.49%，默认 Joint 4.80%，300 轮 Joint 1.55%。后者减 Full 的区间 [−0.13, 0.22] 跨零。适合检验联合优化对预算的敏感性。RFF 的 100 次传统基线比较不能充当 NN 的 100 次结果。

两个模型都有非线性的参数依赖和高斯形背景项。它们可以检验参数学习被背景网络吸收的猜想，单凭 RMSE 不能确认该机制。回复项 −Y 无界，若引用需要全局有界漂移的定理，应另核对假设。

## 不能用来支持精度优势的结果

|组别|判断和后续|
|---|---|
|[一维 A1](formal/scalar.csv)|N=20,000，Full 2.88%，Joint 2.60%。未胜出。只补正则化筛选。|
|[二维 A/B/C 原设定](formal/scalar.csv)|N=20,000，Full 分别为 9.39%、8.82%、8.99%，Joint 2.88%、4.28%、3.01%。Full 覆盖率 64%、62%、62%。保留失败结果，先用 B 检验正则化。|
|[多参数 MM](formal/mm.csv) 和 [迭代路径](analysis/mm_path.csv)|A/B 的联合误差大。C 的第一分量有 182/200 次最终落在上界 4。触边记录全部保留。先看正则化能否减少触边再决定是否扩展。|
|[Horizon](formal/horizon.csv)、[Mixing](formal/mixing.csv)、[Capacity](formal/capacity.csv)|保留作诊断。Capacity 不进正文，Mixing 可作附录。|
|HVAC|目前只有[运行脚本](../followup/start_hvac_l2.sh)，未收到本轮完整结果。等五组输出齐全后另核查干预误差和自然运行预测。|

## 数据与复算

- [清单](formal/manifest.json)是 A800 实际完成的 3,630 项，去除了旧计划中 N=50,000 的 300 项。scalar 1,500、ablation 480、blocks 50、mixing 300、capacity 300、mm 600、mesh 200、horizon 200。[任务异常](formal/failures.json)为空。任务完成不代表数值求根成功。ldml_style 含求根失败后的回退，只能称局部化实现。
- [原始记录](formal/raw.jsonl.xz)每行是文件名与原结果对象组成的 JSON 数组，含迭代轨迹和种子，不含模拟状态全序列。恢复后可重建 39,170 行参数估计及迭代明细。下列目标目录须尚不存在。仅执行第一条可校验归档，无需训练。
- [配对表](analysis/paired_rmse.csv)按相同轨迹重采样 10,000 次，种子 97，区间为 Full 减对照的百分位 95% 区间，未校正多重比较。MM 对各参数相对平方误差先平均再跨轨迹求均方根。blocks、mixing、capacity 的 Full 使用 RFF。不同设计共用种子，不能直接合并。旧网格最小步长重复了 B 的前 50 次。
- [早期探索包](pilots/)保留独立激励、强混杂、MM、偏差诊断、CF、G 正则及双正则的原始代码和结果。各包内 README 说明单位和样本；文件间有重复轨迹。目录下 summary.csv 与 paired.csv 来自双 L2 探索，hybrid_check.csv 的 pooled 行含追加样本。joint_budget.csv 和 excitation.csv 的差取对照减 DML，与配对表方向相反。

```bash
python followup/restore.py
python followup/restore.py runs/restored
python experiments/report.py runs/restored
```
