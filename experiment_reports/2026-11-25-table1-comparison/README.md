---
run_id: "20261125_210118"
report: "table1-comparison"
repository_commit: "3f6ea95cb835b89ba50b0ef76d66d14b8037643e"
started_at: "2026-11-25T21:01:22+08:00"
finished_at: "2026-11-25T21:04:31+08:00"
seed: 123
status: completed
---

# SustainCluster 八策略对比实验报告

按仓库 Table 1 绘图脚本中的对照清单选取策略，共 **3 个 RL 变体和 5 个 RBC 基线**。八组均完成 672 步。 [仓库对照清单](../../scripts/plot_figures_table1.py)

## 共同设置

仿真窗口为 2023-08-01 05:00 至 2023-08-08 05:00 UTC，步长 15 分钟，共 672 步。各策略均使用种子 123、Alibaba 2020 工作负载、AWS 网络配置和五个固定顺序的数据中心。

- 日期为 2026-11-25（北京时间）。使用 Windows、Conda Python 3.10.21、CPU。
- 直接读取 [sim_config.yaml](../../configs/env/sim_config.yaml)、[datacenters.yaml](../../configs/env/datacenters.yaml)、[reward_config.yaml](../../configs/env/reward_config.yaml)。使用配置的仿真起点、时长和数据，各策略共用原数据中心和奖励配置。奖励为电费权重 0.9、碳排权重 0.3，关闭奖励归一化。
- 对比采用与此前默认 SAC 报告一致的单种子 7 天评估。该批次描述同一时间窗的结果，统计范围为每种策略一次运行。
- 三个 RL 变体共用 [多动作、允许延迟的权重](../../checkpoints/train_multiaction_defer_20250527_210534/best_eval_checkpoint.pth)，取 argmax。Geo Only 将延迟改派到来源站，再按无延迟环境的动作编号转换。Time Only 保留延迟，并把立即调度动作约束到来源站。
- 评估驱动在内存中复用当前评估脚本，给不同策略传参，修正 RBC 分支的参数传递和两个 RL 消融分支的动作编号，然后执行到汇总段。仓库原 Python 和 YAML 文件保持原样。

## 八策略汇总

| 策略与独立报告 | 电费（USD） | 传输成本（USD） | 二者合计（USD） | 用电量（MWh） | 碳排放（吨 CO₂） | SLA 违约率 |
|---|---:|---:|---:|---:|---:|---:|
| [RL (Geo+Time)](rl-geo-time.md) | 93,555.94 | 3,487.70 | 97,043.64 | 1,101.22 | 319.91 | 49.35% |
| [RL (Geo Only)](rl-geo-only.md) | 94,426.02 | 2,563.50 | 96,989.51 | 1,091.71 | 326.19 | 25.16% |
| [RL (Time Only)](rl-time-only.md) | 96,410.88 | 0.00 | 96,410.88 | 1,084.27 | 332.20 | 47.35% |
| [RBC (Local Only)](rbc-local-only.md) | 95,921.88 | 0.00 | 95,921.88 | 1,084.69 | 332.26 | 0.06% |
| [RBC (Lowest Carbon)](rbc-lowest-carbon.md) | 95,354.49 | 3,532.10 | 98,886.59 | 1,118.48 | 316.39 | 1.15% |
| [RBC (Lowest Price)](rbc-lowest-price.md) | 89,454.33 | 3,714.96 | 93,169.29 | 1,086.34 | 330.46 | 1.08% |
| [RBC (Most Available)](rbc-most-available.md) | 102,753.51 | 2,977.49 | 105,731.00 | 1,163.80 | 331.81 | 1.70% |
| [RBC (Round Robin)](rbc-round-robin.md) | 95,141.69 | 3,565.69 | 98,707.38 | 1,085.44 | 333.32 | 0.00% |

| 策略 | 用水（m³） | PUE | SLA 达标 / 违约 | 实际延迟事件 | 跨站传输事件 |
|---|---:|---:|---:|---:|---:|
| RL (Geo+Time) | 7,445.62 | 1.734 | 9,450 / 9,207 | 38,519 | 13,189 |
| RL (Geo Only) | 7,461.29 | 1.718 | 13,975 / 4,699 | 0 | 8,512 |
| RL (Time Only) | 7,465.11 | 1.708 | 9,826 / 8,836 | 41,209 | 0 |
| RBC (Local Only) | 7,467.01 | 1.709 | 18,676 / 11 | 0 | 0 |
| RBC (Lowest Carbon) | 7,419.38 | 1.753 | 18,473 / 214 | 0 | 14,978 |
| RBC (Lowest Price) | 7,409.32 | 1.727 | 18,486 / 201 | 0 | 14,566 |
| RBC (Most Available) | 7,450.43 | 1.787 | 18,369 / 318 | 0 | 14,926 |
| RBC (Round Robin) | 7,503.48 | 1.707 | 18,687 / 0 | 0 | 14,973 |

## 本批次观察

- 电费加传输成本最低的是 **RBC (Lowest Price)**，合计 **93,169.29 USD**。
- 碳排放最低的是 **RBC (Lowest Carbon)**，共 **316.39 吨 CO₂**。
- SLA 违约率最低的是 **RBC (Round Robin)**，为 **0.00%**。
- Geo+Time 的电费、传输成本、SLA 违约数和实际延迟事件与上一份默认 SAC 报告对得上。Time Only 与 Local Only 的跨站传输事件和传输成本均为零。

## 指标口径

电费加传输成本等于两个分项之和。用电量与碳排放沿用仓库对数据中心指标的汇总口径。SLA 违约率为违约数除以达标数与违约数之和。一次任务可能多次延迟，实际延迟事件按日志计数。八组均有 18,802 个新到达任务。五个 RBC 都记录了 18,802 次任务分配，每组各有 18,687 条 SLA 达标或违约记录。仓库的 RBC 调度直接把任务加入目标站待处理队列，RL 路由会使用传输时延队列，对比结果保留了这项实现差异。

## 文件位置

- [八组原始指标 JSON](../../logs/table1_comparison_20261125_210118/results.json)
- [运行控制台](../../logs/table1_comparison_20261125_210118/console.log)
- [本次评估驱动](../../logs/table1_comparison_20261125_210118/run_table1_comparison.py)
- [此前默认 SAC 报告](../2026-11-25-default-sac-evaluation.md)

每份独立报告链接了对应的原始指标和逐步日志。日志、JSON 和运行驱动保存在本机的 Git 忽略目录。
