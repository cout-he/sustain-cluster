---
run_id: "20261125_210118"
report: "rl-time-only"
repository_commit: "3f6ea95cb835b89ba50b0ef76d66d14b8037643e"
started_at: "2026-11-25T21:02:37+08:00"
finished_at: "2026-11-25T21:03:05+08:00"
seed: 123
status: completed
---

# RL (Time Only) 实验报告

运行时间为 2026-11-25 21:02:37 至 2026-11-25 21:03:05（北京时间），共完成 **672 / 672 步**。 [八策略总报告](README.md)

## 实验配置

仿真窗口为 2023-08-01 05:00 至 2023-08-08 05:00 UTC，步长 15 分钟，共 672 步。各策略均使用种子 123、Alibaba 2020 工作负载、AWS 网络配置和五个固定顺序的数据中心。

- 生效策略为 manual_rl，多动作模式，延迟开关为 开启。保留 SAC 的延迟选择。当 SAC 选择立即调度时，任务只派到来源站点。
- 环境配置沿用 [sim_config.yaml](../../configs/env/sim_config.yaml)、[datacenters.yaml](../../configs/env/datacenters.yaml)、[reward_config.yaml](../../configs/env/reward_config.yaml)。Windows，Conda Python 3.10.21，CPU 运行。
- 预训练权重为 [best_eval_checkpoint.pth](../../checkpoints/train_multiaction_defer_20250527_210534/best_eval_checkpoint.pth)，使用 argmax 选取动作。

## 全局指标

| 指标 | 结果 |
|---|---:|
| **电费 + 传输成本（USD）** | **96,410.88** |
| 电费（USD） | 96,410.88 |
| 传输成本（USD） | 0.00 |
| 总用电量（MWh） | 1,084.27 |
| 总碳排放（吨 CO₂） | 332.20 |
| 总用水量（m³） | 7,465.11 |
| SLA 达标 / 违约 | 9,826 / 8,836 |
| SLA 违约率 | 47.35% |
| 整体 PUE | 1.708 |
| 平均 CPU / GPU / 内存利用率 | 3.43% / 11.28% / 3.80% |
| 策略选取的延迟动作次数 | 43,227 |
| 环境实际延迟事件 | 41,209 |
| 日志记录的跨站传输事件 | 0 |

## 分数据中心指标

| 数据中心 | 电费（USD） | 用电量（MWh） | 碳排放（吨 CO₂） | SLA 达标 | SLA 违约 | SLA 违约率 |
|---|---:|---:|---:|---:|---:|---:|
| DC1（US-CAL-CISO） | 7,060.59 | 141.84 | 29.45 | 1,964 | 1,467 | 42.76% |
| DC2（DE-LU） | 26,938.07 | 234.24 | 81.37 | 1,806 | 2,363 | 56.68% |
| DC3（CL-SIC） | 28,973.25 | 325.07 | 53.60 | 1,909 | 1,882 | 49.64% |
| DC4（SG） | 20,369.76 | 203.08 | 74.95 | 2,633 | 2,086 | 44.20% |
| DC5（AU-NSW） | 13,069.21 | 180.05 | 92.83 | 1,514 | 1,038 | 40.67% |

## 输出文件

- [原始指标 JSON](../../logs/table1_comparison_20261125_210118/rl-time-only/metrics.json)
- [672 步评估日志](../../logs/table1_comparison_20261125_210118/rl-time-only/evaluation_table1_20261125_210237.log)

输出文件保存在本机仓库的日志目录。
