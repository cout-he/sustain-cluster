---
run_id: "20261125_210118"
report: "rl-geo-only"
repository_commit: "3f6ea95cb835b89ba50b0ef76d66d14b8037643e"
started_at: "2026-11-25T21:02:03+08:00"
finished_at: "2026-11-25T21:02:37+08:00"
seed: 123
status: completed
---

# RL (Geo Only) 实验报告

运行时间为 2026-11-25 21:02:03 至 2026-11-25 21:02:37（北京时间），共完成 **672 / 672 步**。 [八策略总报告](README.md)

## 实验配置

仿真窗口为 2023-08-01 05:00 至 2023-08-08 05:00 UTC，步长 15 分钟，共 672 步。各策略均使用种子 123、Alibaba 2020 工作负载、AWS 网络配置和五个固定顺序的数据中心。

- 生效策略为 manual_rl，多动作模式，延迟开关为 关闭。允许跨站调度。若 SAC 选择延迟，改派到任务来源站点并立即调度。
- 环境配置沿用 [sim_config.yaml](../../configs/env/sim_config.yaml)、[datacenters.yaml](../../configs/env/datacenters.yaml)、[reward_config.yaml](../../configs/env/reward_config.yaml)。Windows，Conda Python 3.10.21，CPU 运行。
- 预训练权重为 [best_eval_checkpoint.pth](../../checkpoints/train_multiaction_defer_20250527_210534/best_eval_checkpoint.pth)，使用 argmax 选取动作。

## 全局指标

| 指标 | 结果 |
|---|---:|
| **电费 + 传输成本（USD）** | **96,989.51** |
| 电费（USD） | 94,426.02 |
| 传输成本（USD） | 2,563.50 |
| 总用电量（MWh） | 1,091.71 |
| 总碳排放（吨 CO₂） | 326.19 |
| 总用水量（m³） | 7,461.29 |
| SLA 达标 / 违约 | 13,975 / 4,699 |
| SLA 违约率 | 25.16% |
| 整体 PUE | 1.718 |
| 平均 CPU / GPU / 内存利用率 | 3.54% / 11.49% / 3.58% |
| 策略选取的延迟动作次数 | 0 |
| 环境实际延迟事件 | 0 |
| 日志记录的跨站传输事件 | 8,512 |

## 分数据中心指标

| 数据中心 | 电费（USD） | 用电量（MWh） | 碳排放（吨 CO₂） | SLA 达标 | SLA 违约 | SLA 违约率 |
|---|---:|---:|---:|---:|---:|---:|
| DC1（US-CAL-CISO） | 7,602.58 | 151.99 | 31.44 | 4,991 | 1,803 | 26.54% |
| DC2（DE-LU） | 26,094.50 | 227.67 | 79.25 | 2,549 | 1,085 | 29.86% |
| DC3（CL-SIC） | 29,131.10 | 347.98 | 55.70 | 3,763 | 1,245 | 24.86% |
| DC4（SG） | 19,089.07 | 190.02 | 70.13 | 1,776 | 299 | 14.41% |
| DC5（AU-NSW） | 12,508.77 | 174.05 | 89.67 | 896 | 267 | 22.96% |

## 输出文件

- [原始指标 JSON](../../logs/table1_comparison_20261125_210118/rl-geo-only/metrics.json)
- [672 步评估日志](../../logs/table1_comparison_20261125_210118/rl-geo-only/evaluation_table1_20261125_210203.log)

输出文件保存在本机仓库的日志目录。
