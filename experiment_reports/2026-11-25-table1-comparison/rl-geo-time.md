---
run_id: "20261125_210118"
report: "rl-geo-time"
repository_commit: "3f6ea95cb835b89ba50b0ef76d66d14b8037643e"
started_at: "2026-11-25T21:01:22+08:00"
finished_at: "2026-11-25T21:02:03+08:00"
seed: 123
status: completed
---

# RL (Geo+Time) 实验报告

运行时间为 2026-11-25 21:01:22 至 2026-11-25 21:02:03（北京时间），共完成 **672 / 672 步**。 [八策略总报告](README.md)

## 实验配置

仿真窗口为 2023-08-01 05:00 至 2023-08-08 05:00 UTC，步长 15 分钟，共 672 步。各策略均使用种子 123、Alibaba 2020 工作负载、AWS 网络配置和五个固定顺序的数据中心。

- 生效策略为 manual_rl，多动作模式，延迟开关为 开启。允许跨站调度和延迟，沿用默认 SAC 推理。
- 环境配置沿用 [sim_config.yaml](../../configs/env/sim_config.yaml)、[datacenters.yaml](../../configs/env/datacenters.yaml)、[reward_config.yaml](../../configs/env/reward_config.yaml)。Windows，Conda Python 3.10.21，CPU 运行。
- 预训练权重为 [best_eval_checkpoint.pth](../../checkpoints/train_multiaction_defer_20250527_210534/best_eval_checkpoint.pth)，使用 argmax 选取动作。

## 全局指标

| 指标 | 结果 |
|---|---:|
| **电费 + 传输成本（USD）** | **97,043.64** |
| 电费（USD） | 93,555.94 |
| 传输成本（USD） | 3,487.70 |
| 总用电量（MWh） | 1,101.22 |
| 总碳排放（吨 CO₂） | 319.91 |
| 总用水量（m³） | 7,445.62 |
| SLA 达标 / 违约 | 9,450 / 9,207 |
| SLA 违约率 | 49.35% |
| 整体 PUE | 1.734 |
| 平均 CPU / GPU / 内存利用率 | 3.67% / 11.55% / 3.47% |
| 策略选取的延迟动作次数 | 40,357 |
| 环境实际延迟事件 | 38,519 |
| 日志记录的跨站传输事件 | 13,189 |

## 分数据中心指标

| 数据中心 | 电费（USD） | 用电量（MWh） | 碳排放（吨 CO₂） | SLA 达标 | SLA 违约 | SLA 违约率 |
|---|---:|---:|---:|---:|---:|---:|
| DC1（US-CAL-CISO） | 8,209.41 | 165.20 | 33.62 | 4,880 | 3,158 | 39.29% |
| DC2（DE-LU） | 25,003.46 | 218.10 | 75.75 | 1,073 | 1,482 | 58.00% |
| DC3（CL-SIC） | 30,084.57 | 368.75 | 57.31 | 3,190 | 3,676 | 53.54% |
| DC4（SG） | 18,272.75 | 181.70 | 67.05 | 125 | 548 | 81.43% |
| DC5（AU-NSW） | 11,985.75 | 167.47 | 86.17 | 182 | 343 | 65.33% |

## 输出文件

- [原始指标 JSON](../../logs/table1_comparison_20261125_210118/rl-geo-time/metrics.json)
- [672 步评估日志](../../logs/table1_comparison_20261125_210118/rl-geo-time/evaluation_table1_20261125_210127.log)

输出文件保存在本机仓库的日志目录。
