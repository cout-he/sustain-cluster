---
run_id: "20261125_210118"
report: "rbc-lowest-price"
repository_commit: "3f6ea95cb835b89ba50b0ef76d66d14b8037643e"
started_at: "2026-11-25T21:03:38+08:00"
finished_at: "2026-11-25T21:03:54+08:00"
seed: 123
status: completed
---

# RBC (Lowest Price) 实验报告

运行时间为 2026-11-25 21:03:38 至 2026-11-25 21:03:54（北京时间），共完成 **672 / 672 步**。 [八策略总报告](README.md)

## 实验配置

仿真窗口为 2023-08-01 05:00 至 2023-08-08 05:00 UTC，步长 15 分钟，共 672 步。各策略均使用种子 123、Alibaba 2020 工作负载、AWS 网络配置和五个固定顺序的数据中心。

- 生效策略为 lowest_price，多动作模式，延迟开关为 关闭。调用仓库的 lowest_price 策略，按当前电价选择数据中心。
- 环境配置沿用 [sim_config.yaml](../../configs/env/sim_config.yaml)、[datacenters.yaml](../../configs/env/datacenters.yaml)、[reward_config.yaml](../../configs/env/reward_config.yaml)。Windows，Conda Python 3.10.21，CPU 运行。
- 调度通过内置规则执行，无模型权重输入。

## 全局指标

| 指标 | 结果 |
|---|---:|
| **电费 + 传输成本（USD）** | **93,169.29** |
| 电费（USD） | 89,454.33 |
| 传输成本（USD） | 3,714.96 |
| 总用电量（MWh） | 1,086.34 |
| 总碳排放（吨 CO₂） | 330.46 |
| 总用水量（m³） | 7,409.32 |
| SLA 达标 / 违约 | 18,486 / 201 |
| SLA 违约率 | 1.08% |
| 整体 PUE | 1.727 |
| 平均 CPU / GPU / 内存利用率 | 3.73% / 11.16% / 3.59% |
| 策略选取的延迟动作次数 | 0 |
| 环境实际延迟事件 | 0 |
| 日志记录的跨站传输事件 | 14,566 |

## 分数据中心指标

| 数据中心 | 电费（USD） | 用电量（MWh） | 碳排放（吨 CO₂） | SLA 达标 | SLA 违约 | SLA 违约率 |
|---|---:|---:|---:|---:|---:|---:|
| DC1（US-CAL-CISO） | 7,823.39 | 161.00 | 32.56 | 8,035 | 0 | 0.00% |
| DC2（DE-LU） | 23,997.20 | 209.63 | 72.79 | 234 | 0 | 0.00% |
| DC3（CL-SIC） | 26,265.32 | 336.21 | 51.11 | 5,626 | 177 | 3.05% |
| DC4（SG） | 17,904.93 | 178.03 | 65.69 | 25 | 0 | 0.00% |
| DC5（AU-NSW） | 13,463.50 | 201.47 | 108.31 | 4,566 | 24 | 0.52% |

## 输出文件

- [原始指标 JSON](../../logs/table1_comparison_20261125_210118/rbc-lowest-price/metrics.json)
- [672 步评估日志](../../logs/table1_comparison_20261125_210118/rbc-lowest-price/evaluation_table1_20261125_210338.log)

输出文件保存在本机仓库的日志目录。
