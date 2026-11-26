---
run_id: "20261125_210118"
report: "rbc-most-available"
repository_commit: "3f6ea95cb835b89ba50b0ef76d66d14b8037643e"
started_at: "2026-11-25T21:03:54+08:00"
finished_at: "2026-11-25T21:04:09+08:00"
seed: 123
status: completed
---

# RBC (Most Available) 实验报告

运行时间为 2026-11-25 21:03:54 至 2026-11-25 21:04:09（北京时间），共完成 **672 / 672 步**。 [八策略总报告](README.md)

## 实验配置

仿真窗口为 2023-08-01 05:00 至 2023-08-08 05:00 UTC，步长 15 分钟，共 672 步。各策略均使用种子 123、Alibaba 2020 工作负载、AWS 网络配置和五个固定顺序的数据中心。

- 生效策略为 most_available，多动作模式，延迟开关为 关闭。调用仓库的 most_available 策略，按可用资源选择数据中心。
- 环境配置沿用 [sim_config.yaml](../../configs/env/sim_config.yaml)、[datacenters.yaml](../../configs/env/datacenters.yaml)、[reward_config.yaml](../../configs/env/reward_config.yaml)。Windows，Conda Python 3.10.21，CPU 运行。
- 调度通过内置规则执行，无模型权重输入。

## 全局指标

| 指标 | 结果 |
|---|---:|
| **电费 + 传输成本（USD）** | **105,731.00** |
| 电费（USD） | 102,753.51 |
| 传输成本（USD） | 2,977.49 |
| 总用电量（MWh） | 1,163.80 |
| 总碳排放（吨 CO₂） | 331.81 |
| 总用水量（m³） | 7,450.43 |
| SLA 达标 / 违约 | 18,369 / 318 |
| SLA 违约率 | 1.70% |
| 整体 PUE | 1.787 |
| 平均 CPU / GPU / 内存利用率 | 2.35% / 15.57% / 3.87% |
| 策略选取的延迟动作次数 | 0 |
| 环境实际延迟事件 | 0 |
| 日志记录的跨站传输事件 | 14,926 |

## 分数据中心指标

| 数据中心 | 电费（USD） | 用电量（MWh） | 碳排放（吨 CO₂） | SLA 达标 | SLA 违约 | SLA 违约率 |
|---|---:|---:|---:|---:|---:|---:|
| DC1（US-CAL-CISO） | 6,441.28 | 129.04 | 27.03 | 0 | 0 | 0.00% |
| DC2（DE-LU） | 27,142.98 | 235.26 | 81.92 | 2,445 | 0 | 0.00% |
| DC3（CL-SIC） | 39,641.84 | 463.37 | 76.35 | 15,924 | 318 | 1.96% |
| DC4（SG） | 17,838.40 | 177.26 | 65.40 | 0 | 0 | 0.00% |
| DC5（AU-NSW） | 11,689.02 | 158.87 | 81.11 | 0 | 0 | 0.00% |

## 输出文件

- [原始指标 JSON](../../logs/table1_comparison_20261125_210118/rbc-most-available/metrics.json)
- [672 步评估日志](../../logs/table1_comparison_20261125_210118/rbc-most-available/evaluation_table1_20261125_210354.log)

输出文件保存在本机仓库的日志目录。
