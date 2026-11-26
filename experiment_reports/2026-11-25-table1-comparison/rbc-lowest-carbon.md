---
run_id: "20261125_210118"
report: "rbc-lowest-carbon"
repository_commit: "3f6ea95cb835b89ba50b0ef76d66d14b8037643e"
started_at: "2026-11-25T21:03:21+08:00"
finished_at: "2026-11-25T21:03:38+08:00"
seed: 123
status: completed
---

# RBC (Lowest Carbon) 实验报告

运行时间为 2026-11-25 21:03:21 至 2026-11-25 21:03:38（北京时间），共完成 **672 / 672 步**。 [八策略总报告](README.md)

## 实验配置

仿真窗口为 2023-08-01 05:00 至 2023-08-08 05:00 UTC，步长 15 分钟，共 672 步。各策略均使用种子 123、Alibaba 2020 工作负载、AWS 网络配置和五个固定顺序的数据中心。

- 生效策略为 lowest_carbon，多动作模式，延迟开关为 关闭。调用仓库的 lowest_carbon 策略，按当前电网碳强度选择数据中心。
- 环境配置沿用 [sim_config.yaml](../../configs/env/sim_config.yaml)、[datacenters.yaml](../../configs/env/datacenters.yaml)、[reward_config.yaml](../../configs/env/reward_config.yaml)。Windows，Conda Python 3.10.21，CPU 运行。
- 调度通过内置规则执行，无模型权重输入。

## 全局指标

| 指标 | 结果 |
|---|---:|
| **电费 + 传输成本（USD）** | **98,886.59** |
| 电费（USD） | 95,354.49 |
| 传输成本（USD） | 3,532.10 |
| 总用电量（MWh） | 1,118.48 |
| 总碳排放（吨 CO₂） | 316.39 |
| 总用水量（m³） | 7,419.38 |
| SLA 达标 / 违约 | 18,473 / 214 |
| SLA 违约率 | 1.15% |
| 整体 PUE | 1.753 |
| 平均 CPU / GPU / 内存利用率 | 3.24% / 12.57% / 3.62% |
| 策略选取的延迟动作次数 | 0 |
| 环境实际延迟事件 | 0 |
| 日志记录的跨站传输事件 | 14,978 |

## 分数据中心指标

| 数据中心 | 电费（USD） | 用电量（MWh） | 碳排放（吨 CO₂） | SLA 达标 | SLA 违约 | SLA 违约率 |
|---|---:|---:|---:|---:|---:|---:|
| DC1（US-CAL-CISO） | 8,022.27 | 159.87 | 32.89 | 6,452 | 0 | 0.00% |
| DC2（DE-LU） | 24,058.72 | 209.74 | 72.75 | 344 | 0 | 0.00% |
| DC3（CL-SIC） | 33,106.02 | 405.16 | 62.19 | 11,402 | 195 | 1.68% |
| DC4（SG） | 17,838.40 | 177.26 | 65.40 | 0 | 0 | 0.00% |
| DC5（AU-NSW） | 12,329.09 | 166.47 | 83.16 | 275 | 19 | 6.46% |

## 输出文件

- [原始指标 JSON](../../logs/table1_comparison_20261125_210118/rbc-lowest-carbon/metrics.json)
- [672 步评估日志](../../logs/table1_comparison_20261125_210118/rbc-lowest-carbon/evaluation_table1_20261125_210321.log)

输出文件保存在本机仓库的日志目录。
