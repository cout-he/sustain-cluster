---
exp_id: SC-CPU-261125-001
date: 2026-11-25
run_id: "20261125_195334"
run_timezone: Asia/Shanghai
repository_commit: "3f6ea95cb835b89ba50b0ef76d66d14b8037643e"
seed: 123
status: completed
---

# SustainCluster 默认 SAC 评估

使用仓库提供的预训练 SAC 对五个数据中心进行 7 天调度仿真。汇总运行于 **2026-11-25 19:53:34–19:54:01（北京时间）**，执行 **672 / 672 步**，退出码为 **0**。

## 实验配置

| 项目 | 本次取值 |
|---|---|
| 评估入口 | [evaluate_sustaincluster_agent.py](../evaluate_sustaincluster_agent.py)，从仓库根目录运行至指标汇总 |
| 运行环境 | Windows，Conda 环境 `.conda-env`，Python 3.10.21，CPU |
| 控制器 | `RL (Geo+Time)`，`strategy: manual_rl`，允许跨数据中心调度 |
| 预训练权重 | [checkpoints/train_multiaction_defer_20250527_210534/best_eval_checkpoint.pth](../checkpoints/train_multiaction_defer_20250527_210534/best_eval_checkpoint.pth) |
| 仿真时间 | 2023-08-01 05:00 至 2023-08-08 05:00 UTC |
| 时长和步长 | 7 天，每步 15 分钟，共 672 步 |
| 随机种子 | `123`，单次评估 |
| 工作负载 | Alibaba 2020，读取 `data/workload/alibaba_2020_dataset/result_df_full_year_2020.pkl`。数据由仓库内的 [ZIP](../data/workload/alibaba_2020_dataset/result_df_full_year_2020.zip) 解压得到 |
| 云服务商 | `aws`，用于传输时延和费用计算 |
| 动作模式 | 多动作，允许延迟。运行值为 `single_action_mode: false`、`disable_defer_action: false` |
| 数据中心顺序 | 评估时固定，`shuffle_datacenter_order: false` |
| 奖励配置 | 电费权重 `0.9`，碳排放权重 `0.3`，关闭奖励归一化 |

实际读取的配置为 [sim_config.yaml](../configs/env/sim_config.yaml)、[datacenters.yaml](../configs/env/datacenters.yaml) 和 [reward_config.yaml](../configs/env/reward_config.yaml)。评估脚本读取权重里的模式标记来设置单／多动作和延迟开关，并在评估模式下固定数据中心顺序。表中记录的是运行生效值。

五个站点共用 [dc_config.json](../configs/dcs/dc_config.json)。以下容量和权重取自 `datacenters.yaml`。

| 站点 | 区域 | 时区偏移 | 任务来源权重 | CPU 核 | GPU 数 | 内存容量配置值 |
|---|---|---:|---:|---:|---:|---:|
| DC1 | US-CAL-CISO | −7 | 0.18 | 50,000 | 1,000 | 80,000 |
| DC2 | DE-LU | +1 | 0.22 | 85,000 | 600 | 80,000 |
| DC3 | CL-SIC | −5 | 0.20 | 110,000 | 300 | 60,000 |
| DC4 | SG | +8 | 0.25 | 75,000 | 700 | 50,000 |
| DC5 | AU-NSW | +11 | 0.15 | 65,000 | 300 | 60,000 |

汇总运行在内存中执行原评估脚本至 `# Energy price per kWh plot` 之前，并打印脚本的 `results` 和 `summary`。源码和 YAML 未改动。

## 全局结果

| 指标 | 7 天结果 |
|---|---:|
| **电费 + 传输成本** | **97,043.64 USD** |
| 电费 | 93,555.94 USD |
| 传输成本 | 3,487.70 USD |
| 总用电量 | 1,101.22 MWh |
| 总碳排放 | 319.91 吨 CO₂ |
| 总用水量 | 7,445.62 m³ |
| SLA 达标 / 违约 | 9,450 / 9,207 |
| SLA 违约率 | 49.35% |
| 整体 PUE | 1.734 |
| 平均 CPU 利用率 | 3.67% |
| 平均 GPU 利用率 | 11.55% |
| 平均内存利用率 | 3.47% |
| 智能体选择延迟次数 | 40,357 |
| 环境实际延迟次数 | 38,519 |

SLA 违约率为违约数除以达标与违约数之和。智能体的延迟选择在环境检查 SLA 截止时间之前计数，实际延迟则按本次评估日志中的延迟事件统计。同一任务可多次延迟。传输成本原值为 `3487.698972765109 USD`，保留六位小数后与 [作者 Notebook](../evaluate_sustaincluster_agent.ipynb) 的 `3487.698973 USD` 一致。

## 分数据中心结果

| 站点 | 电费（USD） | 用电量（MWh） | 碳排放（吨 CO₂） | SLA 达标 | SLA 违约 | SLA 违约率 | CPU / GPU / 内存平均利用率 |
|---|---:|---:|---:|---:|---:|---:|---|
| DC1 | 8,209.41 | 165.20 | 33.62 | 4,880 | 3,158 | 39.29% | 12.20% / 10.68% / 6.72% |
| DC2 | 25,003.46 | 218.10 | 75.75 | 1,073 | 1,482 | 58.00% | 0.46% / 4.68% / 1.15% |
| DC3 | 30,084.57 | 368.75 | 57.31 | 3,190 | 3,676 | 53.54% | 5.13% / 34.49% / 8.59% |
| DC4 | 18,272.75 | 181.70 | 67.05 | 125 | 548 | 81.43% | 0.37% / 2.14% / 0.53% |
| DC5 | 11,985.75 | 167.47 | 86.17 | 182 | 343 | 65.33% | 0.20% / 5.76% / 0.37% |

全局指标用原始精度计算，表内各项分别四舍五入。

## 输出文件

| 对应运行 | 文件位置 | 内容 |
|---|---|---|
| 本次汇总 `20261125_195334` | [sustain-cluster-summary-run.log](../../sustain-cluster-summary-run.log)，仓库父目录 | 完整控制台汇总、站点表和 JSON |
| 本次汇总 `20261125_195334` | [evaluation_table1_20261125_195334.log](../logs/table1_eval_20261125_195334/evaluation_table1_20261125_195334.log) | 672 步的逐步记录 |
| 首次完整脚本运行 `20261125_193526` | [sustain-cluster-reproduction-run.log](../../sustain-cluster-reproduction-run.log)，仓库父目录 | 传输成本及绘图报错 |
| 首次完整脚本运行 `20261125_193526` | [evaluation_table1_20261125_193526.log](../logs/table1_eval_20261125_193526/evaluation_table1_20261125_193526.log) | 首次运行的 672 步记录 |
| 首次完整脚本运行 `20261125_193526` | [price_per_kwh_per_dc_rl_20261125_193526.pdf](../assets/figures/price_per_kwh_per_dc_rl_20261125_193526.pdf) | 各数据中心电价图 |
| 首次启动失败 | [sustain-cluster-reproduction-console.log](../../sustain-cluster-reproduction-console.log)，仓库父目录 | 创建日志目录时的权限错误 |

上述输出链接指向本机产物。首次完整运行在仿真结束后因绘图引用未定义的 `delayed_task_counts` 退出。本次汇总运行的完整数值保存在日志中，未生成结果 CSV。
