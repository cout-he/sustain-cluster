# Phase 1 即时整数规划调度报告

日期为 2026 年 12 月 1 日。开发分支为 `降低SLA探索`，基准提交为 `164ff42ac77a29156e3299af7d9dc120f137701f`。在同一周的 18,802 个任务上，即时固定能耗 ILP 的实测总碳排为 **320.950 t CO₂e**，本地执行和容量预留最低碳分别为 342.485 和 329.493 t CO₂e。三种策略均完成全部任务，分别有 0、12 和 851 个任务逾期（即时 ILP、本地执行、容量预留最低碳）。

## 研究依据与模型

逐项核对了本地五篇论文。CarbonEdge §4.2–4.3 公式 (1)–(7) 和 Algorithm 1 提供批量放置、多维容量、时延筛选及执行碳目标。RAPID §2.2.2–2.2.3 和 §3 公式 (7)–(20) 提供固定候选评分、计算及网络碳、唯一选择和跨时间资源约束。DCcluster-Opt §3 和附录 B、D、E、F 提供仿真框架。公式来源、项目适配式 P1–P5 和代码位置见[数学模型](../docs/research/phase1_mathematical_model.md)。[CarbonEdge](https://doi.org/10.1145/3731545.3731576) · [RAPID](https://doi.org/10.3390/su18189220) · [DCcluster-Opt](https://doi.org/10.52202/085713-0172)

每 15 分钟只给本步新到任务选择一个立即派发站点。快照拷贝正在执行的资源占用、站内队列和已派发的在途任务。候选模拟复现平台的时延阈值、资源释放和每步按队列顺序尝试全部任务的语义。低于 15 分钟当步入队，等于 15 分钟下一步入队，16 分钟到第 2 步入队。候选使用预计可执行区间和既有任务日历建立 CPU、GPU、内存容量约束。对满足截止时间的候选最小化固定计算碳与派发网络碳之和。

求解后的整批任务在只读日历中重放。区间发生变化时，默认最多更新并重求两次。只执行通过二元性、容量和整批队列验算的整数解。若无通过验算的解，按任务释放顺序选预计最早完工站点。所有任务均经原逐任务接口派发，动作索引随环境站点顺序，任务即使预计迟到也继续进入原仿真队列。

在线碳强度按站点读取最近整点原始值，并在候选预测执行期内使用持久性估计。逐小时读取器不会解析决策时刻之后的记录。仿真结算仍使用 Phase 0 的物理模型、计量信号和原 AWS 传输费率。网络能耗按原 `0.06 kWh/GB`，在派发时按来源站点碳强度一次计账。

## 固定能耗标定

使用 `make_dc_env` 构建五个原配置物理机房。22°C 制冷设定下，拟合温度为 10、20、30°C，验证温度为 15、25、35°C，湿球温度固定为干球减 5°C。CPU、GPU、内存利用率分别进行笛卡尔组合。拟合网格为 0、25%、50%、75%、100%，每站 375 个工况。验证网格为 12.5%、37.5%、62.5%、87.5%，每站 192 个工况。样本均为合成参考工况，使用原物理模型的 IT 和设施功率输出。

以同温空载 IT 功率为基准，对增量进行零截距非负最小二乘拟合。固定 PUE 为拟合网格的总设施功率除以总 IT 功率。下表将标定文件的 kW 系数换算为 W，并报告留出误差。

| 站点 | W/CPU 核 | W/GPU | W/GB 内存 | 固定 PUE | IT 增量 MAE / RMSE（kW） | 设施增量 MAE / RMSE（kW） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| US-CAL-CISO | 6.235 | 188.361 | 0.0953 | 2.8319 | 5.32 / 6.26 | 727.53 / 1,051.27 |
| DE-LU | 5.941 | 506.096 | 0.1538 | 2.7960 | 8.58 / 10.09 | 1,152.25 / 1,667.14 |
| CL-SIC | 5.866 | 1,289.659 | 0.2616 | 2.7914 | 10.94 / 12.85 | 1,465.90 / 2,122.02 |
| SG | 5.861 | 378.026 | 0.2144 | 2.7914 | 7.48 / 8.79 | 998.47 / 1,445.67 |
| AU-NSW | 5.899 | 767.261 | 0.1556 | 2.7965 | 6.51 / 7.65 | 875.35 / 1,266.30 |

设施增量的归一化 RMSE 为 59.63%–59.85%，按物理增量均方根归一化。设施增量存在明显低估，平均有符号偏差为 −1,464.28 至 −726.75 kW。GPU 系数为按逻辑分配量拟合的站点总量斜率。平台 DRAM 背景功率固定，内存系数包含负载相关风扇等响应。固定 PUE 只进入排序目标，实测总碳始终由高保真模型结算。标定文件 SHA-256 为 `b7b2423bd0febedfe72d786793cc2c6826d390c0f7f6d7c6ab084e55267522f4`。

## 实验结果

三条策略均保留五站点、15 分钟步长、`workload_scale=1`、SLA 倍率 1.5 和种子 123。完整实验自 2023-08-01 05:00 UTC 释放任务七天，再统一追加 24 小时结算，无新任务进入。三策略的任务输入指纹均为 `c30c545aefdcd1e79a800cc5c8b88efcbf043118ef43ba1c4a8948cdc309c4c9`，与 Phase 0 完全一致。重新运行的两条基线在两个窗口截止的数值统计与 Phase 0 一致。

| 共同收尾窗截止 | Local Only | Lowest Carbon Reserved | Immediate-Fixed-ILP |
| --- | ---: | ---: | ---: |
| 机房碳排（t CO₂e） | 342.485 | 328.643 | 320.347 |
| 传输碳排（t CO₂e） | 0.000 | 0.849 | 0.603 |
| 总碳排（t CO₂e） | 342.485 | 329.493 | 320.950 |
| IT 能耗（MWh） | 718.512 | 715.678 | 695.965 |
| 制冷能耗（MWh） | 502.472 | 515.348 | 461.433 |
| 传输能耗（MWh） | 0.000 | 2.790 | 2.029 |
| 总能耗（MWh） | 1,220.984 | 1,233.816 | 1,159.427 |
| 完成率 | 100% | 100% | 100% |
| SLA 未达标率 | 0.064% | 4.526% | 0.000% |
| 逾期任务 | 12 | 851 | 0 |
| 跨站派发任务 | 0 | 14,058 | 12,365 |
| 电费及传输费合计（USD） | 95,339.39 | 96,840.70 | 92,990.49 |

即时 ILP 相对本地执行少排 **21.535 t（6.29%）**，相对容量预留最低碳少排 **8.543 t（2.59%）**。七天释放截止时即时 ILP 仍有 103 个任务未完成，其中 101 个运行中、2 个在途，按统一分母计入当时的 0.548% SLA 未达标率。共同收尾窗结束后，这 103 个任务也按时完成。

| 派发目的站点 | Local Only | Lowest Carbon Reserved | Immediate-Fixed-ILP |
| --- | ---: | ---: | ---: |
| US-CAL-CISO | 3,499 | 4,973 | 10,194 |
| DE-LU | 4,112 | 8,975 | 5,922 |
| CL-SIC | 3,798 | 4,854 | 1,612 |
| SG | 4,749 | 0 | 890 |
| AU-NSW | 2,644 | 0 | 184 |

12 步短窗使用同一批 213 个任务，完成了相同的配对与账本校验，三组在短收尾时均还有 182 个任务在运行。一天释放加 24 小时收尾使用同一批 2,506 个任务，三组都全部完成。当天即时 ILP 总碳排为 75.357 t，逾期 0 个，本地执行为 78.430 t、9 个逾期，容量预留最低碳为 77.069 t、164 个逾期。

## 求解与预测偏差

- Python 3.13.9 中的 Gurobi 13.0.2 和 SciPy/HiGHS 1.16.3 均在同一进程中完成过真实求解与五站点仿真。正式实验按配置使用 Gurobi，单批时间上限 30 秒，相对 gap 阈值为 `1e-6`。原 Python 3.11 仿真环境中的 Gurobi DLL 受 Windows 应用控制阻拦，该环境的 HiGHS 联跑通过。
- 完整周的 670 个非空批次共有 670 次 Gurobi 求解，每次均返回 `optimal`，实测最大 gap 为 0。最大批量为 279 个任务，最大模型含 1,395 个二进制变量及 279 条约束。移除冗余行后，6 个批次含至少一条资源容量约束。每批一次队列验算通过，求解器切换和调度回退均为 0 次，批次及任务回退比例均为 0%。时限、无解和回退路径另由单元测试覆盖。
- 求解中位耗时 0.893 ms，P95 为 2.287 ms，最大 166.021 ms。候选生成、求解及队列验算的合计中位耗时 5.437 ms，P95 为 22.027 ms，最大 178.353 ms。
- 即时 ILP 的 18,802 个任务在本周的预计开始和预计完成时刻均与仿真结果一致。传输碳预计为 602.319 kg，结算为 602.842 kg，差额为 0.523 kg。逐任务绝对误差均值为 0.000698 kg，P95 为 0.003204 kg。在线用原始整点值，结算用 Phase 0 的插值回放信号。
- 目标累计的任务计算碳预测为 11.887 t。它只估算所选任务的负载增量，机房的 320.347 t 实测碳包含五站点整窗空载用能及全部制冷用能。计算侧近似误差以独立留出工况评价。实际运行数据未在任务层分摊机房碳。

## 文件与复现

| 文件 | 用途 |
| --- | --- |
| `docs/research/phase1_mathematical_model.md` | 原文编号、公式适配和验收顺序 |
| `configs/env/immediate_milp_config.yaml` | 求解器、时间预算、gap、候选更新和标定文件路径 |
| `requirements.txt` | 声明标定和 HiGHS 依赖 SciPy |
| `schedulers/state_snapshot.py`、`schedulers/resource_calendar.py` | 只读状态、逐时原始碳观测和原队列事件日历 |
| `schedulers/candidate_builder.py`、`schedulers/immediate_scheduler.py` | 候选及时间容量、整批验证、重求与回退 |
| `schedulers/fixed_energy_model.py`、`scripts/calibrate_phase1_energy.py` | 固定能耗模型与独立物理标定 |
| `schedulers/milp_solver.py` | Gurobi 和 HiGHS 后端及独立可行性检查 |
| `scripts/run_phase1_immediate_milp.py` | 真实平台联跑、Phase 0 账本复用和偏差诊断 |
| `tests/test_phase1_scheduler.py`、`tests/test_phase1_milp_solver.py`、`tests/test_phase1_fixed_energy.py`、`tests/test_phase1_experiment.py` | 人工最优解、SLA、资源、时延、队列、因果碳观测、标定和预加载回归 |
| 本报告 | 实测结果、复现命令和限制 |

在具有仓库依赖的 Python 环境中，从仓库根目录运行这些命令。配置中可选择 `gurobi` 或 `highs`。Gurobi 环境需另装 `gurobipy`。本机用 Python 3.11.15 执行标定，使用 Python 3.13.9、CPU PyTorch 2.9.1 和 Protobuf 7.36.2 执行回归和实验。Windows 的 Conda 组合中，先导入 Gurobi、pandas 和 SciPy 再导入 Torch/模拟器，以避免 OpenMP 加载顺序冲突。

```powershell
python scripts/calibrate_phase1_energy.py
python -m pytest -q tests/test_phase1_scheduler.py tests/test_phase1_milp_solver.py tests/test_phase1_fixed_energy.py tests/test_phase1_experiment.py tests/test_experiment_accounting.py tests/test_platform_fixes.py tests/test_env_setup.py tests/test_model.py
python scripts/run_phase1_immediate_milp.py --release-steps 8 --tail-steps 4 --output-dir results/phase1/smoke
python scripts/run_phase1_immediate_milp.py --release-steps 96 --tail-steps 96 --output-dir results/phase1/day
python scripts/run_phase1_immediate_milp.py --output-dir results/phase1/full
```

40 项单元及非训练回归通过，随后短窗、一天、七天依次运行成功。独立复算直接读取导出数据，重新核对唯一任务、派发和释放时刻、每步 15 分钟窗、网络账合计、两条旧基线，以及每个任务传输碳预测使用的原始整点值。结果保存在本地 `results/phase1/`，包括 `fixed_energy_calibration.json`、`verification.json`、三套实验的 `summary.json`、逐任务和逐步 CSV、`optimizer_batches.csv` 及 `solver_attempts.csv`。这些运行产物由 Git 忽略。

## 当前限制与下一阶段

1. 完整结果来自一个 1× 历史周。零逾期和零回退是本周的观察值。运行日志保留了源表的两个空档，回放按原平台分别释放零任务。
2. 对每个任务–站点首先只提供一个预计窗口。已有任务占用按固定背景日历近似，个别真实可行的队列顺序可能被固定窗口 ILP 排除。后续实际到达也可能扰动尚未开始的任务。人工测试覆盖了其中一个边界，即固定窗口无解时逐一派发仍可均按时完成。
3. 原始整点时间戳被视为当小时可获，数据没有单独的发布时间或发布延迟。固定能耗与持久性碳信号的误差已保留在结果中。
4. Phase 2 可使用 Immediate-Fixed-ILP 作为对照，把同一固定标定和因果碳观测接入 8 步滚动窗口，单独对比延期与前视的影响。应保留本阶段的任务及账本指纹验证和整批队列验证。
