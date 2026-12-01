# Phase 0 平台检查与基线复现报告

日期为 2026 年 12 月 1 日。开发分支为 `降低SLA探索`，初始提交为 `bb6fd0c6b14178e7ee37dd1a11b74cdd19569867`，原平台基准为 `b1a11c4`。本阶段按[项目研究计划](../docs/superpowers/plans/2026-12-01-rolling-carbon-aware-scheduling.md)运行两条规则基线，并统一任务、能耗和碳排放口径。

## 1. 平台和输入核查

- `origin` 指向 `cout-he/sustain-cluster`。`git fetch origin` 成功后，开发起点与远端同名分支均为 `bb6fd0c`，领先和落后均为 0。已有 5 份未跟踪论文 PDF，工作区不满足 fast-forward pull 的前提。
- 使用五个原站点 `US-CAL-CISO`、`DE-LU`、`CL-SIC`、`SG`、`AU-NSW`，采用原 CPU、GPU、内存配置和 AWS 传输矩阵。矩阵中五站点的 20 个有方向跨站费率均可读。
- 五站点的 2023 年天气、直接碳强度及标准化电价文件各有 8,760 个连续小时，检查字段无非有限值。碳强度使用 `Carbon Intensity gCO₂eq/kWh (direct)`，电价读取 UTC 时间列，以 USD/MWh 计。天气沿用平台根据文件 `utc_offset_seconds` 做的对齐。
- Alibaba 负载压缩包通过 CRC 校验，SHA-256 为 `907090a42863c46887cdf9c66f99ac77b2a3b351544362d8c6c34b9ace6754a9`。归档内任务表有 37,552 行。对应七天的 672 个期望时点中，原表有 670 个唯一时点。`2020-08-03 01:15 UTC`、`2020-08-04 05:30 UTC` 无原表行，两条基线在对应的 2023 回放步都释放 0 个任务，沿用原回放行为。
- 实际仿真使用 Conda Python 3.11.15、pandas 2.3.3、NumPy 2.4.4、PyTorch 2.9.1 CPU、Gymnasium 1.4.0、PsychroLib 2.5.0、TensorBoard 2.21.0。现有 CUDA PyTorch 的 DLL 加载被 Windows 应用控制阻止，单独安装 CPU 版 PyTorch 后跑通。依赖放在 `results/phase0/` 下。
- 默认 Python 3.13.9 下，Gurobi 13.0.2 和 SciPy 1.16.3/HiGHS 分别解出了同一类小型二元算例 `max x`，得到 `x = 1`，状态均为最优。两条规则基线直接由原模拟器执行。

## 2. 复现实验与统计口径

- 两条规则分别为 `local_only` 和 `lowest_carbon_reserved`，后者使用原平台的同一步容量预留。两次运行均使用种子 123、1× 负载、SLA 倍率 1.5 和 15 分钟步长。任务释放窗为 2023-08-01 05:00 至 2023-08-08 05:00 UTC，共 672 步。两条规则随后共同继续结算 96 步（24 小时），收尾窗不再接收新任务。分别保留七天截止和收尾截止的快照。
- 逐任务账本按释放顺序记录输入、派发和终态。配对核查包含任务名、释放时刻、截止时间、来源站点、CPU、GPU、内存、运行时长及数据量。两策略任务输入 SHA-256 相同，为 `c30c545aefdcd1e79a800cc5c8b88efcbf043118ef43ba1c4a8948cdc309c4c9`。
- 完成率和 SLA 未达标率都以已释放任务为分母。每个任务在截止快照只出现一次。已完成任务按实际模拟完成时间与任务截止时间判定，截止时运行、排队、在途及待分配的任务均计入未按时完成。在截止瞬间已完成的任务计入完成，即使模拟器要到下一步才能释放其资源。
- 逐步累加五站点 IT 与制冷功耗乘步长的用电量。机房碳排按平台用电与同一步碳强度结算。跨站传输按原平台费率、`0.06 kWh/GB` 及来源站点碳强度，在派发步一次计账，因此已经派发但尚未开跑的任务也计入其网络影响。逐步账另存原平台开跑时结算的网络指标，方便与历史结果核对。
- 运行时逐步核对 IT 加制冷等于机房用电、机房加传输等于总碳，并跨账本核对逐任务、逐步的传输能耗、费用和碳排。派发计账仅用于实验输出，原仿真路径仍在任务启动时记录网络指标。

## 3. 实测结果

### 七天释放窗截止

| 指标 | 本地执行 | 容量预留最低碳 |
| --- | ---: | ---: |
| 释放任务 | 18,802 | 18,802 |
| 按时完成 | 18,687 | 17,853 |
| 逾期完成 | 12 | 843 |
| 未完成 | 103 | 106 |
| 未完成中运行 / 排队 / 在途 / 待分配 | 103 / 0 / 0 / 0 | 98 / 0 / 8 / 0 |
| SLA 未达标率（含未完成） | 0.612% | 5.047% |
| 总碳排（t CO₂e） | 302.651 | 289.743 |

### 共同收尾窗截止

| 指标 | 本地执行 | 容量预留最低碳 |
| --- | ---: | ---: |
| 按时完成 / 逾期完成 | 18,790 / 12 | 17,951 / 851 |
| 未完成 | 0 | 0 |
| SLA 未达标率 | 0.064% | 4.526% |
| 跨站派发任务 | 0 | 14,058 |
| IT 能耗（MWh） | 718.512 | 715.678 |
| 制冷能耗（MWh） | 502.472 | 515.348 |
| 传输能耗（MWh） | 0.000 | 2.790 |
| 总能耗（MWh） | 1,220.984 | 1,233.816 |
| 机房碳排（t CO₂e） | 342.485 | 328.643 |
| 传输碳排（t CO₂e） | 0.000 | 0.849 |
| 总碳排（t CO₂e） | 342.485 | 329.493 |
| 电费及传输费合计（USD） | 95,339.39 | 96,840.70 |

容量预留最低碳规则相对本地执行减少 12.992 t CO₂e（3.79%），总用电增加 12.832 MWh，逾期任务增加 839 个，SLA 未达标率上升 4.462 个百分点。本地执行七天总碳排与仓库既有基线的 `302.65 t` 一致（保留两位小数）。

## 4. 文件与验证

| 文件 | 改动 |
| --- | --- |
| [`scripts/run_phase0_baselines.py`](../scripts/run_phase0_baselines.py) | 运行两条原规则，输出 UTC 逐步账、逐任务终态和两种截止时刻的汇总。 |
| [`utils/experiment_accounting.py`](../utils/experiment_accounting.py) | 检查任务终态唯一性并计算完整分母的 SLA 指标。 |
| [`utils/transmission_cost_loader.py`](../utils/transmission_cost_loader.py) | 抽取原有传输能耗、费用和碳排公式。 |
| [`simulation/cluster_manager.py`](../simulation/cluster_manager.py) | 复用同一个传输公式，使原仿真与实验账本共享常量和单位。 |
| [`tests/test_experiment_accounting.py`](../tests/test_experiment_accounting.py) | 覆盖截止边界、任务漏计及重复、传输单位和在途任务的一次计账。 |
| 本报告 | 输入核查、实测数据和限制。 |

依赖齐备后，在仓库根目录运行以下命令：

```powershell
python -m pytest -q tests/test_experiment_accounting.py tests/test_platform_fixes.py tests/test_env_setup.py tests/test_model.py
python scripts/run_phase0_baselines.py --release-steps 8 --tail-steps 4 --output-dir results/phase0/smoke
python scripts/run_phase0_baselines.py --seed 123 --output-dir results/phase0/baselines
```

本机隔离安装的依赖位于 `results/phase0/torch-cpu` 与 `results/phase0/python-deps`。运行时将 CPU PyTorch 路径放在 Conda 包之前，将其他补装依赖放在 Conda 包之后，以使用现有 pandas 和 NumPy。项目原有 RL 训练测试未执行，回归覆盖环境初始化、UTC 零时差、传输延迟和容量预留等行为。

- 单元和非训练回归测试共 11 项通过，另有一条 AnyIO 与 pytest 的兼容性弃用提示。
- 12 步真实数据小实验通过，两策略分别释放同一批 213 个任务，固定收尾后均有 182 个仍在运行，并计入 SLA 分母。
- 七天加 24 小时的完整实验两策略均运行 768 步。独立读取生成的 CSV 后重新核对了 18,802 个唯一任务、配对输入、终态、逐步时间轴以及任务账和步账的传输合计。
- 使用 `git show b1a11c4:simulation/cluster_manager.py` 取出原核心模块，在同一实验入口中重复完整回放。两策略的四份逐步、逐任务 CSV 与改动后的结果逐字节一致。
- 完整实验的 `summary.json`、两份逐步 CSV 和两份逐任务 CSV 位于本地 `results/phase0/baselines/`。该目录由仓库忽略，汇总结果记录在本报告。

## 5. 未解决问题

- 原负载归档在七天窗口有两个空档。已复核原平台读表行为，未使用原始 Alibaba 日志验证这两个时点是否确实无任务。
- 原规则读取用于回放的当前碳强度，其中非整点值由相邻整点线性插值，使用了后一整点记录。此处保留既有规则的复现语义。后续主实验必须使用决策时已可获得的碳信号，原平台的 `ci_future` 只适用于完美预知对照。
- 当前结论来自一个 1× 回放窗口，记录的是原规则的碳排与 SLA 权衡。多窗口与负载敏感性仍待独立实验验证。
