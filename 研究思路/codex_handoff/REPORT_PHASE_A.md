# HRL-MPC v1 Phase A 回执

## 1. 环境与改动清单

- 最终回归、数值验收及三组正式实验使用 `E:/anaconda/python.exe`（Python 3.13.5）。依赖版本为 Gymnasium 1.3.0、SciPy 1.15.3、Torch 2.10.0+cpu、pytest 8.3.4、NumPy 2.4.0。Gymnasium 和 TensorBoard 从机器已有的项目 Conda 环境加载。TensorBoard 使用同一目录内的 Protobuf 7.36.2 纯 Python 实现。开发初期曾用项目 Python 3.10.21 加载本机 SciPy 1.15.2 排查。该 SciPy 构建逐变量反复构造结果向量，五站耗时超标。正式结果统一使用前述 Python 3.13.5 环境。
- 固定 `capacity_scale=1.0`、`workload_scale=5`、`task_scale=5`、`sla_multiplier=4.0`、`physics_mode="calibrated"`、AWS、固定机房顺序、15 分钟间隔。2023-08-01 05:00 UTC 起连续 7 天，共 672 步，`seed=123`。
- `envs/sustaindc/datacenter_model.py` 修正设定点对自然冷源和蒸发温度的联动，向真实功耗计算提供共享的批量物理公式。
- `envs/sustaindc/dc_gym.py` 将实际设定点传给校准模型，并提供无状态批量功耗接口。
- `envs/sustaindc/continuous_battery.py` 提供可配置的一阶 RC 区域热模型、连续 BESS 动力学、功率限制和净购电账本。
- `envs/sustaindc/sustaindc_env.py` 通过默认关闭的 `use_mpc_control` 接入 RC 区域温度、BESS、MPC 调度和逐步账本。
- `algorithms/lower_convex_mpc.py` 实现 16 步 HiGHS LP、五锚点物理功耗代理、终端残值、应急热松弛和 KKT 价格。正综合电碳价下通过五锚点凸包、带符号的储能流量以及 RC 和 SoC 状态消元构造等价 LP。最低设施功耗的温度轨迹满足全窗热约束时固定该轨迹，直接求储能 LP。非正价使用完整单纯形及实际功率平衡。
- `tests/test_hrl_mpc.py` 覆盖物理接口、储能、代理精度、温度权衡、有限差分、五站耗时以及凸包与完整单纯形 LP 等价性。
- `scripts/run_v1_mpc_only_check.py` 接入现有 RBC 调度器，按论文配置运行三组对照并保留各项账本。
- `experiment_reports/v1_mpc_only_check.csv` 保存正式三组数据。`研究思路/codex_handoff/REPORT_PHASE_A.md` 记录本轮回执。

在仓库根目录可用以下命令复现。

```powershell
$phasePython = 'E:/anaconda/python.exe'
$phaseSite = 'E:/a_myprofile/nature-AI data centres/sustain-cluster/.conda-env/Lib/site-packages'
$env:PATH = 'E:/anaconda;E:/anaconda/Library/bin;' + $env:PATH
$phaseSetup = "import runpy,sys; sys.path.append(r'$phaseSite'); import os,google; os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION']='python'; google.__path__=[sys.path[-1]+'/google', *google.__path__];"
& $phasePython -u -c "$phaseSetup runpy.run_module('pytest', run_name='__main__')" -q -s tests/test_hrl_mpc.py tests/test_platform_fixes.py tests/test_env_setup.py tests/test_model.py tests/test_training_loop.py
& $phasePython -u -c "$phaseSetup runpy.run_module('scripts.run_v1_mpc_only_check', run_name='__main__')"
```

## 2. 测试与数值校验结果

锁定旧回归 9/9，新增 Phase A 单测 9/9，完整 pytest 共 **20 passed**（44.66 s）。旧 `test_training_loop.py` 还会尝试调用仓库里缺失的 `train_SAC_single_action.py`，并忽略子进程退出码。该条的 pytest 通过状态只证明测试函数返回。旧物理与环境回归及本轮所有数值断言均实际执行。

| 验收项 | 实测结果 | 门槛 |
| --- | --- | --- |
| 22°C 向后兼容 | 改动前后 504/504 个工况的 HVAC/冷机/冷却塔风扇浮点输出逐位相同 | 100% 一致 |
| 功耗代理相对 MAE | 700 个独立采样点的凸包下沿 MAE **0.176101762%**，相邻锚点插值为 0.018537271%。覆盖 5 站、4 组天气/负载和每组 35 个温度 | < 1% |
| 低温轻载 | 环境 5°C、负载 10%。真实功耗网格最优 18.000000°C，MPC 首步最优 18.000000°C | ≈18°C |
| 高温重载 | 环境 37°C、负载 90%。真实功耗网格最优 26.500000°C，MPC 首步最优 25.725302°C | 明显上浮 |
| 5 站单步耗时 | 5 轮预热后计时 60 轮，每轮完整计算 5 个 16 步 MPC（含批量物理采样和 KKT 提取），平均 **13.709097 ms** | < 15 ms |
| 电池 | 数值测试 SoC [0.397368421, 0.900000000]，同刻充放 0 次。闭环 SoC [0.100000000, 0.900000000]，同刻充放 0 次 | [0.10, 0.90] |
| LP 等价性 | 正价轻载和重载中，凸包与完整单纯形 LP 的目标值及首步影子价格在 1e-7 绝对误差内一致。另在五站 40 组独立输入中，最大目标值差为 4.55e-12 USD | 保持原五锚点 LP |

有限差分对首步 IT 输入增加 0.02 kW，在五个功耗锚点和 RC 右端同时施加；后续负荷预测保持固定。解析价与有限差分均以 USD/kWh_IT 计。热平衡按 \(T_{next}-\alpha T_{prev}-(1-\alpha)T_{set}=b\) 写入，完整 LP 从 HiGHS 等式边际量直接读取 \(\partial J^*/\partial b\)。消元后的正价 LP 用热不等式边际量和 RC 衰减系数回代同一热等式敏感度。影子价格折算包含功率不等式边际量、真实物理的 mPUE 和跨时段热等式敏感度。

| 工况 | 初始 / 首步计划区域温度 °C | 首步热松弛 °C | 热等式敏感度 | 解析价 | 有限差分 | 相对误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 常规 | 22.000000 / 21.713518 | 0 | 0 | 0.216720573 | 0.216720670 | 0.000044666% |
| 初始触及 27°C | 27.000000 / 26.500000 | 0 | 0.168156939 | 0.298548632 | 0.298549812 | 0.000395305% |
| 过热应急 | 32.000000 / 29.409879 | 2.909879 | 1960.036321899 | 31.399951685 | 31.399952461 | 0.000002469% |

## 3. 核心实验结果表

综合成本为电费、电池折旧、传输费、碳成本（0.10 USD/kgCO₂e）及已完工 SLA 违约折算（10 USD/件）之和。表内同时列出电碳运营成本。净总能耗为机房净购电量与传输能耗之和，PUE 为窗口内设施用电量除以 IT 用电量。两组 RBC 使用固定 22°C 和空闲电池动作，区域温度用同一 RC 模型根据实际 IT 事后推算。热违约以超过 27°C 的机房步计数，Q1/Q2/Q3 为超温量四分位数。SLA 比例以窗口内已完工任务为分母，表内保留窗口末未完工数。 [完整 CSV](../../experiment_reports/v1_mpc_only_check.csv)

| CSV 指标 | RBC (Local Only) | RBC (LC Step-Res) | MPC-only |
| --- | ---: | ---: | ---: |
| Upper_Strategy | local_only | lowest_carbon_reserved | lowest_carbon_reserved |
| Steps | 672 | 672 | 672 |
| Seed | 123 | 123 | 123 |
| Start_UTC | 2023-08-01T05:00:00+00:00 | 2023-08-01T05:00:00+00:00 | 2023-08-01T05:00:00+00:00 |
| Total_Combined_Cost_USD | 111209.126852503 | 42983.772211569 | 42018.941744111 |
| Operating_Cost_Incl_Carbon_USD | 24299.126852503 | 41003.772211569 | 40038.941744111 |
| Electricity_Cost_USD | 18036.278068453 | 16244.999743053 | 14845.818363517 |
| Battery_Degradation_USD | 0.000000000 | 0.000000000 | 694.696531237 |
| TX_Cost_USD | 0.000000000 | 19112.105659095 | 19112.105659095 |
| Carbon_Cost_USD | 6262.848784050 | 5646.666809421 | 5386.321190263 |
| SLA_Penalty_USD | 86910.000000000 | 1980.000000000 | 1980.000000000 |
| Total_CO2_t | 62.628487840 | 56.466668094 | 53.863211903 |
| DC_CO2_t | 62.628487840 | 52.337171160 | 49.733714969 |
| TX_CO2_t | 0.000000000 | 4.129496934 | 4.129496934 |
| Total_Energy_MWh | 224.603953338 | 241.320121183 | 237.184817012 |
| DC_Grid_Energy_MWh | 224.603953338 | 227.126805621 | 222.991501449 |
| TX_Energy_MWh | 0.000000000 | 14.193315562 | 14.193315562 |
| Facility_Energy_MWh | 224.603953338 | 227.126805621 | 221.592824714 |
| IT_Energy_MWh | 182.037273638 | 184.386892300 | 176.836550843 |
| Average_PUE | 1.233834966 | 1.231794748 | 1.253094022 |
| Water_m3 | 1867.506179200 | 1870.475178900 | 1875.275334500 |
| Thermal_Violation_Count | 301 | 721 | 0 |
| Max_Zone_Temp_C | 29.205000040 | 29.560410226 | 26.593928031 |
| Thermal_Exceedance_Q1_C | 0.222503302 | 0.301939351 | — |
| Thermal_Exceedance_Q2_C | 0.522150899 | 0.752252872 | — |
| Thermal_Exceedance_Q3_C | 0.972113990 | 1.305138250 | — |
| MPC_Tight_Limit_Slack_Site_Steps | 0 | 0 | 0 |
| MPC_Active_Thermal_Dual_Site_Steps | 0 | 0 | 669 |
| MPC_Max_Zone_Prediction_Error_C | — | — | 0.102381210 |
| Min_Setpoint_C | 22.000000000 | 22.000000000 | 18.000000000 |
| Average_Setpoint_C | 22.000000000 | 22.000000000 | 18.458629464 |
| Max_Setpoint_C | 22.000000000 | 22.000000000 | 26.500000000 |
| SLA_Violation_Pct | 9.373078956 | 0.211955125 | 0.211955125 |
| SLA_Violation_Count | 8691 | 198 | 198 |
| SLA_transit_only_Count | 0 | 120 | 120 |
| SLA_queue_only_Count | 8691 | 55 | 55 |
| SLA_transit_dom_mixed_Count | 0 | 5 | 5 |
| SLA_queue_dom_mixed_Count | 0 | 0 | 0 |
| SLA_joint_compound_Count | 0 | 18 | 18 |
| SLA_explicit_defer_Count | 0 | 0 | 0 |
| Routed_Tasks | 94010 | 94010 | 94010 |
| Finished_Tasks | 92723 | 93416 | 93416 |
| Unfinished_Running | 628 | 546 | 546 |
| Unfinished_Pending | 659 | 0 | 0 |
| Unfinished_In_Transit | 0 | 48 | 48 |
| Battery_Charge_kWh | 0.000000000 | 0.000000000 | 14593.268992293 |
| Battery_Discharge_kWh | 0.000000000 | 0.000000000 | 13194.592257168 |
| Battery_Charge_Site_Steps | 0 | 0 | 99 |
| Battery_Discharge_Site_Steps | 0 | 0 | 287 |
| Battery_Simultaneous_Site_Steps | 0 | 0 | 0 |
| Battery_Min_SoC | — | — | 0.100000000 |
| Battery_Max_SoC | — | — | 0.900000000 |
| Battery_Initial_Stored_kWh | — | — | 3308.887787333 |
| Battery_Final_Stored_kWh | — | — | 3283.448848782 |
| Average_Step_ms | 11.184299552 | 10.526156994 | 23.006535865 |
| Average_5_Site_MPC_ms | — | — | 12.847233330 |
| Average_5_Site_MPC_Solve_ms | — | — | 11.692083322 |

同用 LC Step-Res 时，MPC-only 的综合成本减少 **964.83 USD（2.24%）**，电碳运营成本下降 **2.35%**，碳排减少 **2.603 t（4.61%）**，净总能耗减少 **4.135 MWh（1.71%）**。两组 LC 各路由 94,010 个任务、完工 93,416 个，SLA 违约 198 个（0.212%），传输费相同。

## 4. 异常与边界观察

- MPC-only 的真实区域最高温 **26.5939°C**，低于 27°C。共 669 个机房步的首步热等式敏感度为正，应急热松弛在闭环中为零。LP 按规格把参考设定点处的预测 IT 功耗放在热等式右端，真实仿真使用执行设定点下的 IT 功耗。首步区域温度最大差异 **0.1024°C**。机柜出风温度与冷却塔耗水继续使用平台原有估计。
- MPC 电池充电 99 个机房步、放电 287 个机房步，窗口末储能比初始少 **25.44 kWh**。实验电费按实际购电累计；期末储能残值仅进入滚动 LP，综合账本仍按实付记录。
- 同用 LC Step-Res 时，MPC 的 PUE 从 1.2318 升至 1.2531，IT 用电从 184.387 MWh 降至 176.837 MWh，降幅大于设施总用电的降幅。冷却塔估算耗水增加 4.80 m³。
- 两组 LC 的 198 次 SLA 违约中，纯传输 120 次、纯排队 55 次、传输主导的混合 5 次、共同累积 18 次。Local Only 的 8,691 次均来自排队。这三组规则调度均无显式 Defer 动作。
- 闭环 MPC 平均五站求解 **11.692 ms**，计入未来负载和经理轨迹读取后 **12.847 ms**，计入整个集群步进后 **23.007 ms**。主规格的 10 ms 性能优化目标在完整控制耗时口径下仍有差距。Phase A 的 15 ms 单测门槛见第 2 节。

## 5. 待决策问题

1. 下一轮继续使用 0.5°C 收紧裕度，还是基于多季节数据量化预测温差后再校准？本窗口最大偏差为 0.1024°C。
2. 后续比较是否要求首末 SoC 对齐，或增加期末库存调整后的成本列？本窗口净消耗初始储能 25.44 kWh。
3. Phase B 是否继续用已完工任务作为 SLA 主指标，并增列窗口末已超期仍未完成的任务数？
