# Phase 1 即时整数规划的数学模型

每 15 分钟对当前到达的一批任务联合选站。二进制变量 $x_{id}$ 表示任务 $i$ 在当前决策步立即派发到站点 $d$。站点仍按 DCcluster-Opt 的在途交付、资源释放及逐任务排队规则决定实际开始时间。优化器估计执行区间并将其作为候选的固定参数。

## 原论文与本阶段公式的对应

| 来源及原编号 | 原文用途 | Phase 1 用法及代码 |
| --- | --- | --- |
| CarbonEdge §4.2 (1) | 按服务器及资源维度限制总需求，容量受 $y_j$ 开机状态控制 | 保留多资源约束，索引改为站点、时间、CPU/GPU/内存，剩余量来自已承诺任务日历。`schedulers/resource_calendar.py`、`schedulers/candidate_builder.py` |
| CarbonEdge §4.2 (2) | 来源到服务器的延迟满足应用延迟上限 | 按平台传输函数及离散队列预估端到端完成时刻，用任务已有 SLA 截止时间筛选站点。`schedulers/candidate_builder.py` |
| CarbonEdge §4.2 (3) | 每个应用选一台服务器 | 每个任务选一个数据中心。`schedulers/candidate_builder.py` |
| CarbonEdge §4.2 (4)、(5) | 已开服务器保持开启，放置须关联开启状态 | DCcluster-Opt 的站点与基础设施持续按原配置运行，模型只含派发变量。`schedulers/immediate_scheduler.py` |
| CarbonEdge §4.2 (6)、(7) | 应用执行碳与新增开机碳之和，求解受约束的放置与开机决策 | 执行能耗乘目的站碳强度，叠加派发传输碳，满足硬 SLA 后最小化该目标。`schedulers/candidate_builder.py`、`schedulers/milp_solver.py` |
| CarbonEdge §4.3 Algorithm 1 | 按批计算延迟、筛选、读取状态、求解并提交 | 逐步快照、候选筛选、全批队列验算、派发。`schedulers/state_snapshot.py`、`schedulers/immediate_scheduler.py` |
| RAPID §2.2.2 (7)、(8) | 执行能耗由时长、功率、PUE 及执行控制因子确定，再乘时变电价和碳强度 | 以站点固定线性 IT 功率及固定 PUE 计算执行能耗，采用最后可得整点碳强度的持久性估计。只以碳排为目标。`schedulers/fixed_energy_model.py`、`schedulers/candidate_builder.py` |
| RAPID §2.2.3 (9)、(10) | 带宽决定传输时延，数据量乘系数得到链路能耗 | 复用平台区域传输时延和 Phase 0 的 0.06 kWh/GB 固定能耗。`data/network_cost/network_delay.py`、`utils/transmission_cost_loader.py` |
| RAPID §2.2.3 (11)、(12)、(13) | 两端平均电价/碳强度，按路径叠加网络影响，并汇总计算与网络影响 | 按 Phase 0 在派发步以来源站碳强度一次计账。原平台提供站点对传输模型，路径与链路带宽不作为决策。`schedulers/candidate_builder.py`、`scripts/run_phase0_baselines.py` |
| RAPID §3.1–3.2 (14)–(17) | 固定候选评分及二进制选择，总目标与唯一选择 | 本阶段每个站点对应一个候选，在硬 SLA 下用未归一化的 kg CO₂e 评分。`schedulers/candidate_builder.py`、`schedulers/milp_solver.py` |
| RAPID §3.2 (18)、(19)、(20) | 按时段限制 GPU 与链路带宽，变量取二值 | 将 (18) 扩展到三种资源；向原网络接口查询时延，并保留二元选择。`schedulers/resource_calendar.py`、`schedulers/candidate_builder.py` |
| DCcluster-Opt §3.1–3.3；附录 B.1–B.3、D.2、D.4、D.6–D.7、E.1–E.4、F.3.1–F.3.2、F.5 | 仿真步与调度接口，IT/热/制冷模型，任务及来源、碳数据、传输费用/能耗/碳排/时延；附录 E 的相关式未编号 | 复用 `TaskSchedulingEnv.step`、`route_task`、站内队列及 Phase 0 账本。具体阈值与先后顺序按当前仓库源码。 |

主要原文为 [CarbonEdge](https://doi.org/10.1145/3731545.3731576)、[Sustainable AI Request Scheduling with Joint Compute, Network, and Power Optimization](https://doi.org/10.3390/su18189220) 与 [DCcluster-Opt](https://doi.org/10.52202/085713-0172)。

本地另外两篇论文讨论双时间尺度任务与热管理，以及机会约束下的双层算电协同。这些方法分别留给后续动态能耗与不确定性建模。[D3T](https://doi.org/10.1109/TPDS.2025.3631654) · [Applied Energy 126971](https://doi.org/10.1016/j.apenergy.2025.126971)

## 本项目适配式

以下 P1–P5 属于本项目。设 $u_i=(u_i^{CPU},u_i^{GPU},u_i^{MEM})$，$T_i$ 为实际任务时长。站点 $d$ 在当前批次背景下预测开始步 $s_{id}$，资源占用到释放步 $e_{id}=s_{id}+\max(1,\lceil T_i/15\text{ min}\rceil)$（半开区间）。预计完成时刻为开始时刻加原任务时长。网络时延小于 900 秒时当步入队，其余在到达时刻后的首个网格步入队，等于 900 秒时在下一步入队。

$$
 E^{\mathrm{cmp}}_{id}=\mathrm{PUE}_d\,(\beta_d^\top u_i)\,(e_{id}-s_{id})\times 0.25 \qquad\text{(P1)}
$$

系数 $\beta_d$ 分别为 kW/CPU 核、kW/GPU、kW/GB 内存。参考工况独立于正式测试周。对五站点分别安排固定制冷设定下的合成干湿球温度和 CPU/GPU/内存负载组合，以同温度空载 IT 功率作基准，对 IT 差分做零截距非负最小二乘拟合。固定 PUE 用标定工况的设施功率之和除以 IT 功率之和。使用独立留出工况报告 IT 与设施增量的 MAE、RMSE。平台固定 DRAM 背景功率下，内存拟合斜率反映包括风扇负载变化在内的整体响应。优化时只读取固定系数。

$$
 c_{id}=E^{\mathrm{cmp}}_{id}\,I_d(\lfloor t\rfloor_{\mathrm h})/1000
       +\mathbf 1_{o_i\ne d}\,0.06\,b_i I_{o_i}(\lfloor t\rfloor_{\mathrm h})/1000 \qquad\text{(P2)}
$$

碳强度 $I$ 单位为 g CO₂e/kWh，$b_i$ 为 GB。在线目标在整个预测执行区间内保持决策时最近整点的原始碳强度。假定时间戳当小时可用，归档不提供实际发布时间。仿真事后仍按 Phase 0 的原物理模型及计量信号结算，因此两者在碳数据插值和预测误差上可以不同。

$$
\min\sum_i\sum_{d\in D_i} c_{id}x_{id},\qquad
\sum_{d\in D_i}x_{id}=1,\quad x_{id}\in\{0,1\}\qquad\text{(P3)}
$$

$$
\sum_{i:d\in D_i}u_i^k\,\mathbf 1_{[s_{id},e_{id})}(\tau)x_{id}
\le C_d^k-B_d^k(\tau)\quad\forall d,\tau,k\in\{CPU,GPU,MEM\}\qquad\text{(P4)}
$$

$$
D_i=\{d:\ u_i\le C_d,\ \mathrm{finish}_{id}\le\mathrm{deadline}_i\}\qquad\text{(P5)}
$$

日历 $B_d^k$ 来自正在运行的任务、站内等待任务和已派发在途任务。在同一时步按实际顺序交付已到在途任务、加入当步派发的任务、释放完成任务资源，再逐个尝试当前队列。暂不可运行的任务回队尾，同一步的后续任务仍可尝试。只需在容量或占用变化的步建立等价稀疏约束。

单候选先按已有任务单独估计，随后将整数解的所有任务按动作原顺序加入站内队列做全批验证。选中候选的执行区间发生变化时，有限次更新候选并重求。接受整数解前校验变量和约束并重新验算 SLA。若近似模型无可行结果或超时无已验证可行整数解，按释放顺序为任务逐一选择预测最早完工的站点。回退保留所有任务，记录预计违约、没有可运行站点和求解原因。允许保留已经通过全批验证的可行解。固定窗口 ILP 的不可行仅涉及当时的列空间，按序运行仍可能满足 SLA。后续真实新任务仍可能改变尚未开跑任务的等待时间。

## 实施及验收顺序

1. 校准固定能耗，验证 Gurobi 或 HiGHS 与仿真位于同一解释器。
2. 以人工边界算例验证快照、事件日历、候选、三资源稀疏约束及求解/回退。验证在线碳输入的时间边界。
3. 使用逐任务 `manual_rl` 接口执行站点动作。沿用 Phase 0 统一账本，核对每步派发和窗口释放数，并记录预计开跑、完工与实际时间差。
4. 运行短窗、一天和七天配对实验，检查完整周的任务指纹，保存各算法的运行账本和求解诊断。
