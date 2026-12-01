# Phase 2 确定性滚动时空联合整数规划

Phase 2 把 Phase 1 的即时指派扩展为当前待调度任务的批量选站与派发时机选择。每隔 15 分钟更新一次状态并重新求解，默认派发窗口为 8 步。求解结果只提交当前一步，后续候选可在新一轮重排。能耗系数、固定 PUE、传输模型、SLA 和物理仿真沿用原设置。[Phase 1 数学模型](phase1_mathematical_model.md) · [研究计划](../superpowers/plans/2026-12-01-rolling-carbon-aware-scheduling.md)

## 原论文公式与本项目适配

下表中的数字为论文原编号。后文以 R1–R7 标记本项目公式。

| 论文位置 | 原文作用 | 本项目适配与代码位置 |
| --- | --- | --- |
| RAPID §2.2.2 (7)–(8)，第 7 页 | 用执行时长、功率、PUE 和执行能耗因子计算能耗，再结合时变电价和碳强度计量 | R2 按每个占用步累加碳排，使用 Phase 1 固定 CPU、GPU、内存系数及固定 PUE。`schedulers/fixed_energy_model.py`、`schedulers/rolling_candidate_builder.py` |
| RAPID §2.2.3 (9)–(10)，第 7 页 | 以数据量和带宽估计链路时延，以距离相关系数估计网络能耗 | R1 采用 DCcluster-Opt 吞吐与 RTT 模型及仓库的离散入队阈值，R3 使用平台固定 `0.06 kWh/GB`。`data/network_cost/network_delay.py`、`schedulers/resource_calendar.py`、`utils/transmission_cost_loader.py` |
| RAPID §2.2.3 (11)–(13)，第 7 页 | 用链路两端平均电价及碳强度核算各链路，计算与网络分量相加 | R3–R4 对跨站任务采用预测派发时刻的来源站碳强度，使用 Phase 0 实际派发账本结算。路径和链路不进入决策变量。`schedulers/rolling_candidate_builder.py`、`scripts/run_phase2_rolling_ilp.py` |
| RAPID §3.1 (14)–(15)、§3.2 (16)–(17)、(20)，第 8–9 页 | 预计算候选的归一化多指标分数，二元选择使每项任务恰选一个候选 | R4、R6 直接用 kg CO₂e 选取每项任务一个派发步和站点，以原 SLA 作硬约束。`schedulers/rolling_candidate_builder.py`、`schedulers/rolling_scheduler.py`、`schedulers/milp_solver.py` |
| RAPID §3.2 (18)–(19)，第 8–9 页 | 对各时段的 GPU 和链路带宽建立容量约束 | R5 把 GPU 扩展为 CPU、GPU、内存三种资源，纳入已运行、排队和在途任务。网络采用原站点对时延。`schedulers/rolling_candidate_builder.py`、`schedulers/resource_calendar.py` |
| RAPID §4.3.1 和 Algorithm 1，第 12 页 | 滚动更新预测与待调度池，冻结即将执行任务，按优先级及截止时间裕量逐项选择并登记资源 | Phase 2 每步更新状态，保留真实派发后的站点承诺，批量求解并模拟验证，只执行首步动作。`schedulers/state_snapshot.py`、`schedulers/rolling_scheduler.py`、`scripts/run_phase2_rolling_ilp.py` |
| RAPID §4.3.2 (23) 第 13 页与 §5.4 Figure 8 第 18–19 页 | 衡量逐项滚动贪心的复杂度，改变窗口检验碳排、时延和开销 | 实测候选数、容量行数、求解耗时、最优性差距及回退。窗口以本项目 15 分钟网格定义。`schedulers/rolling_scheduler.py`、`scripts/run_phase2_rolling_ilp.py` |
| CarbonEdge §4.2 (1)–(3)，§4.3 Algorithm 1，第 6–7 页 | 多维资源容量、时延筛选、每任务唯一选址及增量批量放置 | R1、R5、R6 使用站点与时间双索引，按预测完工和原截止时间筛选。`schedulers/rolling_candidate_builder.py`、`schedulers/rolling_scheduler.py` |
| CarbonEdge §4.2 (4)–(7)，第 6 页 | 对服务器开关状态约束，在优化目标中合并任务运行和服务器激活碳排 | R2–R4 估算任务运行与传输碳排，机房保持原配置，固定空载与制冷由仿真结算。`schedulers/rolling_candidate_builder.py`、`envs/sustaindc/dc_gym.py` |
| DCcluster-Opt §3.1–3.3，附录 B、D.2、D.6–7、E 和 F | 15 分钟逐任务选站及延期，工作量数据，传输计费、碳排、时延和机房物理仿真 | 复用 `envs/task_scheduling_env.py` 的动作语义、`simulation/cluster_manager.py` 的路由及在途交付、`envs/sustaindc/sustaindc_env.py` 的队列与完成规则。 |

RAPID-Online 每个调度轮次依任务优先级和截止时间裕量排序，再逐项挑选可行候选中分数最低的方案，立即预留 GPU 和链路资源，使本轮后继任务看到更新后的容量。其滚动贪心复杂度式 (23) 包含每项任务的重新考虑次数，以及站点、路径、候选开始时刻和资源表检查规模。Phase 2 结合其在线工作流与 §3 的候选二元化，采用批量两阶段整数规划。对 $n$ 项待调度任务、$|D|$ 个站点、$H$ 个派发时步，筛选前最多有 $n|D|H$ 个候选，整数求解计算开销由实测记录。原式 (23) 的结论适用于其贪心实现。[RAPID](https://doi.org/10.3390/su18189220)

RAPID §5.4 在 T1–T8 将窗口由 1 分钟扩为 5 分钟，原论文报告总碳排、电费和能耗分别减少 0.157%、0.842% 和 0.249%，平均时延由 0.685 分钟升至 1.155 分钟。主要收益出现在 1 到 2 分钟。该结果用于提出本项目的窗口敏感性问题。本项目 2 小时为 15 分钟网格上的默认实验设置，收益和时延由五站点回放测量。[RAPID §5.4](https://www.mdpi.com/2071-1050/18/18/9220)

另核对了本地 CarbonEdge、DCcluster-Opt、D3T 和 Applied Energy 论文。D3T 的任务与热管理双时间尺度控制，以及 Applied Energy 的机会约束、电力与算力双层优化留待后续研究。Phase 2 使用确定性点预测，决策范围为任务派发时间和目标站点。[CarbonEdge](https://doi.org/10.1145/3731545.3731576) · [DCcluster-Opt](https://doi.org/10.52202/085713-0172) · [D3T](https://doi.org/10.1109/TPDS.2025.3631654) · [Applied Energy](https://doi.org/10.1016/j.apenergy.2025.126971)

## 候选、资源日历与碳排计算

用 $t$ 表示当前 UTC 决策时刻，$\Delta=15$ 分钟。$\mathcal I_t$ 由已释放且尚未派发的任务构成，包括上一步延期任务和本步新到任务。用 $D$ 表示真实环境顺序下的站点集合，$s\in\{0,\ldots,H-1\}$ 表示相对派发时步，默认 $H=8$。$x_{ids}=1$ 表示计划将任务 $i$ 于 $t+s\Delta$ 派发到 $d$。每项任务带有来源站 $o_i$、传输数据量 $b_i$（GB）、需求 $u_i^k$（$k$ 为 CPU 核、GPU 及内存 GB）、持续时间 $T_i$ 和原有截止时刻 $L_i$。

平台时延函数给出秒数 $\delta_{id}$。设 $a_{ids}$ 为预计入队步、$p_{ids}$ 为只读队列仿真给出的预计开始步，资源释放步为 $e_{ids}$，完工时刻保留任务原始持续时间。

$$
a_{ids}=s+\begin{cases}0,&0\le\delta_{id}<900,\\ \lceil\delta_{id}/900\rceil,&\delta_{id}\ge900,\end{cases}
\qquad e_{ids}=p_{ids}+\max(1,\lceil T_i/\Delta\rceil),\qquad
f_{ids}=t+p_{ids}\Delta+T_i.\tag{R1}
$$

队列模拟保留原待执行队列顺序。每步先将已到的在途任务追加到当前队列，再追加这一步派发且时延小于 15 分钟的任务。达到阈值的未来派发任务在到达步交付，按派发步及同批动作顺序复现平台在途插入顺序。随后释放完工任务占用的资源，将候选任务放进原平台的逐任务检查流程。资源不够时任务回到队尾，同一步余下任务继续尝试。预计资源占用为半开区间 $[p_{ids},e_{ids})$。传输时延为 14、15、16 分钟的任务分别在派发当步、下一步和第二步入队。候选派发窗口结束后，队列仿真、资源日历和碳强度预测继续覆盖完整执行区间。[平台路由](../../simulation/cluster_manager.py) · [站点队列](../../envs/sustaindc/sustaindc_env.py)

令 $\beta_d$ 为已有的三项固定 IT 功率系数（kW/资源单位），$\mathrm{PUE}_d$ 为既有固定 PUE。$\widehat I_d(t+\tau\Delta\mid t)$ 是在 $t$ 做出的站点碳强度预测，单位为 g CO₂e/kWh。计算使用每个预计占用步的固定任务电量进行计量。

$$
c^{\mathrm{cmp}}_{ids}=\frac{0.25\,\mathrm{PUE}_d\,(\beta_d^\top u_i)}{1000}
\sum_{\tau=p_{ids}}^{e_{ids}-1}\widehat I_d(t+\tau\Delta\mid t).\tag{R2}
$$

$$
c^{\mathrm{net}}_{ids}=\mathbf 1_{d\ne o_i}\,\frac{0.06\,b_i}{1000}
\widehat I_{o_i}(t+s\Delta\mid t).\tag{R3}
$$

$$
\min_x\ C(x)=\sum_{i\in\mathcal I_t}\sum_{(d,s)\in\mathcal A_i}
\left(c^{\mathrm{cmp}}_{ids}+c^{\mathrm{net}}_{ids}\right)x_{ids}.\tag{R4}
$$

$\mathcal A_i$ 保留资源需求未超过站点容量、存在预计执行区间且 $f_{ids}\le L_i$ 的候选。$C_d^k$ 表示站点资源容量，$B_d^k(\tau)$ 是从当前快照中已运行、排队和在途任务重放所得的背景占用。时域覆盖背景与候选的各个有效占用步，其容量上限可以按事件区间写成等价的稀疏行。

$$
\sum_{i\in\mathcal I_t}\sum_{s:(d,s)\in\mathcal A_i}
u_i^k\,\mathbf 1_{[p_{ids},e_{ids})}(\tau)\,x_{ids}
\le C_d^k-B_d^k(\tau),\qquad \forall d,\tau,k.\tag{R5}
$$

$$
\sum_{(d,s)\in\mathcal A_i}x_{ids}=1,\qquad x_{ids}\in\{0,1\},\qquad
\forall i\in\mathcal I_t.\tag{R6}
$$

已经派发的任务保留其目的站。未来真实到达任务在决策时不可见，直到释放后才进入 $\mathcal I_t$。既有任务的占用预测会随新来的真实任务和实际队列状态更新。R2 面向优化排序，实际评估按原模型累计整窗用电和碳排，包含空载与制冷。实际网络费用、能耗与碳排只对真正派发的任务一次计账，使用 Phase 0 的派发时间及来源站碳强度。[Phase 0 账本](../../scripts/run_phase0_baselines.py)

## 早派发、整批检验及滚动执行

第一阶段最小化 R4。第二阶段以第一次得到的碳排基准 $C_{\mathrm{ref}}$ 建立近等碳约束，在绝对容差 $\varepsilon_C$（kg CO₂e）内优先减小所有选中候选的派发步总和。第一阶段证实最优时 $C_{\mathrm{ref}}=C^\star$，时限下的可行整数解须标明求解状态及差距。

$$
\min_x\ \sum_{i\in\mathcal I_t}\sum_{(d,s)\in\mathcal A_i}s\,x_{ids},
\qquad C(x)\le C_{\mathrm{ref}}+\varepsilon_C,\qquad\text{R5、R6 成立}.\tag{R7}
$$

通过二元性和线性约束检查的整批候选，按计划的派发步及动作顺序联合重放。执行区间改变时更新候选的占用区间、截止筛选及相应计算碳排，再在有限轮次内重新求解。第二阶段和重求共享单步预算，初始为 30 秒。可执行的整数方案需通过整批资源与 SLA 检验。求解或候选验证未得合格整数方案时，按 Phase 1 规则立即派发到预计最早可行完工的站点。如果连这一步也耗尽预算，直接派发到来源站并记录未能验算的窗口。固定候选模型无解表示当前列中未找到可行组合。最优性证书适用于该轮固定候选模型。[求解器](../../schedulers/milp_solver.py) · [滚动调度](../../schedulers/rolling_scheduler.py)

每个任务 $s=0$ 的动作是环境中目标站点的位置加一。若 $s>0$，执行延期动作 `0`，当前任务随原环境的延期列表进入下一轮。未来方案只用于规划，已延期任务沿用最初释放时的账本标识。释放窗口结束后继续调度已有延期任务，统一结算收尾窗口，所有已释放任务仍进入 SLA 与完成率分母。$H=1$ 且采用持久性预测时复用 Phase 1 的即时行为，包含它的候选、约束和历史回放回归。[实验与账本](../../scripts/run_phase2_rolling_ilp.py)

## 因果预测与实验归因

- `persistence` 将在决策时可得的最近整点原始值延伸到各候选的最后一个占用步。$H=1$ 时，R2 回到 Phase 1 的执行期持久碳强度乘任务固定总用电。
- `historical` 用目标 UTC 时段对应的历史同期值产生点预测。候选包含 24 小时滞后与过去若干天同小时均值，仅用正式测试周之前的 7 月数据比较误差及定型。最终方法、验证切分和覆盖规则由阶段报告固定。预测期长时，每个目标小时只使用决策时已知的对应历史观测。C 与 D 使用同一冻结规则。
- `oracle` 只作为隔离的理想信息参考，使用目标原始整点真实值。在同一近似候选机制下比较，可用于研究未来信息价值。该结果不构成高保真仿真全局下界。主实验的读取截止为决策时刻前的最近整点，原平台非整点插值仅留在仿真结算口径。

主要比较是 A（即时、持久性）、B（滚动、持久性）、C（即时、历史预测）、D（滚动、历史预测）。B–A 与 D–C 在各自预测信息固定时检验延期的增益，C–A 与 D–B 在各自派发窗口固定时检验预测的增益。总碳与 SLA 均取相同队列语义、高保真物理模型、任务与收尾窗下的实际结果。预测目标、选站及延期轨迹用于解释差异。预测模块输出点估计和预试验误差，风险机制留待后续。[碳观测](../../schedulers/state_snapshot.py) · [预测实现](../../schedulers/carbon_forecaster.py) · [Phase 1 实验口径](../../experiment_reports/phase1_immediate_milp_report.md)
