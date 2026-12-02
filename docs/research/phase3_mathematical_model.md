# Phase 3 状态感知的 IT 与制冷新增碳排模型

Phase 3 保留 Phase 2 的滚动派发、任务截止时间、容量和原平台计量。在每个站点与执行步，用原物理模型描述背景负载和新增任务共同造成的设施功率变化。这里的新增碳排指调度导致的设施用电差乘以区域平均碳强度。本阶段的优化对象仍是任务派发站点和时间。[Phase 2 数学模型](phase2_mathematical_model.md) · [Phase 2 实验报告](../../experiment_reports/phase2_rolling_ilp_report.md)

## 原文公式与运行源码

| 来源及原编号 | 原文物理关系或算法 | 当前仓库的计算路径和本阶段处理 |
| --- | --- | --- |
| DCcluster-Opt 附录 B.1 第 21–22 页，(2)–(6) | 从进风温度的线性功耗比例开始，加 CPU 利用率项，乘满载功耗；(5)–(6) 给温度比例斜率及截距 | 正式路径是 `Rack.compute_instantaneous_pwr_vecd`。基线比例采用 `(m_cpu+0.05)*inlet_temp+c_cpu`，在满载功耗乘利用率比例后取 `max(P_idle, ·)`。`DC_Config` 为正式站点显式构造每个服务器的 384 W 满载、20 W 空载参数。 |
| DCcluster-Opt 附录 B.1 第 22 页，(7)–(9) | GPU 截距为闲置功耗，系数为满载与闲置之差，利用率通过 $\log_2(1+u)$ 进入 | 活跃路径在对数内使用 `GPU_load_pct/100.0`。环境将利用率分数乘 100 后传入，以分数进入该式，满载时对数为 1。 |
| DCcluster-Opt 附录 B.1 第 23 页，(10) | 静态 DRAM 功率为 $0.07\,M_{\rm GB}/N_{\rm racks}$ W/机架 | 源码维持固定装机内存背景功率，内存利用率进入 IT 风扇负载。 |
| DCcluster-Opt 附录 B.1 第 23 页，(11)–(16) | 温度和有效负载决定风扇比率，再按比率换算功率；(14)–(16) 给斜率、截距和范围差 | 当前向量化风扇基准为 `10*m_itfan*Tinlet + 5*c_itfan`，负载项为 `ratio_shift_max_itfan * effective_load / 20`。有 GPU 的机架采用百分数单位下 CPU、GPU、内存三项平均值。风量由同一比率乘额定风量得到。 |
| DCcluster-Opt 附录 B.1 第 23–24 页，(17)–(18) | 各服务器 CPU、GPU、风扇和静态内存组成机架 IT 总功率，站点再对机架求和 | `DataCenter_ITModel.compute_datacenter_IT_load_outlet_temp` 令所有机架利用率相等，按首架计算并扩展到全部机架。各逻辑资源仍分别约束。 |
| DCcluster-Opt 附录 B.2 第 24 页，(19)–(21) | IT 功率转为发热，机架热平衡决定外流温度，CRAC 回风温度对各机架出风和回风接近温差取平均 | 机架供风接近温差先夹在 3.8–5.3°C 再加制冷设定。热平衡函数用当前 IT 功率、当前风量和源码系数，无上一步温度项。 |
| DCcluster-Opt 附录 B.3 第 25–26 页，(22)–(24) | CRAC 热负荷由流量、空气热容、温差决定；给出 CRAC 风扇功率及压缩机的部分负载模型 | `calculate_HVAC_power` 用密度、单位 IT 功率流量与当步 IT 功率求风量，温差取正部。压缩机采用 `calculate_chiller_power`，含室外干球、容量曲线、部分负载和循环因子。CRAC 的热负荷作为压缩机和冷却塔输入。 |
| DCcluster-Opt 附录 B.3 第 25–26 页，(25)–(27) | 冷却塔风扇立方律以及两种水泵的压降、流量和效率公式 | 源码给塔风量比设置上限，室外干球小于 5°C 时塔风扇项为零。虽然函数还返回 CRAC 风扇和两种水泵功率，`dc_gym.step` 实际汇总的 HVAC 仅为 `CT_Cooling_load + Compressor_load`。 |
| CarbonEdge §4.2 第 6 页，(6)–(7)；§4.3 Algorithm 1 | (6) 合计任务运行碳与新增开启服务器的碳，(7) 在约束下最小化；增量批量放置读取现有状态 | 采用批量放置与背景状态概念。下文的非线性 IT/HVAC 同工况差分、聚合负载与近似求解属于本项目适配。 |
| D3T §III-B 第 234–235 页〔本地 PDF 第 5–6 页〕，(1)–(13) | (1)–(2) 描述服务器负载和 IT 能耗；(3)–(9) 描述冷机、冷却塔、水泵与 CRAC；(10)–(13) 描述气流回流、热负荷与制冷总功耗 | 采用 IT 发热与制冷耦合的建模思想。实际物理公式和设备项取仓库路径；控制保持固定 22°C 与 15 分钟统一时步。 |
| RAPID §2 (7)–(13)、§3 (14)–(20)、§4.3 | 计算/网络分量、整数候选唯一选择和资源约束，以及在线滚动更新 | 继续沿用 Phase 2 的候选、网络碳和滚动验证机制。RAPID §4.3 的原始在线算法采用滚动贪心。 |
| Applied Energy，402 (2026)，126971 | 多源不确定性下算电双层协调及内生风险反映电价 | 本阶段边界是确定性点预测。该文献用于后续风险建模参考。 |

公式的原始参考为 [DCcluster-Opt](https://doi.org/10.52202/085713-0172)、[CarbonEdge](https://doi.org/10.1145/3731545.3731576)、[D3T](https://doi.org/10.1109/TPDS.2025.3631654)、[RAPID](https://doi.org/10.3390/su18189220) 和 [Applied Energy](https://doi.org/10.1016/j.apenergy.2025.126971)。对应运行源码见 [机架与冷却模型](../../envs/sustaindc/datacenter_model.py)、[站点功率结算](../../envs/sustaindc/dc_gym.py)、[资源与步进](../../envs/sustaindc/sustaindc_env.py) 和 [配置解析](../../utils/dc_config_reader.py)。

### 逻辑资源和物理设备

调度使用 `datacenters.yaml` 中的 CPU 核、逻辑 GPU 和内存 GB。各站点用已用量除以对应逻辑容量得到利用率分数并均匀施加于机架。物理规格由 `DC_Config` 派生：先取 $\max(\lceil C_{\rm CPU}/64\rceil,\lceil C_{\rm GPU}/4\rceil)$ 台服务器的尺寸，再按每架 25 台向上取整确定机架数。每架的 CPU 核与 GPU 规格长度分别按逻辑总量和机架数向上取整。机架实例按电功率上限保留服务器。带 GPU 标志的机架按保留服务器构建 GPU 功率向量，超出显式 GPU 规格长度的服务器落到源码的 NVIDIA 缺省参数。物理计算向量长度由此可与逻辑 GPU 数不同。下表是当前配置构建结果。[站点配置](../../configs/env/datacenters.yaml) · [设备规格](../../configs/dcs/dc_config.json)

| 站点 | 逻辑 CPU 核 / GPU / 内存 GB | 机架数 | 每架构造的 CPU 服务器 / 显式 GPU 规格数 | 首架实际 CPU / GPU 向量长度 |
| --- | --- | ---: | ---: | ---: |
| US-CAL-CISO | 50,000 / 1,000 / 80,000 | 32 | 25 / 32 | 25 / 25 |
| DE-LU | 85,000 / 600 / 80,000 | 54 | 25 / 12 | 24 / 24 |
| CL-SIC | 110,000 / 300 / 60,000 | 69 | 25 / 5 | 24 / 24 |
| SG | 75,000 / 700 / 50,000 | 47 | 25 / 15 | 24 / 24 |
| AU-NSW | 65,000 / 300 / 60,000 | 41 | 25 / 8 | 24 / 24 |

物理评估器以独立的站点实例复用 `make_dc_env` 的完整构造。该函数先调用 `chiller_sizing`，用 30°C 的室外设计温度计算尺寸，并覆盖原配置中的冷却塔参考风量与 `CT_FAN_REF_P`。后者同时进入原代码的压缩机容量与塔风扇公式。用原 JSON 默认参数直接构建 HVAC 会遗漏该尺寸步骤。独立评估与实际仿真使用一致的利用率、干湿球温度和制冷设定作为数值核对。真实站点状态只读。独立实例中的风量、机架温度和当前出力在每次评估按输入重算，当前固定设定的功率路径没有上一时步的热储能状态。此模型描述每步准稳态响应，热惯性与温控动作属于不同扩展。[工厂构造](../../utils/make_envs.py) · [独立物理评估](../../schedulers/physical_energy_model.py) · [既有物理标定](../../scripts/calibrate_phase1_energy.py)

### 同工况差分和负值

设站点 $d$ 的三项利用率为 $u=(u_{\mathrm{CPU}},u_{\mathrm{GPU}},u_{\mathrm{MEM}})$，用 $w$ 表示干球与湿球温度，$\theta$ 表示制冷设定，$F_d(u,w,\theta)$ 为独立机房给出的设施功率，单位为 kW。单任务的检验差分为

$$
\Delta P_{d,i}=F_d\bigl(u_0+u_i/C_d,w,\theta\bigr)-F_d(u_0,w,\theta).\tag{D1}
$$

相同天气和制冷设定确保差分来自负载改变。负差值保留原符号。独立复算的一例为 US-CAL-CISO、干球 40°C、湿球 36°C、设定 22°C，CPU 和 GPU 利用率固定 0.70，内存由 0.15 升到 0.16。IT 增加 0.029 kW，HVAC 减少 10.075 kW，设施净减少 10.046 kW。每架风量由 5.146 增至 5.151 m³/s，CRAC 回风温度由 63.101 降至 63.064°C，冷却热负荷由 2,392.091 降至 2,390.033 kW。静态内存自身功耗恒定；在这个参考工况中，向量化风扇模型增加的气流降低了回风温升和模型计得的冷却负荷。负值属于当前模型在该工况的响应，需在独立样本中检查频率与近似误差。该算例本身不支持真实机房中加任务必然节能的推论。

## 聚合执行负载和设施碳排

令当前决策时刻为 $t$、步长 $\Delta=0.25$ h。$x_{ids}$ 选定任务 $i$ 的站点 $d$ 和派发步 $s$。占用区间 $[p_{ids},e_{ids})$、截止可行性和容量行沿用 Phase 2。$B^k_{d\tau}$ 包括在运行、排队和在途的既有任务预计占用，$C_d^k$ 是逻辑容量，$a_i^k$ 是计划任务需求。全部选中列对同站点、同执行步共同作用。

$$
u^k_{d\tau}(x)=
\frac{B^k_{d\tau}+\sum_{i,s}a_i^k\,\mathbf{1}_{[p_{ids},e_{ids})}(\tau)x_{ids}}
 {C_d^k},\qquad
u^k_{d\tau,0}=\frac{B^k_{d\tau}}{C_d^k}.\tag{D2}
$$

$$
\Delta P_{d\tau}(x)= F_d(u_{d\tau}(x),\widehat w_{d\tau\mid t},\theta_d)
 - F_d(u_{d\tau,0},\widehat w_{d\tau\mid t},\theta_d).\tag{D3}
$$

$$
C_t(x)=\sum_{d,\tau} \frac{\Delta}{1000}
 \widehat I_{d\tau\mid t}\,\Delta P_{d\tau}(x)
 +\sum_{i,d,s} c_{ids}^{\mathrm{net}}x_{ids},
\qquad
c_{ids}^{\mathrm{net}}=\mathbf{1}_{d\ne o_i}
 \frac{0.06\,b_i}{1000}\,\widehat I_{o_i,s\mid t}.\tag{D4}
$$

$\widehat I$ 的单位为 g CO₂e/kWh；$b_i$ 为 GB。逐步 ΔP 相减后再乘强度；目标涵盖预测派发窗之后的完整执行区间。两个任务在同一站点执行的新增功率是同一个聚合状态差分，独立任务差分可用于人工验证和诊断。优化端的网络项按预测派发时刻的来源站强度估算。实际网络计账仍由真实派发触发。[Phase 2 候选](../../schedulers/rolling_candidate_builder.py) · [资源日历](../../schedulers/resource_calendar.py) · [统一网络账本](../../scripts/run_phase0_baselines.py)

## 分段线性近似与整数规划

### 固定线性与动态 IT

F 直接复用 Phase 2 D 组的原固定 IT 系数及固定 PUE。L 从同一天气、同一设定且非零背景的配对设施差值拟合固定三项斜率。以资源需求数量或等价的站点利用率差为自变量，斜率单位分别为 kW/资源单位或 kW/单位利用率。背景项在相减时消去。

对任意配对工况，以 $\Delta I$、$\Delta F$ 表示物理 IT 和设施增量，以 $\widehat{\Delta I}$ 表示原固定线性 IT 增量。F 的设施增量误差可分解为

$$
\mathrm{PUE}_d\,\widehat{\Delta I}-\Delta F
=\mathrm{PUE}_d\,(\widehat{\Delta I}-\Delta I)
 +(\mathrm{PUE}_d\,\Delta I-\Delta F).
$$

第一项是固定 IT 拟合误差乘固定 PUE，第二项是即使已知真实 IT 增量仍由固定 PUE 带来的设施误差。独立重放 Phase 1 的 5 站合成留出网格时，将各项 RMSE 除以实测设施增量的均方根，第一项为 1.008%–1.012%，第二项为 59.337%–59.559%，总误差为 59.628%–59.851%。按站求均值得到的总偏差也主要来自第二项。上述分解是增量误差恒等式，各分量 RMSE 无法通过直接相加得到总 RMSE。[Phase 1 标定](../../scripts/calibrate_phase1_energy.py) · [Phase 1 实验报告](../../experiment_reports/phase1_immediate_milp_report.md)

在固定设定下，当前向量化 CPU 功耗只有温度常数和 CPU 利用率，GPU 对数项只有 GPU 利用率，DRAM 背景功率恒定，IT 风扇功耗对三项百分比的平均值是仿射的。因而用独立物理采样生成各轴增量曲线 $g_{dk}$，写为

$$
\widehat P_d^{\rm IT}(u)=P_d^{\rm IT}(0)+\sum_k g_{dk}(u^k),
\qquad g_{dk}(0)=0.\tag{D5}
$$

N 用相同工况的动态 IT 差乘 Phase 1 的站点固定 PUE。该写法的可加性来自固定制冷设定下的运行代码；独立混合负载样本验证组分拟合误差。

### 动态 HVAC 的联合负载响应

令 $z=(u^\mathrm{CPU}+u^\mathrm{GPU}+u^\mathrm{MEM})/3$，$I=\widehat P_d^{\rm IT}(u)$。当前机架风量是 $z$ 的仿射函数，供风温度在固定设定下为常数。将机架 IT 功率写为站点 IT 功率按机架数分摊，则 B.2 物理路径与源码的 CRAC 热负荷可以记为 $Q_d(I,z)$。用运行代码的系数，以 $n$ 表示站点机架数、$v_d(z)$ 表示机架总风量：

$$
T_R(I,z)= T_{\rm in}+
 \frac{1.918\,(1000 I/n)^{1.096}}{c_p\rho\,v_d(z)^{0.824}\,0.526}
 -14.01+\overline{\Delta T_{\rm return}},
\qquad
Q_d(I,z)=\rho\alpha_{\rm CRAC}\,c_p\,I\,[T_R(I,z)-\theta_d]_+.\tag{D6}
$$

$I$ 和 $Q$ 均为 kW，$\alpha_{\rm CRAC}$ 为源代码的单位 IT 功率供风参数。用背景点 $(I_0,z_0)$ 的局部线性近似构建当步聚合虚拟热负荷 $Q_{\rm app}$：

$$
Q_{\rm app}(I,z)=Q_d(I_0,z_0)+
 \left.\partial_I Q_d\right|_0 (I-I_0)+
 \left.\partial_z Q_d\right|_0 (z-z_0).\tag{D7}
$$

按站点和预测干球温度，在固定制冷设定下用原冷机与塔风扇输出采样一维曲线 $H_d(Q,\widehat T_{\rm dry})$。D 组以

$$
\widehat F_d(u)=\widehat P_d^{\rm IT}(u)+
 \widehat H_d(Q_{\rm app}(I,z),\widehat T_{\rm dry})
 \tag{D8}
$$

替换 D3 的物理函数。这让 HVAC 同时响应聚合 IT 功率和聚合风量指标。曲线以零热负荷的设备响应覆盖负的虚拟热负荷区间，沿用 D6 中热负荷的物理非负性。最终的设施功率差保持有符号。低载密采样、混合负载和非零背景配对样本用于验证局部线性热负荷近似与分段曲线。独立验证区分绝对功率误差和新增功率误差，后者是优化端的主要准确度验收。[功率近似](../../schedulers/dynamic_energy_model.py) · [标定入口](../../scripts/calibrate_phase3_energy.py) · [独立验证](../../scripts/validate_phase3_energy.py)

每条分段曲线仅允许相邻两个断点插值。设断点为 $(\xi_j,p_j)$，$z_h$ 选择区间 $[\xi_h,\xi_{h+1}]$，以下邻接形式说明需满足的约束集合：

$$
v=\sum_j\lambda_j\xi_j,\qquad
P=\sum_j\lambda_jp_j,\qquad
\sum_j\lambda_j=1,\quad
\sum_h z_h=1,\quad
0\le\lambda_j\le z_{j-1}+z_j,\quad z_h\in\{0,1\}.
\tag{D9}
$$

越界的区间下标按 0 处理。实现采用等价的有序增量形式：只有前一段增量填满，后一段才可启用。D9 对非单调曲线也限制在真实相邻线段内，保留近似模型的有符号差分。Gurobi 与 HiGHS 共用同一套线性约束和整数解校验。仅为候选可达负载区间内的断点增加变量；候选有效集合与背景占用不变的连续执行步合并为一个区间，区间的碳权重仍逐步相加。[分段模型](../../schedulers/piecewise_energy_model.py) · [混合整数求解](../../schedulers/mixed_milp_solver.py)

碳主目标与 Phase 2 的相近碳排下早派发次级目标共用 30 秒预算。整批候选经只读队列仿真复查，执行区间修订时同步更新聚合负载、分段模型和碳目标。先保持唯一分配、资源容量、原截止时间与网络限制，再执行通过验算的首步动作。不可行或时限内缺少合格解时按原明确规则回退并计数。[滚动调度基础](../../schedulers/rolling_scheduler.py) · [聚合滚动目标](../../schedulers/dynamic_rolling_scheduler.py)

## 因果预测与实验对照

主实验使用 Phase 2 冻结的 24 小时同期碳预测，每个决策仅用当时已知的整点原始值。天气读取归档小时值，按文件的固定 `utc_offset_seconds` 从当地标签转 UTC，选用决策时最近可得小时值做持久性预测至完整执行区间。湿球输入沿用原平台的 `0.9 × 原始干球` 近似并执行同样的输入范围裁剪，用于水耗路径。计入设施目标的 HVAC 接收干球温度。正式评价继续用原环境的 15 分钟插值方式计算天气。原始时间戳视为可观测时间，归档未单列发布延迟。离线预测误差在策略执行后汇总。[碳预测](../../schedulers/carbon_forecaster.py) · [因果天气](../../schedulers/weather_forecaster.py) · [原天气管理](../../utils/managers.py)

| 对照组 | 调度目标中的设施功率 | 主要比较 |
| --- | --- | --- |
| F · Rolling-Fixed | Phase 2 D 组的原固定 IT 斜率与固定 PUE | 与 Phase 2 核对原派发记录和未四舍五入的实际碳排 |
| L · Rolling-Facility-Linear | 在非零背景配对差值上直接拟合的设施固定线性系数 | L–D 评估动态响应相对直接设施线性基线的作用 |
| N · Rolling-Nonlinear-IT | 动态 IT 差乘原固定 PUE | F–N 比较 IT 负载响应；N–D 比较动态 HVAC |
| D · Rolling-Dynamic | 动态 IT 与耦合动态 HVAC 的聚合差分 | F–D 比较整体变化 |

各组使用相同任务、记录范围、站点、碳预测、SLA、滚动窗口及原物理仿真。实际结果使用统一账本，包含背景设施功耗与已实际派发的网络耗能和碳排。阶段验收先比较独立功率验证误差，再比较短窗、一天和七天实际总碳、SLA、等待、派发与选站变化。预测目标和误差用于解释派发差异。[实验入口](../../scripts/run_phase3_dynamic_milp.py)
