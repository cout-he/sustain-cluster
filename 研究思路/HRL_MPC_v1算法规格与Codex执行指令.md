# HRL-MPC v1 算法设计规格与 Codex 执行指令（第一性原理校准版）

> **定位**：基于 `SustainCluster`（`DCcluster-Opt` 已校准底座）开发 **“上层强化学习（PPO）+ 下层物理凸优化（MPC）+ KKT 影子价格双向耦合”** 的 **v1 核心版本**。  
> **核心原则**：
> 1. **第一性原理 & 非玩具底线**：严格修复底层 `calibrated` 物理模型的两处退化点（冷机/自然冷源与设定点脱钩、机柜温升恒卡 2°C），对接真实 IT/冷却热力学与连续储能，使用精确 LP 与经过有限差分验证的 KKT 影子价格，对齐 `研究思路/分层调度参考文献/` 的顶刊规范；
> 2. **克制边界（不提前堆补丁）**：v1 仅保留核心闭环，**明确暂不加入** SLA 动作掩码、PID-Lagrangian CMDP、FiLM 多目标条件化、Attention/GNN 编码器、外部预测误差模型或上层储能储备头——先跑通 v1 拿真实诊断数据，再对症升级；
> 3. **零破坏兼容 & 零新依赖**：保持 `tests/test_platform_fixes.py` 与 `tests/test_env_setup.py` **100% PASSED**；直接使用仓库已有依赖（`numpy`、`scipy.optimize.linprog(method="highs")`、`torch`、`pytest`），不引入 `cvxpy` 等未安装包。
> 4. **分阶段门控交付（配合“大脑分析 + Codex 执行”工作流）**：本规格拆分为 **Phase A（Step 1–3：底层物理 + 下层凸优化 MPC + 影子价格 + MPC-only 验证）** 与 **Phase B（Step 4–5：上层多任务 PPO + 5 组闭环对比）**，每个 Phase 完成后必须按末尾模板生成结构化回执报告，待复核通过后再推进下一 Phase。

---

## 一、主实验锁定配置

严格对齐 [configs/env/sim_config_paper.yaml](../configs/env/sim_config_paper.yaml)：

| 参数 | 锁定值 | 说明 |
| :--- | :--- | :--- |
| `capacity_scale` | `1.0` | 5 个异构机房完整规模（1000 / 600 / 300 / 700 / 300 GPU；实测额定 IT 功率 `509–802 kW`） |
| `workload_scale` | `5` | **5× 高负载主实验**（可控能耗约 46%） |
| `task_scale` | `5` | 保持平台主配置一致 |
| `sla_multiplier` | `4.0` | **时空可推迟主实验设定**（允许真实跨时段 `Defer`） |
| `physics_mode` | `"calibrated"` | 已校准物理模型（含 P5 真实湿球温度与 2024 闰年对齐） |
| `cloud_provider` | `"aws"` | 跨区传输成本与时延矩阵 |
| `shuffle_datacenters` | `false` | 动作槽位与机房实体一一固定对应 |
| `timestep_minutes` | `15` | 仿真步长 $\Delta t = 0.25\text{ h}$ |
| 基准仿真窗口 | 7 天（672 步） | `2023-08-01 05:00 UTC` 起 7 天，固定 `seed=123` |

*(注：先确认运行 `SustainCluster` 所需的 Python 解释器路径——含 `gymnasium`、`scipy`、`torch`、`pytest`，在回执中注明所用 Python 路径。)*

---

## 二、参考文献范式映射

1. **Safari (*ACM TCPS 2024*, Wang et al.)**：
   - 采用一阶能量守恒 RC 区域热力学动力学（Eq. 1），刻画真实热惯性与预冷能力；
   - 温度权衡遵循 Fig. 3 物理规律（低温/轻载偏低温省 IT 风扇电，高温/重载偏高温省冷机电）；
   - 热安全统计覆盖**训练期 + 测试期**累计违约次数及超温幅度分位数（Q1/Q2/Q3 °C）。
2. **EPFL (*Applied Energy*, Liu et al.)**：
   - 基于真实物理模型构建**分段线性凸代理**（严禁手编系数），报告代理拟合 MAE；
   - 电池退化成本按全生命周期折算 $\pi_{\text{bess}} = 0.025\ \text{USD/kWh}$，在纯 LP 中自然抑制无效充放与同刻充放退化；
   - 目标函数按统一美元量纲整合电费与碳成本（`碳排 × 碳价`）。
3. **AMI HRL-MPC (*Energies 2026*) & Imperial RL-MPC (*arXiv:2502.13714*)**：
   - 功率平衡、购电非负、电池 SoC 与功率边界为**绝对硬约束**；热安全约束带极大惩罚应急松弛 $s_{\text{th}} \ge 0$（$w_{\text{th}} \gg c_{\text{eff}}$），兼顾 0% 热违约与永不 Infeasible。
4. **Shadow-Price DRL (*IEEE TSG 2022*, Qian et al.) & D3T (*IEEE TPDS 2026*, Ran et al.)**：
   - 从求解器直接提取 KKT 对偶乘子合成边际算力影子价格 $\pi_{j,t}$ 回传上层，并以 `MPC-only` / `w/o Shadow Price` / `Full` 清晰拆解各层增益。

---

## 三、完整算法数学与工程规格

### 模块 1：底层物理第一性原理补齐（向后兼容）

#### 1.1 修复 `calibrated_hvac_power_w` 的空调设定点权衡
- **文件**：[envs/sustaindc/datacenter_model.py](../envs/sustaindc/datacenter_model.py) 与 [envs/sustaindc/dc_gym.py](../envs/sustaindc/dc_gym.py)
- **背景**：实测原 `calibrated_hvac_power_w` 未接入 `crac_setpoint_c`，导致升高 `T_set` 只增加服务器风扇/漏电功耗、不省冷机电，最优设定点退化为恒等于 `18°C`。
- **规范修改**：
  1. 给 `calibrated_hvac_power_w` 增加可选参数 `crac_setpoint_c: float = 22.0`：
     - **自然冷源（Economizer）阈值随设定点平移**：
       $$\text{econ\_high} = T_{\text{set}},\quad \text{econ\_low} = T_{\text{set}} - 12.0,\quad \text{econ\_frac} = \text{clip}\left(\frac{\text{econ\_high} - T_{\text{amb}}}{12.0},\; 0.0,\; 1.0\right)$$
     - **冷水机蒸发温度随设定点联动**：
       $$T_{\text{evap}} = \text{clip}\big(7.0 + 0.8 \cdot (T_{\text{set}} - 22.0),\; 4.0,\; 14.0\big),\quad \Delta T_{\text{lift}} = \max(6.0,\; T_{\text{cond}} - T_{\text{evap}})$$
  2. **兼容保证**：当 `crac_setpoint_c == 22.0` 时，`econ_high = 22.0`、$T_{\text{evap}} = 7.0^\circ\text{C}$，与原校准公式**100% 数值一致**，不破坏任何既有测试！
  3. 在 `dc_gym.py#L219-L224` 传入 `crac_setpoint_c=self.raw_curr_stpt`。

#### 1.2 一阶 RC 机房热容动力学（启用 MPC 模式时激活）
- **背景**：原 `datacenter_model.py` 中机柜 `delta_t` 因风量系数过大长期被下限 `2.0°C` 截断（负载 10%→90% 回风仅涨 `0.5°C`），且无跨步热惯性。
- **规范建模（能量守恒一阶 RC 模型，Safari Eq. 1）**：
  - 在 `SustainDC`（当 `use_mpc_control=True` 时）维护机房区域温度状态 $T_{z, j, t}$（初始值 $T_{z, j, 0} = 22.0^\circ\text{C}$）：
    $$T_{z, j, t+1} = \alpha_{\text{th}} T_{z, j, t} + (1 - \alpha_{\text{th}}) \left( T_{\text{set}, j, t} + \Delta T_{\text{app}} + \gamma_{\text{th}} \cdot \frac{P_{\text{IT}, j, t}}{P_{\text{IT,rated}, j}} \right)$$
  - 物理标定参数（统一清晰、可配置）：
    - 热惯性系数 $\alpha_{\text{th}} = 0.60$（对应时间常数 $\tau_{\text{th}} \approx 30\text{ min}$，2 个 15 min 步长趋近热平衡，与 D3T / Safari 物理尺度一致）；
    - 送风趋近温差 $\Delta T_{\text{app}} = 2.0^\circ\text{C}$；
    - 满载温升系数 $\gamma_{\text{th}} = 6.0^\circ\text{C}$（满载稳态 $T_z = T_{\text{set}} + 8.0^\circ\text{C}$：当 $T_{\text{set}} = 18^\circ\text{C}$ 时满载稳态 $26.0^\circ\text{C} < 27^\circ\text{C}$ 始终物理可行；当 $T_{\text{set}} = 24^\circ\text{C}$ 且高载时稳态 $30.0^\circ\text{C} > 27^\circ\text{C}$，必然触发热安全红线与预冷权衡！）；
    - 设定点可行域：$T_{\text{set}} \in [18.0,\; 26.5]^\circ\text{C}$；热安全红线：$T_{\max} = 27.0^\circ\text{C}$；MPC 内部收紧裕度 $\delta = 0.5^\circ\text{C}$（即约束 $T_{z,\tau} \le 26.5^\circ\text{C}$）。
  - *关键优势*：该动力学在 $(T_z, T_{\text{set}}, P_{\text{IT}})$ 上**严格线性**（进入 LP 零建模误差），既产生真实的**预冷（热储能）与锂电池协同**，又使 $\frac{\partial T_z}{\partial P_{\text{IT}}} > 0$ 在 5× 高负载下真实触发热对偶乘子 $\mu^{\text{th}} > 0$！

#### 1.3 连续储能电池（BESS）物理模型
- **新建文件**：`envs/sustaindc/continuous_battery.py`，在 [envs/sustaindc/sustaindc_env.py](../envs/sustaindc/sustaindc_env.py) 中通过 `use_mpc_control: bool = False`（默认 `False`）接入。
- **各机房等比标定**：
  - $E_{\text{cap}, j} = 2.0 \times P_{\text{IT,rated}, j}\ (\text{kWh})$（约 `1018–1605 kWh/站`）；
  - $P_{\text{bat,max}, j} = 0.5 \times E_{\text{cap}, j}\ (\text{kW})$（0.5C）；
  - $\eta_c = \eta_d = 0.95$，$\text{SoC} \in [0.10,\; 0.90]$，$\text{SoC}_0 = 0.50$，$\pi_{\text{bess}} = 0.025\ \text{USD/kWh}$；
  - 演化与真实净购电账本：
    $$E_{j, t+1} = E_{j, t} + \left(\eta_c P_{\text{chg}, j, t} - \frac{1}{\eta_d} P_{\text{dis}, j, t}\right)\Delta t,\qquad P_{\text{grid}, j, t} = \max\left(0,\; P_{\text{IT}, j, t} + P_{\text{HVAC}, j, t} + P_{\text{chg}, j, t} - P_{\text{dis}, j, t}\right)$$
    $$\text{Cost}_{j,t} = P_{\text{grid}, j, t}\Delta t \cdot p_{j,t} + \pi_{\text{bess}}(P_{\text{chg}, j, t} + P_{\text{dis}, j, t})\Delta t,\qquad \text{CO}_{2, j, t} = P_{\text{grid}, j, t}\Delta t \cdot \text{CI}_{j,t}$$

---

### 模块 2：下层单机房轻量凸优化 MPC + KKT 影子价格

- **新建文件**：`algorithms/lower_convex_mpc.py`
- **求解器**：`scipy.optimize.linprog(..., method="highs")`（每机房 `< 1–2 ms`）。

#### 2.1 预测窗与 5 锚点真实物理分段线性代理
- 滚动窗口 $H = 16$ 步（4 小时）；v1 直接从 `price_manager` / `ci_manager` / `weather_manager` 读取未来 $H$ 步电价、碳强与干湿球温度轨迹。
- 未来 IT 负荷 $\hat{P}_{\text{IT}, j, \tau}$：$\tau = t$ 取本步落盘真实负荷；$\tau > t$ 由机房当前 `running_tasks` 按各自剩余时间衰减得到的确定性在跑负荷，平滑融合机房近期指数移动平均基线负载。
- **5 锚点凸组合代理**：对窗口内每步 $\tau$，在 $T_{\text{grid}} = \{18.0, 20.0, 22.0, 24.0, 26.5\}^\circ\text{C}$ 上直接调用 `dc_gym` 真实无状态功耗计算（不修改环境内部状态！），得到 $(P_{\text{tot}}(\tau, k), P_{\text{IT}}(\tau, k))$，用单纯形权重 $\theta_{\tau, k} \ge 0,\; \sum_{k=1}^5 \theta_{\tau, k} = 1$ 线性表达：
  $$T_{\text{set}, \tau} = \sum_{k=1}^5 \theta_{\tau, k} T_k,\qquad P_{\text{dc}, \tau} = \sum_{k=1}^5 \theta_{\tau, k} P_{\text{tot}}(\tau, k)$$
  *(优化速度提示：先检验每步调用 5×16 次 Python 函数的耗时；若纯 Python 采样超过 1 ms，可把 `compute_datacenter_IT_load_outlet_temp` + `calibrated_hvac_power_w` 的纯数值计算向量化为 numpy 批量求值，确保 5 机房总耗时 `< 10 ms/step`！)*

#### 2.2 标准 LP 数学模型（统一 USD 量纲）
- 综合电碳价（主实验锁定碳-经济 1:1 均衡碳价 $\alpha_{\text{carb}} = 0.30\ \text{USD/kgCO}_2$，即 `$300/tCO2`；底层默认参数保持 `0.10` 以兼容 Phase A 单测）：$c_{\text{eff}, j, \tau} = \hat{p}_{j,\tau} + \alpha_{\text{carb}}\hat{\text{CI}}_{j,\tau}$。
- **目标函数**：
  $$\min \; \sum_{\tau=t}^{t+H-1}\Big[ c_{\text{eff}, j, \tau} P_{\text{grid}, \tau}\Delta t + \pi_{\text{bess}}(P_{\text{chg}, \tau} + P_{\text{dis}, \tau})\Delta t + w_{\text{th}} s_{\text{th}, \tau} \Big] - \bar{c}_{\text{term}, j} E_{t+H}$$
  其中 $w_{\text{th}} = 1000.0\ \text{USD/}^\circ\text{C}$，$\bar{c}_{\text{term}, j} = \frac{1}{H}\sum_{\tau=t}^{t+H-1} c_{\text{eff}, j, \tau}\cdot \eta_d$。
- **约束条件**：
  1. **功率平衡**（对偶 $\lambda_\tau^{\text{pwr}} \ge 0$）：$P_{\text{dc}, \tau} + P_{\text{chg}, \tau} - P_{\text{dis}, \tau} - P_{\text{grid}, \tau} \le 0$
  2. **一阶 RC 热力学演化**：$T_{z, \tau+1} - \alpha_{\text{th}} T_{z, \tau} - (1-\alpha_{\text{th}}) T_{\text{set}, \tau} = (1-\alpha_{\text{th}})\big(\Delta T_{\text{app}} + \gamma_{\text{th}}\frac{\hat{P}_{\text{IT}, \tau}}{P_{\text{IT,rated}}}\big)$
  3. **热安全硬约束（带应急松弛）**（对偶 $\mu_{\tau+1}^{\text{th}} \ge 0$）：$T_{z, \tau+1} - s_{\text{th}, \tau} \le 27.0 - 0.5$
  4. **电池动力学与边界**：$E_{\tau+1} - E_\tau - (\eta_c P_{\text{chg}, \tau} - \frac{1}{\eta_d} P_{\text{dis}, \tau})\Delta t = 0$，$E_{\min} \le E_\tau \le E_{\max}$，$0 \le P_{\text{chg}}, P_{\text{dis}} \le P_{\text{bat,max}}$，$P_{\text{grid}}, s_{\text{th}} \ge 0$。
  5. **单纯形约束**：$\sum_{k=1}^5 \theta_{\tau, k} = 1,\; \theta_{\tau, k} \ge 0$。

#### 2.3 KKT 影子价格提取与数值验证
- 从 HiGHS `res.ineqlin.marginals` 读取当前步非负对偶乘子：
  $$\lambda_{j,t}^{\text{pwr}} = -\text{marginal}_{\text{pwr}, \tau=t} / \Delta t \ge 0,\qquad \mu_{j,t}^{\text{th}} = -\text{marginal}_{\text{th}, \tau=t} \ge 0$$
  *(注：对于等式热动力学约束，若热红线在 $\tau=t+1$ 或后续步激活，应通过热动力学等式约束的对偶变量 $-\text{marginal}_{\text{eq,th}, \tau=t}$ 自动涵盖对未来整条热轨迹的累积边际影响！这样不仅捕捉单步超温，连“此刻多接负荷导致未来 2 步被迫提前强冷”的跨步热影子价格都自动精确捕获！)*
- 合成边际算力影子价格（`USD/kWh_IT`）：
  $$\pi_{j,t} = \lambda_{j,t}^{\text{pwr}} \cdot \text{mPUE}_{j,t} + \frac{\nu_{j,t}^{\text{th}} \cdot (1-\alpha_{\text{th}}) \gamma_{\text{th}}}{P_{\text{IT,rated}, j} \cdot \Delta t}$$
  其中 $\text{mPUE}_{j,t} = \frac{\Delta P_{\text{tot}}}{\Delta P_{\text{IT}}}$ 由真实物理模型微小扰动计算，$\nu_{j,t}^{\text{th}} \ge 0$ 为当步热平衡等式约束对应的非负敏感度（即 $\frac{\partial J_j^*}{\partial b_{\text{th}, t}}$）。
- **强制单测**：直接扰动当前步输入 $P_{\text{IT}, j, t} \to P_{\text{IT}, j, t} + \epsilon$ 重解一次 LP，校验有限差分 $\frac{J^*(P_{\text{IT}}+\epsilon) - J^*(P_{\text{IT}})}{\epsilon \Delta t}$ 与解析公式 $\pi_{j,t}$ 的相对误差 `< 5%`！

---

### 模块 3：上层多任务 PPO + 跨层闭环（克制边界）

- **新建文件**：`envs/hierarchical_cluster_env.py`、`algorithms/hrl_mpc_ppo.py`、`scripts/train_hrl_mpc.py`、`scripts/eval_hrl_mpc.py`。
- **网络与动作**：
  - 共享两层 MLP Actor（`[128, 128]`）+ 步级 Critic（`[128, 128]`）；
  - 状态严格归一化：时间（4 维）+ 单任务特征（来源机房 5 维 one-hot + 资源/时长/Slack/带宽共 10 维）+ 5 机房状态（每机房 11 维：4 维算力与排队 + 4 维电价/碳排与 4h 趋势 + **3 维下层反馈：归一化 $\pi_{j,t}$、$\text{SoC}_{j,t}$、热裕度 $(27.0 - T_{z,j,t})/10.0$**）；
  - `use_shadow_price=False` 消融时将这 3 维下层反馈置零；
  - 步内按 `time_to_deadline` 顺序依次调度 $k_t$ 个任务，每分一个任务做 3 行虚拟余量扣减；
  - 步级联合对数概率均值 $\bar{\ell}_t = \frac{1}{\max(k_t, 1)}\sum_{i=1}^{k_t}\log \pi_\theta(a_{t,i})$，配步级标量奖励（统一 USD 缩放到 `[-2, 0]`）：
    $$r_t = -\frac{1}{S_0}\Big(\text{Cost}_{\text{elec}, t} + \text{Cost}_{\text{bess\_deg}, t} + \text{Cost}_{\text{tx}, t} + \alpha_{\text{carb}}(\text{CO}_{2,\text{dc},t} + \text{CO}_{2,\text{tx},t}) + \beta_{\text{sla}} N_{\text{sla\_viol}, t}\Big)$$
    （默认 $\beta_{\text{sla}} = 10.0\ \text{USD/task}$，不提前加 Action Mask 与 Lagrangian CMDP）。

---

## 四、分阶段执行门控（Phase A → 复核 → Phase B）

### Phase A（Step 1–3：底层物理 + 下层 MPC + 影子价格 + MPC-only 验证）
1. **Step 1**：补齐 `calibrated_hvac_power_w` 的 `crac_setpoint_c` 联动、一阶 RC 热容动力学与 `continuous_battery.py`，通过全部旧回归测试 `pytest tests/test_platform_fixes.py tests/test_env_setup.py`。
2. **Step 2**：实现 `algorithms/lower_convex_mpc.py` 与 `tests/test_hrl_mpc.py`，验证：
   - 分段线性代理相对真实物理功耗 MAE `< 1%`；
   - **U 型物理权衡验证**：低温/轻载最优 $T_{\text{set}}^*$ 偏低（~18°C），高温/重载最优 $T_{\text{set}}^*$ 上浮；
   - **有限差分影子价格单测**：相对误差 `< 5%`（包含常规工况与触碰 27°C 热红线工况）；
   - 单步 5 机房求解平均耗时 `< 15 ms`；电池无同刻充放且 SoC 严守 `[0.1, 0.9]`。
3. **Step 3**：在锁定主配置（`5× + SLA=4.0 + calibrated + 2023-08-01 7d`）下运行 `MPC-only`（上层 `lowest_carbon_reserved`）对比 `RBC + 固定 22°C 无电池`，输出 `experiment_reports/v1_mpc_only_check.csv`，**停下并写出 `研究思路/codex_handoff/REPORT_PHASE_A.md` 供大脑复核！**

### Phase B（待 Phase A 复核通过后启动：Step 4–5）
4. **Step 4**：实现 `envs/hierarchical_cluster_env.py`、`algorithms/hrl_mpc_ppo.py`、`scripts/train_hrl_mpc.py`、`scripts/eval_hrl_mpc.py`，先跑 10 episodes 冒烟检查，再跑正式原型训练（记录曲线与 checkpoint）。
5. **Step 5**：输出 5 组完整对比（`Local Only`、`LC Step-Res`、`MPC-only`、`HRL-MPC w/o Shadow Price`、`HRL-MPC Full v1`）至 `experiment_reports/v1_hrl_mpc_results.csv`，并按回执模板写出 `研究思路/codex_handoff/REPORT_PHASE_B.md`。

---

## 五、Codex 标准化回执报告模板（每次交付必须严格遵守）

每次完成一个 Phase，请 Codex 在 `研究思路/codex_handoff/REPORT_PHASE_<A|B>.md` 输出以下固定 5 节（便于主控分析）：
1. **环境与改动清单**：所用 Python 路径、新增/修改文件列表及每文件核心职责；
2. **测试与数值校验结果**：原回归测试结果 + 新增单测精确数值（代理 MAE%、影子价格有限差分误差%、单步求解 ms、U 型最优设定点实测值）；
3. **核心实验结果表**：完整贴出 CSV 指标汇总（总综合成本、电费、电池折旧、传输费、总碳排、总能耗、平均 PUE、耗水、热违约次数/最大温度 °C、SLA 违约率及根因拆解、平均单步耗时 ms）；
4. **异常与边界观察**：实测中暴露出的任何反直觉现象（如温度是否触碰过 27°C、电池充放频次、PPO 收敛曲线形态、SLA 违约主要死在推迟还是传输/排队）；
5. **待决策问题**：列出 1–3 个需要大脑裁决的参数或下一轮演进问题。
