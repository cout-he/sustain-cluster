# Codex 当前执行任务单：Phase A（Step 1–3）

> **主规格依据**：`研究思路/HRL_MPC_v1算法规格与Codex执行指令.md`  
> **本轮范围**：**仅执行 Phase A（Step 1–3）**，完成并输出回执后立刻暂停，**不要提前编写 Phase B（Step 4–5）的上层 PPO 代码**！

---

## 本轮必须完成的 3 件事

1. **Step 1（底层物理接口与连续储能）**：
   - 在 `envs/sustaindc/datacenter_model.py` 与 `envs/sustaindc/dc_gym.py` 中，按主规格 3.1.1 节给 `calibrated_hvac_power_w` 增加 `crac_setpoint_c: float = 22.0`（自然冷源区间 + 冷水机蒸发温度双联动），确保 `crac_setpoint_c=22.0` 时与原模型数值 100% 一致；
   - 按主规格 3.1.2 节在 `SustainDC`（仅当 `use_mpc_control=True`）引入一阶 RC 区域热容动力学 $T_{z,j,t+1}$；
   - 按主规格 3.1.3 节新建 `envs/sustaindc/continuous_battery.py` 并在 `SustainDC` 中通过 `use_mpc_control: bool = False` 开关接入连续电池与净购电账本。
   - **必过检查**：运行 `pytest tests/test_platform_fixes.py tests/test_env_setup.py` 必须 100% PASSED。

2. **Step 2（下层轻量凸优化 MPC + KKT 影子价格）**：
   - 按主规格 3.2 节新建 `algorithms/lower_convex_mpc.py`，使用仓库已安装的 `scipy.optimize.linprog(method="highs")` 实现 5 锚点真实物理分段线性代理 LP、一阶 RC 热力学硬约束（$T_z \le 27.0 - 0.5^\circ\text{C}$ + 大惩罚应急松弛 $s_{\text{th}}$）、连续电池动力学与终端残值、以及包络定理 KKT 影子价格 $\pi_{j,t}$ 提取。
   - **必过检查**：新建并运行 `pytest tests/test_hrl_mpc.py`，全部通过并记录精确数值：
     - 分段线性代理相对真实 `dc_gym` 总功耗的 MAE `< 1%`；
     - U 型物理权衡：低温/轻载下最优 $T_{\text{set}}^* \approx 18^\circ\text{C}$，高温/重载下最优 $T_{\text{set}}^*$ 明显上浮；
     - 影子价格有限差分验证 $\frac{J^*(P_{\text{IT}}+\epsilon) - J^*(P_{\text{IT}})}{\epsilon \Delta t}$ vs. $\pi_{j,t}$ 相对误差 `< 5%`（覆盖未触碰热红线与触碰 27°C 热红线两种工况）；
     - 5 机房单步平均求解耗时 `< 15 ms`；电池无同刻充放、SoC 严守 `[0.10, 0.90]`。

3. **Step 3（`MPC-only` 独立闭环基准验证）**：
   - 在锁定主配置（`capacity_scale=1.0`, `workload_scale=5`, `sla_multiplier=4.0`, `physics_mode="calibrated"`, `2023-08-01 05:00 UTC` 起 7 天, `seed=123`）下，固定上层为 `lowest_carbon_reserved`，跑通对比：
     1. `RBC (Local Only)` + 固定 22°C 无电池
     2. `RBC (LC Step-Res)` + 固定 22°C 无电池
     3. `MPC-only`：`RBC (LC Step-Res)` + 下层凸优化 MPC（HVAC + 连续电池）
   - 将对比表保存至 `experiment_reports/v1_mpc_only_check.csv`。

---

## 本轮硬性禁止事项
- 禁止修改 `configs/env/datacenters.yaml`、`configs/env/sim_config.yaml` 和 `configs/env/sim_config_paper.yaml` 的默认参数；
- 禁止安装 `cvxpy` 或其他外部新依赖；
- 禁止提前实现 Step 4–5（PPO / Action Mask / Lagrangian / Attention）。

---

## 交付输出要求
完成后，严格按照主规格第五节的 5 段式模板，将完整结果写入：
`研究思路/codex_handoff/REPORT_PHASE_A.md`
并在终端回复中简要汇报关键通过情况即可。
