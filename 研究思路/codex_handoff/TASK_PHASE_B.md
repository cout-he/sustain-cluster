# Codex 当前执行任务单：Phase B（Step 4–5，上层多任务 PPO 与 5 组闭环对比）

> **主规格依据**：`研究思路/HRL_MPC_v1算法规格与Codex执行指令.md`（Phase A 已通过验收）  
> **本轮范围**：完成 **Step 4–5**（上层多任务 PPO + 跨层影子价格闭环 + 5 组统一碳价对比），交付结构化回执 `研究思路/codex_handoff/REPORT_PHASE_B.md`。  
> **运行环境**：继续沿用 Phase A 验证通过的 `E:/anaconda/python.exe` + `.conda-env/Lib/site-packages` 环境；原有全部 20 项 pytest 必须继续保持 PASSED。

---

## 一、本轮唯一的参数对齐与 Phase A 遗留拍板（仅 4 项轻量接入）

1. **主实验碳价锁定为 `alpha_carb = 0.30 USD/kgCO₂`（`$300/tCO₂`，碳-经济 1:1 均衡）**：
   - 在 `envs/sustaindc/sustaindc_env.py` 与 `simulation/cluster_manager.py` 中透传可选参数 `mpc_carbon_price: float = 0.10`（默认值保持 `0.10` 确保 Phase A 全部单测 100% 兼容）；
   - **Phase B 全部 5 组对比实验（含重跑 `MPC-only`）以及上层 PPO 奖励与下层 MPC 统一使用 `carbon_price = 0.30 USD/kgCO₂`**；
   - 不改动 `configs/env/reward_config.yaml` 等原有配置文件。
2. **热安全收紧裕度**：保持 Phase A 验证通过的 `0.5°C`（`27.0 - 0.5 = 26.5°C`）不变。
3. **首末 SoC 公平校准列**：评估汇总 CSV 新增 `SoC_Adjusted_Cost_USD` 列（将期末相对期初的电池能量差按 7 天全集群平均电碳价折算补回总成本），防止储能透支争议。
4. **防“无限推迟赖账”的公平 SLA 记账**：
   - 步内奖励与评估中，每个任务最多只记一次 SLA 违约（可用标志位防重复计罚）：
     - 若任务完工时 `not task.sla_met` 且未计罚 $\to$ 记入违约；
     - 若任务在 `current_time > task.sla_deadline` 被强制派发回源机房且未计罚 $\to$ 当步立刻记入违约（缩短信用分配滞后）；
     - **窗口结束（`done=True`）时**，扫描全部仍未完工的任务（`deferred_tasks`、`in_transit_tasks`、`pending_tasks`、`running_tasks`），凡是已超过 `sla_deadline`（或在跑任务的 `finish_time > sla_deadline`）且未计罚的，一并计入终步 SLA 惩罚与新增列 `SLA_End_Overdue_Unfinished_Count`，并同时报告 `SLA_Violation_All_Pct`（完工违约 + 期末超期未完工，分母为全部已到达任务数）和 `SLA_Violation_Finished_Pct`。

---

## 二、Step 4：上层多任务 PPO 与分层环境实现规范

### 2.1 分层环境 `envs/hierarchical_cluster_env.py`
基于 `DatacenterClusterManager` 封装干净的步级交互环境（直接复用 `route_task()` / `deliver_arrived_tasks()` 保持与 RBC 100% 相同的到达、传输与队列物理语义），支持开关：
- `use_lower_mpc: bool = True`
- `use_shadow_price: bool = True`（`False` 时将下层回传的 3 维物理耦合特征严格置零，供消融实验）
- `carbon_price_usd_per_kg: float = 0.30`
- `sla_penalty_usd: float = 10.0`
- `disable_defer_action: bool = False`（允许 `0 = Defer`, `1..5 = DC1..DC5`）

**特征构造（全部显式归一化，杜绝量级失衡）**：
- **时间特征（4 维）**：`sin/cos(hour)`、`sin/cos(day_of_year)`；
- **单任务特征（10 维）**：
  - `origin_dc` 5 维 one-hot；
  - `cores_req / 500.0`、`gpu_req / 100.0`、`duration / 360.0`、`clip((deadline - now - duration) / max(duration, 15.0), -1.0, 5.0)`、`clip(bandwidth_gb / 20.0, 0.0, 5.0)`；
- **每个机房 $j \in \{1,\dots,5\}$ 状态特征（13 维 × 5 = 65 维）**：
  - 算力与排队（4 维，**步内随虚拟预扣实时更新**）：`virt_avail_cpu_ratio`、`virt_avail_gpu_ratio`、`virt_avail_mem_ratio`、`clip(virt_pending_gpu_ratio, 0.0, 3.0)`；
  - 针对当前任务的跨区传输代价（2 维，直接查平台 `transmission_matrix` 与 `get_transmission_delay`）：`clip(tx_cost_est_usd / 1.0, 0.0, 5.0)`、`clip(tx_delay_s / 900.0, 0.0, 3.0)`；
  - 电价/碳强与 4h 趋势（4 维）：`price_usd_per_kwh / 0.20`、`ci_kg_per_kwh / 0.50`、`(future_4h_mean_price - price) / 0.20`、`(future_4h_mean_ci - ci) / 0.50`；
  - **下层物理耦合反馈（3 维，`use_shadow_price=False` 时置零）**：
    1. `clip(last_shadow_price_usd_per_kwh_it / 0.50, 0.0, 5.0)`（初始步取当前电碳价×1.25）
    2. `last_battery_soc`（`[0, 1]`）
    3. `clip((27.0 - last_zone_temp_c) / 10.0, -1.0, 1.5)`（热安全裕度）
- **Actor 单任务输入维度**：`4 + 10 + 65 = 79` 维；输出 `6` 维 logits（`0=Defer`, `1..5=DC1..DC5`）。
- **Critic 步级输入维度**：`[时间 (4) + 批任务汇总 (6: log1p(k_t)/5, sum_cpu/5000, sum_gpu/500, mean_dur/360, min_slack_ratio, sum_bw/200) + 5 机房步初静态特征 (每站 11 维不含当前任务 TX，共 55 维)]` = `65` 维固定输入。

**统一物理步级奖励（USD 同量纲，固定常数缩放）**：
$$r_t = -\frac{1}{S_0}\Big(\text{Cost}_{\text{elec}, t} + \text{Cost}_{\text{bess\_deg}, t} + \text{Cost}_{\text{tx}, t} + 0.30 \cdot (\text{CO}_{2,\text{dc},t} + \text{CO}_{2,\text{tx},t}) + 10.0 \cdot N_{\text{sla\_viol}, t}\Big)$$
其中固定缩放常数 $S_0 = 80.0$（与 5× 负载每步约 `$60–$90` 综合成本匹配，使单步奖励稳定落在 `[-2, 0]` 附近；严禁使用漂移的 running reward normalization）。

### 2.2 高效、数值稳定的多任务 PPO `algorithms/hrl_mpc_ppo.py`
**关键性能与数值设计（避免 CPU 慢和 ratio 爆炸）**：
1. **网络**：共享 Actor MLP `[79 -> 128 -> 128 -> 6]`（Tanh + 正交初始化，末层 `gain=0.01`），步级 Critic MLP `[65 -> 128 -> 128 -> 1]`（Tanh + 正交初始化）；
2. **Rollout（步内顺序虚拟预扣）**：
   - 步内将 `current_tasks` 按 `time_to_deadline` 升序排列（已超过 `sla_deadline` 的任务按平台既有规则直接强制派回源机房，不参与动作采样）；
   - 其余任务在 `torch.no_grad()`（且建议设置 `torch.set_num_threads(1)` 避免小张量多线程调度开销）下逐个采样并执行 3 行虚拟余量扣减；
   - 将每个决策任务的 `(task_obs, action, old_logp, step_idx)` 缓存在扁平数组里；
3. **向量化 PPO 更新（极快且梯度数值稳定）**：
   - 使用 GAE（$\gamma = 0.99, \lambda_{\text{GAE}} = 0.95$）在 `672` 步轨迹上算步级优势 $\hat{A}_t$ 与回报 $\hat{R}_t$，对 $\hat{A}_t$ 做批内标准化；
   - **严禁直接对 140 个任务求和后取 $\exp(\sum \Delta \log\pi)$（会导致 ratio 瞬间爆炸截断）**！采用**逐任务裁剪代理损失按步内任务数 $1/k_t$ 归一化**：
     $$\mathcal{L}_{\text{clip}}(\theta) = \frac{1}{|T_{\text{act}}|} \sum_{t \in T_{\text{act}}} \frac{1}{k_t} \sum_{i=1}^{k_t} \min\Big(\rho_{t,i}(\theta)\hat{A}_t,\; \text{clip}(\rho_{t,i}(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\Big)$$
     其中 $\rho_{t,i}(\theta) = \exp(\log\pi_\theta(a_{t,i}\mid s_{t,i}) - \log\pi_{\text{old}}(a_{t,i}\mid s_{t,i}))$，熵正则同样按步内任务均值计算；
   - 整个 672 步的 9 万条任务样本按步打包做**向量化 mini-batch 前向与反向传播**（例如每次更新 4 epochs、mini-batch = 168 步、`lr = 3e-4` 线性衰减、`clip_eps = 0.2`、`ent_coef = 0.01`、`vf_coef = 0.5`、`max_grad_norm = 0.5`）。

---

## 三、本轮硬性禁止事项（严格守住 v1 克制边界）
- **禁止提前加入**：SLA 动作掩码（Action Mask）、PID-Lagrangian / Safe-RL CMDP、FiLM 多目标偏好网络、Attention / GNN 编码器、外部因果预测器、上层控下层电池储备头；
- **禁止修改** `configs/env/*.yaml` 及已有 Phase A 物理模型参数；
- 评估时 PPO 必须使用**确定性 `argmax`**（训练时按 Categorical 采样，记录每轮训练回报、成本、碳排、SLA、热违约曲线至 CSV，并按确定性评估的综合成本保存 `best_checkpoint.pt`）。

---

## 四、Step 4–5 验收与交付清单

1. **新增单测（追加至 `tests/test_hrl_mpc.py`）**：
   - 验证 `HierarchicalClusterEnv` 步内虚拟预扣、`use_shadow_price=False` 严格置零、终步未完工超期 SLA 统计无漏算无重复计罚；
   - 验证 `hrl_mpc_ppo.py` 单步/短轨迹前向、逐任务归一化 PPO-Clip 更新无 NaN、且 1 次 672 步更新耗时可控；
   - 运行全部旧测试 + 新测试必须 **100% PASSED**。
2. **冒烟与正式原型训练（`scripts/train_hrl_mpc.py` + `scripts/eval_hrl_mpc.py`）**：
   - 先跑 3 episodes 冒烟验证无异常；
   - 正式训练两组模型（统一 `seed=123`，建议每组 `40–60` episodes，如 40 episodes 已清晰收敛或时间接近上限可记录收敛曲线并保存最优模型，训练曲线保存至 `experiment_reports/v1_ppo_train_curve_full.csv` 与 `experiment_reports/v1_ppo_train_curve_no_sp.csv`）：
     - `HRL-MPC w/o Shadow Price`（`use_lower_mpc=True, use_shadow_price=False`）
     - `HRL-MPC Full (v1)`（`use_lower_mpc=True, use_shadow_price=True`）
3. **统一 5 组核心对比评估（`carbon_price = 0.30 USD/kgCO₂`）**：
   在统一主配置（`capacity_scale=1.0`, `workload_scale=5`, `sla_multiplier=4.0`, `physics_mode="calibrated"`, `2023-08-01 05:00 UTC` 7 天, `seed=123`）下输出完整对比 CSV `experiment_reports/v1_hrl_mpc_results.csv`：
   1. `RBC (Local Only)` + 固定 22°C 无电池
   2. `RBC (LC Step-Res)` + 固定 22°C 无电池
   3. `MPC-only`：`RBC (LC Step-Res)` + 下层凸优化 MPC（`carbon_price=0.30`）
   4. `HRL-MPC w/o Shadow Price`（确定性评估）
   5. `HRL-MPC Full (v1)`（确定性评估）
4. **结构化回执**：按主规格第五节 5 段模板写入 `研究思路/codex_handoff/REPORT_PHASE_B.md`，重点汇报：
   - 5 组完整成本/碳排/传输费/PUE/热安全（含训练期 + 测试期违约次数）/SLA 违约率与根因拆解（纯传输、纯排队、显式 Defer 超时、期末超期未完工）/SoC 校准成本/单步耗时；
   - 训练收敛过程（初始 vs. 末期/最优 episode 的成本、碳排、Defer 次数、SLA 变化）；
   - 暴露出的真实短板（例如 v1 软惩罚下 SLA 是否偏高、影子价格增益幅度、收敛是否充分），供大脑决策 v2 升级方向。
