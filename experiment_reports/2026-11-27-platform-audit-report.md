# SustainCluster 代码库全面排查报告（面向科研与算法创新）

> 分支：`平台修复开发11.27-Friday`（基于 `main` 提交 `8592668`）  
> 目的：在开始设计新算法与论文实验之前，系统梳理现有平台中会影响**物理真实性、基线公平性、RL 收敛性、模型可解释性与论文严谨性**的代码与设计问题，并给出分阶段修复建议。

---

## 总览：问题严重度分级

| 级别 | 含义 | 问题编号 |
| :--- | :--- | :--- |
| **P0（必须先修）** | 破坏时间对齐、RL/RBC 对比公平性、奖励信号真实性或训练正确性，不修会导致好算法学偏或结论站不住脚 | **#1, #2, #3, #4, #5, #6** |
| **P1（强烈建议修）** | 影响观测完整性、多目标调度能力、汇总口径与边界稳定性 | **#7, #8, #9, #10, #11** |
| **P2（按研究方向选修）** | 影响深入创新（如跨步信用分配、Attention 架构、HVAC/储能联合优化） | **#12, #13, #14** |

---

## 一、时钟、日历、时区与随机偏移问题（数据层）

### #1 主循环时钟与集群环境起始时间脱节（P0）
- **代码位置**：
  - [evaluate_sustaincluster_agent.py#L121-L129](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/evaluate_sustaincluster_agent.py#L121-L129)、[eval_rllib.py#L58](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/eval_rllib.py#L58)、[train_SAC_agent.py#L79](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/train_SAC_agent.py#L79)、[train_rllib_ppo.py#L65](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/train_rllib_ppo.py#L65)、[train_rl_agent.py#L77](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/train_rl_agent.py#L77)
  - [cluster_manager.py#L106-L124](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/simulation/cluster_manager.py#L106-L124)
- **问题现象**：
  1. `init_day` 用 `int(month * 30.5 + init_day)` 估算（`2023-08-01` 被算成第 `245` 天，实际 0-indexed 应为 `212`；`train_rl_agent.py` 甚至漏加了 `init_day`）。
  2. `DatacenterClusterManager.reset()` 在 `init_day ± 7` 天和 `0..23` 小时内随机抽取 `random_init_day`、`random_init_hour`（`seed=123` 时变成第 `238` 天 `16:00`），但完全没有同步更新 `TaskSchedulingEnv.current_time`（仍在 `2023-08-01 05:00 UTC`，第 `213` 天 `05:00`）。
- **对算法的影响**：任务流、RL 观测中的 `day_sin/day_cos/hour_sin/hour_cos`、以及任务出身地白昼权重全按 A 时间走，而碳强/天气/电价全按 B 时间走，任何利用时间规律/周期预测的算法都会学到错位噪声。
- **修复建议**：
  - 所有入口统一用 `init_day = start.dayofyear - 1` 计算起始天数。
  - 增加 `randomize_start` 控制参数：评估时关闭随机起跑；训练时若需要随机日期增强，必须同时把 `TaskSchedulingEnv.start_time / current_time / end_time` 和集群环境的起始日期一起同步平移。

### #2 三个时序 Manager 对时区的处理互相冲突（P0）
- **代码位置**：[sustaindc_env.py#L303-L310](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/envs/sustaindc/sustaindc_env.py#L303-L310)、[utils/managers.py#L244-L555](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/utils/managers.py#L244-L555)
- **问题现象**：
  1. `SustainDC.reset()` 先把起始时间加 `timezone_shift` 转成 `local_init_day, local_init_hour` 并传给全部 Manager。
  2. `CI_Manager`（`L248-L264`）：原 CSV 为 UTC，不仅改了 `df.index`，还在 `_interpolate()` 中做 `np.roll(smooth, -1 * self.timezone_shift * 4)`。
  3. `ElectricityPrice_Manager`（`L519-L551`）：原 CSV 为 UTC 且未按时区滚动数组，却直接拿本地下标去读（把 UTC 电价当本地时间读）。
  4. `Weather_Manager`（`L378-L435`）：原始 JSON（Open-Meteo）**本身已是当地时间**（带 `utc_offset_seconds`；顺带注意 `CL-SIC` JSON 为 `GMT-3` 而 [datacenters.yaml#L34](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/configs/env/datacenters.yaml#L34) 配的是 `timezone_shift: -5`），代码不但未把 JSON 还原回 UTC、在 `reset()` 又按本地下标索引，还额外 `np.roll` 随机滚 `0~13` 天并加噪声。
  5. 插值端点不统一：`CI_Manager`（`L262`）与 `Weather_Manager`（`L394`）用 `np.linspace(0, len(x), len(x)*4)`，而 `ElectricityPrice_Manager`（`L544`）用 `len(x)-1`。
- **对算法的影响**：同一个站点同一时刻的气温（冷却 PUE）、碳强度、电价处于三个不同时刻，破坏多目标协同与物理耦合。
- **修复建议**：
  - 统一以 **UTC 时间步**作为唯一索引基准：向 `ci_manager`、`weather_manager`、`price_manager` 统一传 UTC 的 `init_day` 和 `init_hour`（`Time_Manager` 可继续保留本地时间供需要时区感知的特征使用）。
  - 去掉 `CI_Manager` 的 `df.index` 偏移和 `np.roll`。
  - `Weather_Manager` 在加载 JSON 时根据文件自带 `utc_offset_seconds` 将序列还原为标准 UTC 顺序（并对齐年末）；评估时关闭 `num_roll_days` 随机滚动（是否关闭噪声按实验需要配置）。
  - 三个 Manager 统一使用 `np.linspace(0, len(x) - 1, ...)`。

### #3 选站决策时刻与实际算账时刻错开 1 步（P0）
- **代码位置**：[sustaindc_env.py#L384-L388](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/envs/sustaindc/sustaindc_env.py#L384-L388)
- **问题现象**：任务路由（RBC 或 RL 观测）读取的是当前步 `t` 的碳强和电价；但一进入 `SustainDC.step()`，先调用 `t_m.step()`、`weather_manager.step()`、`ci_manager.step()`、`price_manager.step()` 推进到 `t+1`，再算本步的能耗、电费、碳排。
- **修复建议**：在 `SustainDC.step()` 中先使用当前 `t` 的数据完成任务调度、物理模型仿真和成本/碳排核算，在 `dc.step()` 末尾（生成下一状态观测之前）再推进各 Manager 到 `t+1`。

---

## 二、步长、路由延迟、队列与评估一致性（仿真机制层）

### #4 RL 与 RBC 的网络延迟与执行时序不对等（P0 — 极易影响论文对比公平性）
- **代码位置**：
  - RL 路径：[task_scheduling_env.py#L258-L265](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/envs/task_scheduling_env.py#L258-L265)、[L310-L313](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/envs/task_scheduling_env.py#L310-L313)、[L351-L354](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/envs/task_scheduling_env.py#L351-L354)
  - RBC 路径：[cluster_manager.py#L229-L236](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/simulation/cluster_manager.py#L229-L236)
- **问题现象**：
  - 在 `manual_rl` 模式下，任务被写入 `self.in_transit_tasks`。由于 `in_transit_tasks` 只在 `step()` **最开头**检查一次 `arrival_time <= self.current_time`，**哪怕网络传输延迟只有 0.1 秒（甚至同站本地执行），任务也要被迫等到下一个 15 分钟步才能进入 `dc.pending_tasks` 开始执行**。
  - 而在 **RBC 模式**下，`cluster_manager.step()` 直接把任务 `append` 到 `dc.pending_tasks` **当步立刻执行**，完全不经过 `in_transit_tasks`，等于零传输延迟。
- **对算法的影响**：RL 相比 RBC 无端多承受至少 15 分钟排队惩罚与更晚的电价/碳强结算，对比实验存在结构性不公平。
- **修复建议**：把“传输延迟处理”统一放到 `DatacenterClusterManager`（或统一规则）：例如若 `delay_s` 远小于 15 分钟步长（比如在 `15 min` 步内即到达），允许在当步进入执行（或在计算开始时间/SLA 时扣除 `delay_s`，仅当 `delay_s >= 900s` 才跨步进入 `in_transit_tasks`），确保 **RL 与 RBC 走完全一致的传输与入队物理规则**。

### #5 训练时默认 `shuffle_datacenters: true` 破坏动作索引与 DC 身份的对应（P0）
- **代码位置**：[configs/env/sim_config.yaml#L11](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/configs/env/sim_config.yaml#L11)、[cluster_manager.py#L116-L119](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/simulation/cluster_manager.py#L116-L119)、[task_scheduling_env.py#L199-L213](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/envs/task_scheduling_env.py#L199-L213)
- **问题现象**：
  - 训练脚本读取 `sim_config.yaml` 默认的 `shuffle_datacenters: true`，每个 episode `reset()` 时把 `self.datacenters` 字典顺序随机洗牌。
  - 这导致状态特征里的 5 个 DC 槽位顺序、以及离散动作 `1..5` 对应的目标 DC 每个 episode 都在乱跳；但与此同时 `task.origin_dc_id` 却仍是固定编号 `1..5`！
- **对算法的影响**：Agent 学不到稳定的“同区域免传输费/低延迟”映射，也无法记住每个数据中心的 PUE、装机规模、碳价特征分布。
- **修复建议**：训练与评估默认设为 `shuffle_datacenters: false`（保持 `DC1..DC5` 与动作 `1..5` 一一固定对应）；如果未来要做节点排列不变性（Permutation Invariance），应改用图神经网络/Set-Attention 对“站点实体”分别编码，而不是随机打乱固定索引的 MLP 输出头。

### #6 默认评估参数传参隐患与 RBC 满载崩溃隐患（P1）
- **代码位置**：
  - [evaluate_sustaincluster_agent.py#L250](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/evaluate_sustaincluster_agent.py#L250)：RBC 分支调用 `make_eval_env` 时第 6 个位置参数本应是 `bool`，却传入了字典 `{'eval_disable_defer': env_create_disable_defer}`（非空 dict 刚好 `bool(...) == True` 才没立刻报错）。
  - [cluster_manager.py#L175-L181](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/simulation/cluster_manager.py#L175-L181) 与 [utils/task_assignment_strategies.py](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/utils/task_assignment_strategies.py)：当所有 DC 都不能立即调度时，`LowestCarbon` / `LowestPrice` 等策略返回 `None`，`cluster_manager.py#L178` 却在空值检查前先执行 `assigned_dc.dc_id`，会直接抛出 `AttributeError` 崩溃；同时 `Random` / `RoundRobin` / `LeastPending` / `LowestUtilization` 则完全不检查 `can_schedule`。
- **修复建议**：修正 `evaluate_sustaincluster_agent.py#L250` 传参；修正 `cluster_manager.py#L176-L181` 的 `None` 判断顺序（若返回 `None` 可回退到入队等待或原点排队，避免崩掉）。

---

## 三、奖励函数、能耗与指标核算（目标与评价层）

### #7 奖励函数与实际物理能耗/电费/碳排脱钩，且存在 Defer 刷分漏洞（P0）
- **代码位置**：
  - [rewards/predefined/energy_price_reward.py#L37-L49](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/rewards/predefined/energy_price_reward.py#L37-L49)
  - [rewards/predefined/carbon_emissions_reward.py#L10-L25](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/rewards/predefined/carbon_emissions_reward.py#L10-L25)
  - [rewards/predefined/efficiency_reward.py#L10-L22](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/rewards/predefined/efficiency_reward.py#L10-L22)
  - [configs/env/reward_config.yaml](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/configs/env/reward_config.yaml)
- **问题现象**：
  1. `EnergyPriceReward` 和 `CarbonEmissionsReward` 注释掉了从真实物理仿真结果 `cluster_info["datacenter_infos"][dc]["__common__"]` 取 `energy_cost_USD` / `carbon_emissions_kg` 的逻辑，改成了极度简化的公式 `task_energy = task.cores_req * task.duration / 10000.0` 再乘即时电价/碳强——**完全忽略了 GPU 功耗、内存功耗、空调 PUE、室外气温影响、待机功耗、以及跨步执行期间电价/碳强的变化**；且 `EnergyPriceReward` 里 `price` 单位是 `$/MWh` 却未除以 `1000`。
  2. 更危险的是：如果开启 `defer`（动作 `0`），被延迟任务的 `dest_dc` 为 `None`，上述奖励在这步直接算作 **`0` 成本、`0` 碳排**！RL 会很快学会“把任务不断 `defer` 到下步甚至拖过截止期来逃避惩罚”。
  3. `EfficiencyReward` 读取 `cluster_info.get("scheduled_tasks", 0)`，但 `cluster_manager.step()` 返回的字典里根本没有这个键，导致该组件恒返回 `0.0`。
  4. `reward_config.yaml` 默认仅启用了 `energy_price` 和 `carbon_emissions`，没有开启 `sla_penalty` / `timeliness_penalty` / `transmission_cost` / `transmission_emissions`，导致默认训练目标与评估表里的 SLA/传输指标脱节。
- **修复建议**：
  - 让奖励函数直接对接真实的物理环境账本（真实电费 `energy_cost_USD`、真实碳排 `carbon_emissions_kg`、真实传输费/传输碳排 `transmission_*`、以及平滑合理的 SLA/超时惩罚），或明确使用与总电费/总碳排一致的边际物理增量。

### #8 评估汇总漏算跨区传输能耗与传输碳排（P1）
- **代码位置**：[evaluate_sustaincluster_agent.py#L356-L397](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/evaluate_sustaincluster_agent.py#L356-L397)、[task_scheduling_env.py#L379-L385](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/envs/task_scheduling_env.py#L379-L385)
- **问题现象**：
  - `results` 字典中的 `Total Energy (kWh)` 和 `Total CO2 (kg)` 只累加了 `datacenter_infos` 中的计算能耗和计算碳排，**遗漏了跨区传输产生的 `info["total_energy_kwh"]` 和 `info["total_emissions_kg"]`**。
  - `evaluate_sustaincluster_agent.py#L356-L358` 读取 `total_energy_cost_usd_this_step` 等不存在的键，属于无效死代码。
- **修复建议**：在最终汇总指标中区分并同时报告“DC 计算能耗/碳排”、“传输能耗/碳排”与“总能耗/总碳排”。

### #9 调度时间粒度与任务等待/释放语义不自洽（P1）
- **代码位置**：[sustaindc_env.py#L22, L170, L200, L237-L244, L408-L420](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/envs/sustaindc/sustaindc_env.py#L22)
- **问题现象**：
  1. 注释声称等待超过 `MAX_WAIT_TIMESTEPS = 32` 会丢弃任务，但代码实际永不丢弃。
  2. `duration` 不是 15 分钟整数倍的任务，在 `release_resources` 中只能在下一个 15 分钟整点释放资源；而整 15 分钟步的功耗又是按调度循环结束后的瞬时资源占用率计算的（没有做步内时间加权，例如某任务在某步跑了 5 分钟即结束，在该步释放后按 0% 计算，或在开始步按 100% 占满 15 分钟计算）。
  3. 仅作为提醒：`Server.compute_instantaneous_gpu_pwr`（[datacenter_model.py#L108](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/envs/sustaindc/datacenter_model.py#L108)）未把百分比除以 `100`；不过主流程实际调用的是向量化版本 `compute_instantaneous_pwr_vecd`（`L397` 已正确写了 `GPU_load_pct / 100.0`），因此当前主仿真 GPU 功耗本身量纲没炸，但保留的旧方法如果以后被调用就会踩坑。

### #10 电价字典键名误导（P1）
- **代码位置**：[sustaindc_env.py#L440, L467](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/envs/sustaindc/sustaindc_env.py#L440)
- **问题现象**：`__common__["price_USD_kwh"]` 实际存储的是 `USD/MWh`（第 467 行计算电费时正确 `/1000`）。建议统一注释或在自建分支里重命名为 `price_USD_mwh`。

---

## 四、状态观测、RL 训练架构与模型设计（算法层）

### #11 观测特征缺失关键信息且尺度未对齐（P1）
- **代码位置**：[task_scheduling_env.py#L185-L223](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/envs/task_scheduling_env.py#L185-L223)
- **问题现象**：
  - 观测中缺少各数据中心的**室外温度（影响 PUE）**、**未来若干步的碳强/电价/天气预测**、**`pending_tasks` 队列拥堵长度**、以及**当前任务到各 DC 的网络传输费用率**。
  - `cores_req`、`gpu_req`、`duration`、`time_to_deadline` 等任务特征没有归一化，量级跨度从 `0.1` 到上千，与 `[-1, 1]` 范围的 `sin/cos` 混拼在一起，不利于梯度优化。
  - 动作空间为“5 选 1 站点”，但当前默认 `single_action_mode: true` 会把同一 15 分钟内到达的所有异构任务（不同来源地、不同资源大小、不同截止时间）**强行打包发往同一个数据中心**，上限远低于异构任务的精细调度。

### #12 多任务（Multi-task）SAC 的 Bellman Target 与 Attention 实现存在缺陷（P2 — 若用多任务 RL/Attention 必看）
- **代码位置**：[train_SAC_agent.py#L354-L455](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/train_SAC_agent.py#L354-L455)、[rl_components/agent_net.py#L149-L287](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/rl_components/agent_net.py#L149-L287)
- **问题现象**：
  1. **跨步任务槽位不对应**：多任务模式下 `obs` 里的第 `i` 个任务槽位与 `next_obs` 里的第 `i` 个任务槽位是完全不同的新老任务，但 `L394` 直接拿 `next_obs` 的每个槽位 `v_next` 当作 `obs` 对应槽位的下一状态价值，同时所有任务共享同一个全局标量奖励 `rew_b`，导致严重的信用分配错乱。
  2. **`use_attention=True` 实现有误**：在 `train_SAC_agent.py#L382, L402, L436` 中，把 `[B, T, D]` 直接展平成 `[B*T, D]` 传给 `AttentionActorNet` / `AttentionCriticNet`，既没有保留 Batch 维度（导致跨不同样本的任务互相做 Self-Attention），也没有传入 `key_padding_mask`（把全 0 的 padding 槽位也一起做注意力了）。

### #13 物理子系统（HVAC 与 Battery）未激活（P2 — 扩展创新点方向）
- **代码位置**：[sustaindc_env.py#L524-L548](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/envs/sustaindc/sustaindc_env.py#L524-L548)
- **问题现象**：目前空调 setpoint 固定在 `22.0°C`，电池固定 `DO_NOTHING_BATTERY = 2`（但 reset 时会随机给 0~25% 初始电量闲置）。如果论文只聚焦“地理负载均衡 + 时间转移”，保持固定即可；若要做“计算负载 + 储能/制冷协同优化”，可作为后续扩展模块开启。

### #14 评估采样逻辑不一致（P2）
- **代码位置**：[train_SAC_agent.py#L538, L554](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/train_SAC_agent.py#L538) vs [evaluate_sustaincluster_agent.py#L281, L306](file:///E:/a_myprofile/a-第四次会议/sustain-cluster/evaluate_sustaincluster_agent.py#L281)
- **问题现象**：训练期周期性评估使用随机采样 `Categorical.sample()` 挑选 best checkpoint，而正式评估使用确定性 `argmax`。建议训练期评估也改用 `argmax` 以稳定保存真正最优策略。

---

## 建议的分阶段修复路线（在 `平台修复开发11.27-Friday` 上推进）

1. **阶段 A（底座校准，最优先）**：修复 **#1, #2, #3, #5, #6, #10** —— 把时钟、时区、步序、`shuffle_datacenters` 默认值与边界崩溃修干净，并在相同断点/控制台下验证 5 个站点读出的 `CI / Weather / Price` 与原始文件 `2023-08-01 05:00 UTC` **100% 吻合**。
2. **阶段 B（公平评估与真实目标）**：修复 **#4, #7, #8** —— 统一 RL 与 RBC 的网络延迟规则、修复真实物理奖励函数（对接实际 DC 能耗/电费/碳排 + 传输 + SLA）并补齐跨区传输能耗/碳排汇总。
3. **阶段 C（面向你的新算法与论文创新）**：根据你要做的算法范式（例如：逐任务调度 / 预测-优化结合 / Attention / 分层调度 / 多智能体协同），再一起针对 **#11, #12, #13, #14** 设计新的状态特征、动作架构和训练范式，然后在新底座上重跑 8 个 RBC 基线形成干净的 Benchmark！

---

## 补充审计：原始数据集体检与修复记录（2026-11-27 下午追加）

在对 `data/` 本地原始数据集进行逐地区昼夜峰谷与滞后相关性检查后，额外发现并修复了以下 3 项数据与配置问题（均已在分支 `平台修复开发11.27-Friday` 上完成修复并纳入单元测试）：

### #15【P0 / 已修复】`US-CAL-CISO` 标准化电价被重复做了一次时区转换（晚偏 7–8 小时）
- **根因**：`data/electricity_prices/scripts/extract_prices_US_CA.py` 从 CAISO OASIS 抓取的 `INTERVALSTARTTIME_GMT` 本身已是 UTC，但剥离了时区后缀；随后 `standardize_prices_to_utc_usd.py` 误将其当作 `America/Los_Angeles` 本地时间再次转成 UTC，导致加州电价整体晚偏 7–8 小时（中午光伏低价漂移到晚间 21–22 点，CI 与电价 0 滞后相关性仅 `0.098`）。
- **修复**：修正抓取脚本保留 UTC 时区、修正标准化脚本对 `US-CAL-CISO` 按 UTC 解析，并从 `processed/US-CAL-CISO/2020..2024` 重新生成标准化 CSV。修复后 2023 年加州 CI 与电价 0 滞后日内相关性由 `0.098` 提升至 `0.727`，双双在 `20:00 UTC`（当地正午 12–13 点）触底。

### #16【P0 / 已修复】`AU-NSW` / `AU-VIC` 标准化电价漏做澳元→美元换算（虚高 58.6%）且夏令时偏移 1 小时
- **根因**：`data/electricity_prices/scripts/extract_prices_AU.py` 将 AEMO 原始 `RRP`（单位为 `AUD/MWh`）误标注为 `Price (USD/MWh)`，导致标准化脚本跳过汇率 `0.63056`；且 AEMO `SETTLEMENTDATE` 全年固定 `AEST (UTC+10)` 无夏令时，但标准化脚本按 `Australia/Sydney`（夏季 `UTC+11`）解析。
- **修复**：更正 `extract_prices_AU.py` 及 `processed/AU-{NSW,VIC}/2020..2024` 表头为 `Price (AUD/MWh)`，在标准化脚本中按 `Etc/GMT-10` 固定 AEST 转 UTC 并乘以 `0.63056` 重新生成全部 5 年标准化 CSV。

### #17【P1 / 已修复】`CL-SIC` 在 `configs/env/datacenters.yaml` 中时区配置偏差 2 小时
- **根因**：`datacenters.yaml` 将智利 `CL-SIC` 写为 `timezone_shift: -5`，而智利实际天气与时区为 `UTC-3`（与天气 JSON `utc_offset_seconds = -10800` 一致）。
- **修复**：已将 `configs/env/datacenters.yaml` 中 `CL-SIC` 的 `timezone_shift` 修正为 `-3`。

