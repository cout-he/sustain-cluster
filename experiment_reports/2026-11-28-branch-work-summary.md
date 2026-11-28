# 分支 `平台修复开发11.27-Friday` 修改与实验探索总结

> **仓库路径**：`E:/a_myprofile/a-第四次会议/sustain-cluster`  
> **分支名称**：`平台修复开发11.27-Friday`（基于 `main` 提交 `8592668` 创建）  
> **远程状态**：已推送并跟踪 `origin/平台修复开发11.27-Friday`  
> **整理日期**：2026-11-28  

---

## 一、分支 Git 状态总览

| 阶段 | Git 状态 | 内容概要 |
| :--- | :--- | :--- |
| **第一阶段：底座 + 数据集修复** | **已提交并推送** (`71d2f2e`，共 49 个文件) | 完成仿真时钟/时区/步序对齐、RL 与 RBC 延迟及记账统一、4 个奖励函数接回真实物理指标、`US-CAL-CISO` / `AU-NSW` / `AU-VIC` 电价数据校准、`CL-SIC` 时区修正、自动化回归测试与审计报告 |
| **第二阶段：多负载压力探索尝试** | **本地工作区已验证（待提交）** | 新增 `workload_scale` 可配参数（`simulation/cluster_manager.py`、`configs/env/sim_config.yaml`）、新增基准测试脚本 `scripts/run_rbc_benchmark.py` 及 2 份 7 天基准 CSV |

*(注：根目录下的参考论文 PDF 保留在本地未纳入提交。)*

---

## 二、问题诊断与审计（修改前的发现）

在开始改代码前，通过在 VS Code 控制台把 `2023-08-01 05:00 UTC` 时刻的原始数据文件与仿真实际读数逐项对照，并对整个仓库做了系统排查（详见 [`2026-11-27-platform-audit-report.md`](2026-11-27-platform-audit-report.md)），定位出两类核心问题：

1. **仿真代码层 Bug（导致数值失真、Table 3 不可复现、RL/RBC 不公平）**：
   - 时区重复偏移（`CI_Manager` 对已是 UTC 的数据按 `timezone_shift` 再平移；`Weather_Manager` 读取本地时区 JSON 却未转 UTC 且叠加随机 0–13 天平移和噪声）；
   - 步序错位 1–2 步（`SustainDC.step()` 先把时钟推进到 `t+1` 再读取电价/算碳排，且 `_perform_actions()` 作用在 `t-1` 的负载上）；
   - RL 与 RBC 双标（RL 跨区传输大于 0 秒即强制推迟到下一步，RBC 跨区则瞬间送达不计延迟；且两者能耗/碳排汇总口径不统一）；
   - 4 个预定义奖励函数（电费、碳排、能耗、效率）实际是空壳或按占位常量计算；
   - 电价单位字段名 `price_USD_kwh` 实际存的是 `USD/MWh`（差 1000 倍）；
   - `shuffle_datacenters` 默认随机打乱 DC 顺序、评估脚本把配置字典误当布尔值传参、`distribute_workload` 在全机房满载时可能抛 `AttributeError`。

2. **原始数据集预处理层 Bug（审计 `data/` 原始文件后新增发现 #15–#17）**：
   - **`US-CAL-CISO` 电价整体晚偏 7–8 小时**：抓取脚本剥离了 CAISO OASIS 原本的 GMT/UTC 时区标记，标准化脚本误将其当作加州当地时间再转了一次 UTC，导致加州中午光伏低谷漂移到晚间 21–22 点（CI 与电价 0 滞后相关性仅 `0.098`）；
   - **`AU-NSW` / `AU-VIC` 电价漏做澳元→美元换算（虚高 58.6%）且夏季偏 1 小时**：抓取脚本把 AEMO 原始 `AUD/MWh` 误标成 `Price (USD/MWh)`，导致标准化跳过 `0.63056` 汇率；且 AEMO 时间全年固定 AEST (`UTC+10`) 无夏令时，却按含夏令时的悉尼/墨尔本时区转换；
   - **`CL-SIC` 时区配置偏差 2 小时**：`datacenters.yaml` 写为 `-5`，实际智利时区与天气文件 `utc_offset_seconds` 为 `-3`。

---

## 三、已完成的代码与数据修改清单

### 1. 仿真时钟、物理步序与记账修复（已提交 `71d2f2e`）

- **`utils/managers.py`**
  - 为 `Time_Manager`、`CI_Manager`、`Weather_Manager` 新增无副作用的 `get_current_state()`；
  - `CI_Manager`：移除重复 `timezone_shift` 索引偏移与 `np.roll`，按 `Datetime (UTC)` 排序，改为严格 15 分钟周期网格插值 `np.arange(n * 4) / 4.0` 与安全环形取窗；
  - `Weather_Manager`：根据 Open-Meteo JSON 自带的 `utc_offset_seconds` 将本地小时序列平移对齐到 UTC；默认关闭随机日期平移（`roll_days_max=0`）与随机噪声（`add_noise=False`）；
  - `ElectricityPrice_Manager`：按 `Datetime (UTC)` 排序、严格 15 分钟周期插值、`reset()` 安全取模。
- **`envs/sustaindc/sustaindc_env.py`**
  - `reset()`：统一用 UTC `init_day` / `init_hour` 初始化 `weather_manager`、`ci_manager`、`price_manager`，修正负时区下 `Time_Manager` 的 `local_init_day` 整除计算；
  - `step()`：重排执行顺序为 `读取第 t 步状态 → 释放到期任务 → 尝试调度新任务 → 更新子环境 → 执行物理计算(_perform_actions) → 计算第 t 步电费/碳排与 infos → 末尾统一将 4 个 manager 推进到 t+1`，彻底消除 1–2 步滞后；
  - 在 `infos["__common__"]` 中明确区分 `price_USD_mwh` 与真实的 `price_USD_kwh = price_i / 1000.0`。
- **`simulation/cluster_manager.py` & `envs/task_scheduling_env.py`**
  - 新增并统一 RL 与 RBC 共用的 `route_task()` 与 `deliver_arrived_tasks()`：本地执行延迟 `0s`；跨区迁移 `delay_s < 900s` 当步入队，`delay_s >= 900s` 进入 `in_transit_tasks` 到时交付；
  - `reset()` 同步任务主循环与各 DC 管理器的 UTC 起止时间，支持确定性评估与同步 `randomize_start` 训练；
  - 传输碳排放改为读取第 `t` 步发件时的源地碳强度（不再误读 `t+1`）；
  - `step()` 返回的 `info` 统一拆分并汇总 `total_dc_*`、`transmission_*` 和 `total_*_this_step`（同时保留旧字段兼容）；
  - 修复 `distribute_workload()` 全机房暂时不可调度时的回退逻辑，避免崩溃；默认关闭 `shuffle_datacenter_order`。
- **奖励函数与配置**
  - 修复 `rewards/predefined/{energy_price,carbon_emissions,energy_consumption,efficiency}_reward.py`，全部接回真实 DC + 传输物理指标；
  - 更新 `configs/env/reward_config.yaml`（多目标默认权重）与 `configs/env/sim_config.yaml`（`shuffle_datacenters: false`、`randomize_start: false`、`weather_noise: false`）。
- **评估与训练入口脚本**
  - 统一修正 `evaluate_sustaincluster_agent.py`（含修复第 250 行字典当布尔值传参的 Bug）、`eval_rllib.py`、`train_SAC_agent.py`（周期评估改为确定性 `argmax`）、`train_rl_agent.py`（补传 `sim_config`）、`train_rllib_ppo.py`、`scripts/generate_table1_metrics.py`、`scripts/generate_table1_metrics_parallel.py` 的 `init_day` 计算、确定性评估标志与 DC+TX 汇总口径。

### 2. 原始电价数据与配置修复（已提交 `71d2f2e`）

- **`data/electricity_prices/scripts/extract_prices_US_CA.py`**：保留 UTC 时区信息（不再 `tz_convert(None)`）；
- **`data/electricity_prices/scripts/extract_prices_AU.py`** 及 `processed/AU-{NSW,VIC}/2020..2024/*.csv`：更正表头为 `Price (AUD/MWh)`；
- **`data/electricity_prices/scripts/standardize_prices_to_utc_usd.py`**：新增源时区覆盖（`US-CAL-CISO` 按 `UTC` 解析，`AU-NSW` / `AU-VIC` 按固定 `Etc/GMT-10` 解析），重新生成 `US-CAL-CISO`、`AU-NSW`、`AU-VIC` 全部 2020–2024 年标准化 CSV；
  - **校准效果（2023）**：`US-CAL-CISO` CI-电价 0 滞后相关性从 **`0.098` → `0.754`**（最低价回到当地 13:00 光伏正午，最高价 20:00）；`AU-NSW` 全年均价从虚高 ~\$96/MWh 校正为 **`\$60.49/MWh`**，相关性从 `0.671` → `0.716`；
- **`configs/env/datacenters.yaml`**：将 `CL-SIC` 的 `timezone_shift` 从 `-5` 修正为 `-3`。

### 3. 自动化测试与多负载实验工具

- **`tests/test_platform_fixes.py`**（新增，4 项测试）+ **`tests/test_env_setup.py`**（更新，1 项测试）：
  - 验证 5 站点 step-0 `CI / Weather / Price` 与原始文件误差 `< 1e-6`、零决策/计费滞后；
  - 验证 `randomize_start=True` 同步随机起点；
  - 验证 RL 与 RBC 延迟/耗电/碳排口径一致，且 `defer` 奖励非零无刷分漏洞；
  - 验证 `US-CAL-CISO` / `AU-NSW` 电价数据集校准与 `CL-SIC` 时区配置；
  - 全部 **5/5 PASSED**。
- **`simulation/cluster_manager.py` & `configs/env/sim_config.yaml`**（本地新增，待提交）：
  - 新增可配置的 `workload_scale`（默认 `1`）与 `task_scale`（默认 `5`），在不改动任何机房硬件参数的前提下支持多负载强度压力实验。
- **`scripts/run_rbc_benchmark.py`**（本地新增，待提交）：
  - 一键确定性评测 5 个 RBC 基线（`Local Only`、`Lowest Carbon`、`Lowest Price`、`Most Available`、`Round Robin`），支持 `--scales 1 3 5` 多档扫描并自动导出 CSV。

---

## 四、关键实验尝试与核心发现

### 1. 物理模型与静动态能耗拆解尝试（解释低利用率现象）

- 核实底层代码确认：物理引擎已建模到 `Server → Rack → DataCenter_ITModel` 与完整 HVAC（CRAC 风机、Chiller 压缩机、冷却塔、水泵），且初始化时自带 `chiller_sizing()` 按容量自动重标定冷机与冷却塔；对于跨地域多数据中心宏观调度尺度，保持“调度层资源池 + 底层均匀机柜物理模型”是最合理的建模粒度。
- 1 天（96 步）实测 5 站点 **0% 纯空载 vs `Local Only`（`scale=1`）**：
  - 0% 纯空载总能耗：**`134.41 MWh`**（IT 83.73 + HVAC 50.68）；
  - `Local Only` 总能耗：**`154.56 MWh`**（IT 90.50 + HVAC 64.07）；
  - 真正随任务产生的动态能耗仅 **`20.15 MWh`（占 13.0%）**，静态空载底噪高达 **`87.0%`**。
- 根因：单阿里集群负载（`task_scale=5`，平均并发需求 11,858 CPU 核 / 249.2 GPU）分配给总容量 385,000 CPU 核 / 2,900 GPU 的 5 个机房，理论均利用率仅 3.08% CPU / 8.59% GPU。

### 2. `scale = 1× / 3× / 5×` 多档压力 5 基线探索实验

> 窗口：`2023-08-01 05:00 UTC → 2023-08-08 05:00 UTC`（7 天 = 672 步，seed = 123）  
> 原始结果文件：[`rbc_multiscale_1x_3x_5x_20230801_7d_seed123_20261127_194713.csv`](rbc_multiscale_1x_3x_5x_20230801_7d_seed123_20261127_194713.csv)

| 负载档位 | 策略 | 总成本 (USD) | 机房电费 (USD) | 传输费 (USD) | 总碳排 (t) | 总能耗 (MWh) | 耗水 (m³) | 平均 PUE | SLA 违约 (%) | 平均排队 | 均 GPU (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1× 轻载** | Local Only | \$84,400 | \$84,400 | \$0 | 302.65 | **1,086.0** | 7,417 | 1.711 | **0.06%** | 0.1 | 11.3% |
| | Lowest Carbon | \$85,975 | \$82,366 | \$3,609 | **290.17** (-4.1%) | 1,102.2 | **7,323** | 1.739 | 5.36% | 0.9 | 10.8% |
| | Lowest Price | **\$83,350** | **\$80,044** | \$3,306 | 307.56 | 1,113.1 | 7,402 | 1.749 | 5.68% | 1.3 | 13.1% |
| | Most Available | \$96,571 | \$93,571 | \$3,001 | 312.21 | 1,171.3 | 7,403 | 1.792 | 6.04% | 2.0 | 15.7% |
| | Round Robin | \$88,152 | \$84,632 | \$3,520 | 309.05 | 1,089.3 | 7,455 | **1.709** | 5.09% | 0.0 | 11.9% |
| **3× 中载** | Local Only | \$109,376 | \$109,376 | \$0 | 389.41 | 1,404.3 | 8,516 | 1.954 | 6.82% | 39.6 | 33.9% |
| | Lowest Carbon | \$111,130 | \$99,529 | \$11,601 | **338.12** (-13.2%) | **1,387.4** | **8,107** | 1.997 | 9.86% | 25.3 | 25.7% |
| | Lowest Price | **\$103,482** | **\$92,376** | \$11,106 | 385.17 | 1,394.2 | 8,320 | 1.988 | 12.61% | 39.7 | 31.3% |
| | Most Available | \$129,530 | \$119,118 | \$10,412 | 388.46 | 1,483.2 | 8,272 | 2.027 | 11.84% | 31.8 | 35.5% |
| | Round Robin | \$118,673 | \$107,936 | \$10,736 | 400.16 | 1,404.6 | 8,606 | **1.932** | **6.02%** | **2.9** | 35.3% |
| **5× 重载** | Local Only | \$141,418 | \$141,418 | \$0 | 494.93 | 1,764.3 | 9,450 | 2.219 | 20.04% | 479.6 | 55.9% |
| | Lowest Carbon | \$144,049 | \$124,295 | \$19,754 | **412.54** (-16.6%) | 1,711.5 | **8,976** | 2.233 | 16.54% | 121.0 | 43.8% |
| | Lowest Price | **\$130,527** | **\$111,369** | \$19,158 | 461.69 | **1,691.2** | 9,158 | 2.206 | 17.37% | 156.6 | 48.1% |
| | Most Available | \$159,871 | \$142,050 | \$17,822 | 484.78 | 1,781.9 | 9,177 | 2.223 | **16.24%** | **116.8** | 55.9% |
| | Round Robin | \$152,984 | \$135,101 | \$17,883 | 504.96 | 1,748.9 | 9,560 | **2.173** | 22.57% | 338.4 | 58.2% |

**提炼出的 4 个核心实验发现**：
1. **负载进入真实区间后发生相变**：`1×` 下 `Lowest Carbon` 仅减碳 4.1% 且拖累 SLA；到了 `3×/5×`，减碳幅度放大至 **-13.2% / -16.6%**，且 `5×` 下 `Local Only` 排队雪崩（479.6 积压、20.04% 违约），跨区调度反而同步降低了能耗、耗水与违约率。
2. **异构 GPU 容量与非线性 PUE 耦合**：5 个机房 GPU 容量极不均衡（300–1,000 张），且平均 PUE 随负载从 **`1.71 → 1.95 → 2.22`** 非线性攀升；合理将 GPU 密集任务疏导至大 GPU 且凉爽/低碳机房，可同时降低总能耗与平均 GPU 利用率。
3. **无差别跨区迁移的“传输费黑洞”**：`5×` 下 `Lowest Carbon` 省了 \$17,124 电费，却烧掉 **\$19,754 传输费**（总成本反超 `Local Only`）；`Lowest Price` 省的电费有 64% 被传输费吞掉。
4. **现有规则普遍陷入高违约陷阱**：`5×` 下全部 5 个基线 SLA 违约率高达 **16.2%–22.6%**，核心原因是缺乏“算力/数据比 + SLA 裕度感知的选择性迁移”以及“时间平移（`defer`）与空间迁移协同”。

---

## 五、已知遗留项与后续研究建议

### 1. 暂未修改、留待算法开发阶段按需处理的项（阶段 C 与备忘）
- **观测空间与归一化（#11）**：`task_scheduling_env.py` 观测目前缺少室外温度、未来 CI/电价预测、队列长度与传输费率，任务特征未归一化；
- **自带 Multi-task SAC / Attention 实现缺陷（#12）**：多任务模式下 TD target 槽位错位、Attention 未做 batch 隔离与 padding mask；
- **模型/数据细节备忘**：湿球温度占位 `0.9 * temp`、电价 15%–85% IQR 截断、`group_size > 1` 时 `agg_sla_deadline` 用 `max` 而非 `min`、Alibaba 2020 负载为 48.9 天周期循环拼接、美东备用地区（`US-NY-NYIS` / `US-MIDA-PJM`）电价如后续启用需复核时区。

### 2. 备选关键科学问题主线（供结合文献筛选）
1. **异质任务（算力/数据比 & SLA 裕度）× 异构集群下的时空低碳经济联合调度**：协同决策“原地执行 / 空间迁移 / 时间延迟”，打破传输费黑洞与高载排队雪崩，追求 Cost–CO₂–SLA 三维 Pareto 占优；
2. **IT 算力调度 × HVAC 制冷设定点跨层协同**：针对高负载下 PUE 飙升至 `2.22` 的非线性热耦合，联合优化算力路由与机房制冷，探索碳-水-电协同收益；
3. **不确定性（电价极端尖峰 / 碳强度预测误差 / 突发负载）下的风险敏感或安全约束在线调度**。

### 3. 建议的下一步操作
- [ ] 如确认保留 `workload_scale` 与 `scripts/run_rbc_benchmark.py`，将当前本地新增的 4 个文件做一次增量 `git commit` 并推送到 `origin/平台修复开发11.27-Friday`；
- [ ] 对 `3× / 5×` 下的 16.5% SLA 违约与 \$19k 传输费做一次按“跨区传输延迟 vs 机房排队延迟”与“任务数据量分层”的归因拆解，为论文问题定义提供量化支撑；
- [ ] 结合文献选定 1 条核心科学问题主线，正式进入阶段 C（重构观测/动作与算法框架）。
