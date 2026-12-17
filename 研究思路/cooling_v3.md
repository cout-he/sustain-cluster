# 新制冷系统与 V3 调度实验

2026-12-17，起点为 `a334869`。主实验入口通过 `--physics-mode cooling_v3` 选择新模型。未指定时仍使用 `calibrated`，评估会检查模型和训练检查点是否匹配。

## 模型边界

站点内有代表性进风温度 $T_a$ 和服务器等效热质量温度 $T_s$，后者不代表芯片结温。所有时间以小时计，功率用 kW，热容用 kWh/K。控制量 $Q$ 是盘管总移热率，制冷量与电功率分开记账。

$$
C_a\dot T_a=U_s(T_s-T_a)+U_a(T_o-T_a)+P_{CRAH}-Q
$$

$$
C_s\dot T_s=P_{IT}-U_s(T_s-T_a)
$$

两个方程相加后，内部换热抵消。室内 CRAH 电机散热进入热平衡，配电与水泵损耗假定在该控制体外。每步保持输入不变，用矩阵指数精确离散，按分钟检查代表性进风。热惯性由两个状态表示，LP 也保留两个状态，省去一阶降阶误差。两者共享热参数，仍需用独立数据检验。主要实现位于 `envs/sustaindc/cooling_v3.py` 和 `algorithms/cooling_mpc.py`。

| 量 | 当前设置 | 依据与适用范围 |
|---|---|---|
| 两个热状态 | 空气及局部材料、服务器集群 | [俞露杰等，面向新能源消纳的数据中心热力学模型和变温运行策略](https://doi.org/10.7500/AEPS20240414005) 支持分离热质量的思路。未直接移用其实验平台参数 |
| 围护热阻 | $4.16\times200/(4.5N_{rack})$ K/kW | [Liu et al., 2026](https://doi.org/10.32604/ee.2025.072631) 表 2 的两段热阻相加为 4.16 K/kW。忽略墙体动态、按面积反比缩放、每柜面积 4.5 平方米均为本研究假设 |
| 热容量与耦合 | 总热容为额定 IT 每 kW 对应 0.04 kWh/K，空气侧占 20%，额定内部温差 4 K | 假设。测试覆盖 0.5、1、2 倍热容，只验证数值约束 |
| IT 负载 | 22°C 全载为额定点。按实际配置的逻辑服务器数、GPU 数计算，内存按安装容量计 | 采用仓库功率端点与 GPU 对数曲线。服务器风扇最小速度比 0.3 及 GPU 联动是假设。未求解机柜风网 |
| 制冷机组 | [EnergyPlus Chillers.idf](https://github.com/NREL/EnergyPlus/blob/develop/datasets/Chillers.idf#L1378-L1452) 中 York YT 1023 kW / 5.81 COP / Vanes 的三条归一化曲线 | 假设额定冷量为 IT 额定功率的 1.25 倍，机械 PLR 最高按 1，最低 0.09，低于下限按占空比运行。此处按比例缩放设备，未运行完整 EnergyPlus |
| 水侧自然冷却 | 供水 6.67°C，回水温升 6 K，冷却塔与换热器逼近温差 3 K 和 2 K | 按湿球决定可预冷水温和分担比例。冷凝器进水最低 12.78°C，高于 35°C 时拒绝超域外推 |
| 辅机与配电 | 塔风机额定占名义冷量 2%，以排热量比的三次方缩放，水泵按冷量 1.5%，CRAH 固定为额定 IT 的 2.5%，UPS/PDU 效率 94% 和 98% | 情景假设。排热量含冷机电功率，水耗只报告蒸发当量，不能据此推断实际用水 |
| 温度范围 | 代表性进风 18–26°C，其中上限预留 1 K 热点裕度。控制器上下各收紧 0.5 K，采用有罚松弛 | 统计每个站点每 15 分钟内的分钟样本越限。空间热点和分钟内峰值未测，不能推断每台服务器安全 |

## LP 和影子价格

每 15 分钟求解 16 步，执行第一步并读取实际状态。IT 功率首步用实测状态，后续按 18°C 与 26°C 的割线近似。冷机正常运行段使用 10 段凸分段线性近似，预测低负荷或综合电价非正时，按参考工况改用仿射等式，避免虚构用电。实际负荷跨过启停边界、冷机停机和低利用率时可能出现较大误差。若电池同时充放电，按净方向固定后重解。此时对偶只适用于已选方向。

影子价格为冻结本次近似参数后，对各时段附加 IT 能量的目标边际值，包含供电、两条热平衡及分钟级约束的右端项贡献。保留旧接口时，`setpoint_c` 表示下一步代表性进风目标，`cooling_kw` 才是执行指令。新模式下 `marginal_pue` 仅表示直接供电倍率，制冷边际成本已经计入热项。终端储能按综合电价均值折价，终端热状态有软约束。

## 复现

在项目根目录运行。需要项目的 Python 依赖及工作负载文件。训练、验证、测试分别从 2023 年 8 月 1 日、8 日、15 日的 05:00 UTC 开始，各 1 天。随机种子为 123，五站点、5 倍负载、碳价 0.30 美元/kg。使用相同窗口或运行名会重写对应输出。

```powershell
python -m pytest -q tests/test_cooling_v3.py tests/test_hrl_mpc.py tests/test_platform_fixes.py
python scripts/train_hrl_mpc.py --physics-mode cooling_v3 --episodes 1 --duration-days 1 --eval-every 1 --use-multi-period-sp true --use-dynamic-sla-mask true --credit-mode incremental --run-name cooling_v3_feedback --device cpu --curve-csv results/cooling_v3_feedback.csv --val-start-utc '2023-08-08 05:00:00'
python scripts/verify_sp_accuracy.py --physics-mode cooling_v3 --duration-days 1 --sample-every-steps 8 --max-tasks-per-sample 4 --output-csv results/cooling_v3_shadow.csv
python scripts/eval_hrl_mpc.py --physics-mode cooling_v3 --duration-days 1 --start-utc '2023-08-15 05:00:00' --device cpu --full-ckpt checkpoints/hrl_mpc_v3/cooling_v3_feedback/best_checkpoint.pt --output-csv results/cooling_v3_test.csv
```

## 初步结果与限制

- 仅训练一轮，训练日期间每分钟的等效进风样本在 18.50–24.02°C，首步 HVAC 预测相对仿真的加权绝对百分比误差为 0.363%。验证日综合成本为 5,423.31 美元。单轮结果只用于检查联调。
- 训练日按多时段贪心轨迹每 8 步抽 4 个任务，优先抽长 GPU 任务，共 48 个。比较每个站点的 16 步 LP 重解增量，以及将两组控制计划各自放回非线性制冷模型开环执行 4 小时的经济成本增量。回放保留终端电池折价，另报越限，不含温度罚金。附加任务使用相同的 IT 增量估计，未重排队列。
- 多时段影子价格对 LP 重解的平均绝对误差为 0.000017 美元，对非线性回放为 0.014807 美元。单步影子价格对非线性回放为 0.029917 美元。加上传输费用后，两者分别有 48 和 47 个任务选择了回放成本最低的站点。240 组任务与站点组合未检出分钟样本越限。样本有限，选站差距只有一个任务。
- 还需独立设备或场站标定、跨季节多种子训练、热容与热点裕度敏感性、启停区误差评估。上述结果不能证明算法收敛、实测精度或普遍收益。


## 8 月 15 日独立测试日

五站点共 480 个站点时段。表中成本包含电费、碳成本、传输费、电池退化和 SLA 罚金。明细与包含期末电池、积压任务修正的结果在 `experiment_reports/cooling_v3/`。模型权重保存在本地检查点目录，遵循仓库习惯未加入 Git。

| 策略 | 综合成本（美元） | 平均 PUE | HVAC 预测加权绝对百分比误差 |
|---|---:|---:|---:|
| MPC-only | 7660.36 | 1.4075 | 4.60% |
| CSCO Threshold + MPC | 5101.83 | 1.4227 | 1.54% |
| Multi-Period SP Greedy + MPC | 5511.61 | 1.4230 | 2.68% |
| HRL-MPC Full，训练一轮 | 6262.62 | 1.4080 | 2.89% |

10 种策略均未检出等效进风分钟样本上下限越限。PPO 与 MPC 联用的进风范围为 18.5–25.5°C。当前单轮 PPO 在本测试日成本高于 CSCO 和多时段影子价格贪心策略。训练日和测试日的 HVAC 误差有差异，后续需要分负荷率、气象和运行模式分析。

`cooling_v3_feedback.csv` 为训练和验证记录，`cooling_v3_shadow.csv` 为增量成本与选站回放结果，`cooling_v3_test.csv` 汇总 10 种策略。
