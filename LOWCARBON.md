# 五站点低碳调度实验

本轮 5 轮短训见 [CREDIT_PILOT.md](CREDIT_PILOT.md)。下方命令沿用原版 30 轮配置。

## 实验室服务器启动

在独立目录解压 lowcarbon_server.zip，进入 lowcarbon_server。推荐 Linux、Python 3.12 或 3.13。压缩包内含五站点 2023 年环境数据与已有的工作负载文件，不需要使用本地短跑权重。仅加载可信的 pkl 和 pt 文件。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lowcarbon.txt
python scripts/lowcarbon.py check
python -m pytest -q tests/test_lowcarbon.py tests/test_route_replay.py
python scripts/lowcarbon.py train
python scripts/lowcarbon.py validate
```

已有对应环境可从 check 开始。check 只检查配置和输入文件是否存在。安装依赖时可按实验室环境预装 CPU 版 PyTorch 2.10。其余各包按本地通过检查的版本列出，未在实验室 Linux 上实测。

## 只改一个配置文件

打开 [configs/lowcarbon.yaml](configs/lowcarbon.yaml)。默认用一个种子、两个独立进程，每组 30 轮，每轮仿真 7 天。第一轮、每 5 轮及最后一轮在验证窗评估。按需调整以下字段。

| 字段 | 默认值 | 作用 |
|---|---|---|
| experiment | lowcarbon_v1 | 结果目录名。更改训练设置时请换名，保留先前结果 |
| seeds | [123] | 先验证流程，正式比较可采用 [123, 456, 789] 等预先确定的种子 |
| workers | 2 | 同时运行的训练进程数。内存不足可用 1 |
| episodes | 30 | 每个种子每组的总轮数。中断后重跑 train 从 latest_checkpoint.pt 续训 |
| lr_decay_episodes | 30 | 学习率衰减周期。延长轮数时保留原周期，重新设计周期时另开实验 |
| carbon_price | 0.30 | 每千克 CO₂ 的美元成本，上层与下层一致 |
| sla_penalty | 10 | 每个违约任务罚款，单位美元 |

训练日志和每轮曲线放在 results/lowcarbon_v1/s123/ 下。例：

```bash
tail -f results/lowcarbon_v1/s123/ppo_shadow.log
```

切勿同时启动两次同名实验。若缺少某项策略的检查点，请查对应日志。validate 读取各组的 best_checkpoint.pt，输出逐种子逐窗口的 validate.csv 和按场景平均的 validate_mean.csv。训练用 2023 年 2 月 5 日、4 月 29 日、8 月 12 日、11 月 11 日起的 7 天，验证从 7 月 29 日开始。所有起点均为 UTC 05:00。

## 算法与评价

两组上层都采用 Masked PPO。每个任务选择推迟或派往五个站点之一，按决策顺序更新虚拟资源。两组共用 Cooling V3 与 16 步 LP-MPC。主比较只切换策略输入的名义价格和多时段 KKT 价格。逐任务奖励混合、额外拥塞惩罚和路由控制变量均关闭。PPO 仍使用全局 GAE。

沿用项目目标，单步费用等于电费、电池损耗、传输费用、碳成本和 SLA 罚款之和。总排放含数据中心与网络传输。模型按验证集未完工作与电池库存修正后的综合成本选取。它允许碳排放与费用权衡，不保证碳排放最低。

论文报告首先比较 Total_CO2_t，分开列 DC_CO2_t 与 TX_CO2_t。同步比较完成任务数、剩余工作量、SLA 违约率、温度越界和修正成本。若排放变低伴随更多未完工作或 SLA 恶化，不能单凭排放下降宣称改进。均值表只做描述，论文应保留各种子与各窗口配对结果。

## 论文基线与改动

| 配置名 | 选站或调度方式 | 依据与边界 |
|---|---|---|
| local | 全部留在来源站，忙时排队 | DCcluster-Opt §6.2 的 Local Only，作为无时空转移参照 |
| lowest_price | 当前可行站里电价最低者 | 同文 Lowest Price，显式剔除碳价项 |
| lowest_ci | 当前可行站里电网碳强度最低者 | 同文 Lowest Carbon，也是 Lechowicz 等的 Greedy 思路 |
| delayed_greedy | 在可行站、剩余时限和 4 小时预测内选碳强度最低的启动时隙 | Lechowicz 等基线的滚动适配。原文看完整预测，这里只用 16 步，超期候选被过滤，未来启动则推迟一步重算 |
| carbon_window | 在连续可执行时段内最小化平均碳强度 | 借鉴 Wiesner 等的不可中断任务设定，项目扩展至多站点。时长向上取整，超过 4 小时用可见全窗比较并立即分配 |
| sp_greedy | 立即派往包含传输成本的多时段影子成本最低站 | 项目内部优化对照 |
| ppo_nominal | 名义电价加碳成本，允许推迟 | 同平台学习对照，未复刻 DCcluster-Opt 的 RLlib 训练 |
| ppo_shadow | 多时段影子价格引导选站，允许推迟 | 本次主策略 |

所有组使用同一下层 MPC。除严格本地组外，均使用项目的资源及 SLA 掩码和虚拟预留。规则组只对指定时空策略提供推迟。所有组用无预测噪声设置，时空规则可访问窗口内逐时隙碳强度，PPO 通过状态特征和成本估计获取预测信息。项目适配不等同于原文实验。

1. [Guillen-Perez 等，DCcluster-Opt，NeurIPS 2025，§6.2](https://papers.neurips.cc/paper_files/paper/2025/file/075661dddd5afc49e905b24e12e6a968-Paper-Datasets_and_Benchmarks_Track.pdf)。同平台的规则控制器和 Geo+Time 学习算法。论文的 SAC 也是后续值得加入的学习基线。本包没有直接使用旧 SAC 权重。
2. [Lechowicz 等，Learning-Augmented Competitive Algorithms for Spatiotemporal Online Allocation with Deadline Constraints，ACM SIGMETRICS 2025，Benchmark algorithms](https://noman-bashir.github.io/assets/pdf/Sigmetrics2025-SOAD.pdf)。本包实现其比较用的 Greedy 和 Delayed Greedy 适配版。原作主算法 ST-CLIP 和 PCM 涉及可分配作业进度、切换和迁移，不能直接用于一次派发后不可抢占的当前任务。
3. [Wiesner 等，Let's Wait Awhile，Middleware 2021](https://eprints.gla.ac.uk/268170/2/268170.pdf)。用于连续工作窗口的文献依据。
4. [Hanafy 等，Untangling the Carbon-Cost Tradeoffs and Stampede Effect Challenges in Cloud Computing](https://lass.cs.umass.edu/papers/pdf/toc26-untangling.pdf)。原文 CSCO 比较节碳百分比与成本增幅百分比之比。历史脚本中的净收益阈值规则属于项目启发式，本套实验不按 CSCO 报告。
5. [Ran 等，D3T，IEEE TPDS 2026](https://ieeexplore.ieee.org/document/11239476/)。可作为计算调度和热管理联合学习的后续强对照。其双时间尺度与控制接口不同，本包未复现。

## 可选的价值修正实验

先完成主训练和验证。如需单独检验此前讨论的物理成本修正，执行以下命令。该阶段需要额外的仿真时间。

```bash
python scripts/lowcarbon.py correction
python scripts/lowcarbon.py validate --corrected
```

在四个训练窗口进行配对回放，默认每 16 步抽一次，共 168 个候选时点/种子。仅抽取冻结的 PPO 已决定立即派发且能选至少两个站点的任务。以同一前序下各可行站切换后的 4 小时修正系统成本 J 为标签，以物理估计 C 为固定项。对每次决策在可行站内去均值，令 X 表示预留前序任务后、当前选站之前已有的 16 维站点特征。每次决策总权重相同，最小二乘拟合 J − C。推断时只加一次 C。无额外的 PPO 损失或人为信用权重。

比较三组，均沿用冻结 PPO 的派发或推迟决定。physical 直接按 C 选站，direct 用相同特征直接拟合 J 的站间差异，residual 用 C 加线性修正选站。另保留原 ppo_shadow。后续任务仍会因状态变化重新决策。修正头的 16 个系数为站点共享，不等同于完整神经网络 Critic。四小时成本受期末折算影响，只有独立验证支持时才考虑采用。

设计参考 [Bouton 等，AAMAS 2018，公式 10–12](https://aamas.csc.liv.ac.uk/Proceedings/aamas2018/pdfs/p462.pdf)。借用其固定近似值与学习加性修正的思路。配对回放、中心化线性回归和冻结 PPO 的派发决定均为本项目的适配。采样中断时已完成的训练窗口会复用，未完成目录需另存后重跑。

## 正式测试

冻结方案后仅执行选定的一种测试命令。主实验用 `python scripts/lowcarbon.py test`，包含修正组时加 `--corrected`。测试使用四个季节窗口，覆盖三个不同的负载块。两次调用相同评估阶段会更新该阶段的 CSV。如需保留历史版本，请给新实验使用不同的 experiment 名称。
