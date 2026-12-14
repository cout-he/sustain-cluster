# 结合包络定理理解项目中的 KKT 影子价格（Word 符号对齐版）

核心起点：包络定理万能公式 $$\frac{dV(b)}{db} = \frac{\partial L}{\partial b}$$。项目中的 KKT 影子价格公式，本质上就是对该公式围绕第 0 步 IT 负载做一次复合偏导（链式法则）。

---

## 一、PDF 笔记符号 vs Word 手稿符号（一一对应）

| PDF 笔记符号 | Word 手稿符号 | 物理含义 |
| :--- | :--- | :--- |
| 最优值 $$V(b)$$ | $$J^*$$ | 下层 LP 在未来 16 步（4 小时）的最小总净成本（USD） |
| 外部扰动参数 $$b$$ | $$E_{\mathrm{IT},0}$$（等价功率 $$P_{\mathrm{IT},0}^{\mathrm{ref}} = E_{\mathrm{IT},0}/\Delta t$$） | 第 $$t=0$$ 步分配的纯 IT 算力电量（kWh） |
| 影子价格 $$\frac{dV}{db}$$ | $$\mathrm{shadow\_price} \triangleq \frac{dJ^*}{dE_{\mathrm{IT},0}}$$ | 第 0 步多算 1 度 IT 电带来的最优总成本增量（$$\mathrm{USD/kWh}_{\mathrm{IT}}$$） |
| 约束 ① 不等式乘子 $$\mu^*$$ | $$\Delta t \cdot \mu_0^{\mathrm{pwr}} \ge 0$$ | 第 0 步电功率平衡不等式约束的原始拉格朗日乘子（$$\mu_0^{\mathrm{pwr}}$$ 单位为 $$\mathrm{USD/kWh}_{\mathrm{fac}}$$） |
| 约束 ② 等式对右端偏导 $$\frac{\partial L}{\partial b}$$ | $$\nu_0^{\mathrm{heat}} \triangleq \frac{\partial J^*}{\partial b_0} \ge 0$$ | 第 0 步热动态等式右端常数 $$b_0$$ 每涨 $$1^\circ\mathrm{C}$$ 带来的跨步总成本增量（$$\mathrm{USD/}^\circ\mathrm{C}$$） |

注：Word 手稿中已用 $$\lambda_{t,k}$$ 表示 5 个温度锚点的权重，因此功率平衡对偶统一记为 $$\mu_0^{\mathrm{pwr}}$$，跨步热灵敏度记为 $$\nu_0^{\mathrm{heat}}$$，避免符号冲突。

---

## 二、套用包络定理的三步推导

### 第 1 步：写出 $$P_{\mathrm{IT},0}$$ 进入拉格朗日函数 $$L$$ 的仅有的 2 条约束

在下层标准 LP（写法 A）中，第 0 步 IT 负载 $$P_{\mathrm{IT},0}$$ 只直接出现在 **2 条约束**中：

1. **电功率平衡不等式**（对应 $$h(x) \le 0$$，乘子记为 $$\Delta t \cdot \mu_0^{\mathrm{pwr}} \ge 0$$）：

$$P_{\mathrm{fac},0}(P_{\mathrm{IT},0}) + P_0^{\mathrm{chg}} - P_0^{\mathrm{dis}} - P_0^{\mathrm{grid}} \le 0$$

在拉格朗日函数 $$L$$ 中的贡献项为：

$$+(\Delta t \cdot \mu_0^{\mathrm{pwr}})\left(P_{\mathrm{fac},0}(P_{\mathrm{IT},0}) + P_0^{\mathrm{chg}} - P_0^{\mathrm{dis}} - P_0^{\mathrm{grid}}\right)$$

2. **第 0 步 RC 热动态等式**（右端常数项为附录 A 的 $$b_0$$）：

$$T_{\mathrm{zone},0} - (1-\alpha)\sum_{k=0}^{4} A_k\lambda_{0,k} = b_0(P_{\mathrm{IT},0})$$

其中：

$$b_0(P_{\mathrm{IT},0}) = \alpha T_{\mathrm{zone}}^{\mathrm{init}} + (1-\alpha)T_{\mathrm{approach}} + \frac{(1-\alpha)\Delta T_{\mathrm{load}}}{P_{\mathrm{IT,rated}}}P_{\mathrm{IT},0}^{\mathrm{ref}}$$

由包络定理，最优总净成本对右端项 $$b_0$$ 的直接偏导即 $$\frac{\partial L}{\partial b_0} = \nu_0^{\mathrm{heat}}$$。

---

### 第 2 步：直接用包络定理求全微分

由 KKT 梯度平衡条件与互补松弛条件，所有决策变量（$$P_t^{\mathrm{grid}}, P_t^{\mathrm{chg}}, P_t^{\mathrm{dis}}, \lambda_{t,k}, T_{\mathrm{zone},t}, E_t, s_t$$）的间接联动项全部自动归零，只剩 $$L$$ 对两条约束右端扰动的直接贡献：

$$dJ^* = (\Delta t \cdot \mu_0^{\mathrm{pwr}})\,\Delta P_{\mathrm{fac},0} + \nu_0^{\mathrm{heat}}\,\Delta b_0$$

其中 $$\Delta t \cdot \mu_0^{\mathrm{pwr}} = \frac{\partial L}{\partial P_{\mathrm{fac},0}}$$，$$\nu_0^{\mathrm{heat}} = \frac{\partial L}{\partial b_0}$$。

---

### 第 3 步：代入两条物理链路并换算成电量 $$\Delta E_{\mathrm{IT},0}$$

当第 0 步增加 $$\Delta E_{\mathrm{IT},0}$$ 度 IT 电（对应功率增量 $$\Delta P_{\mathrm{IT},0} = \frac{\Delta E_{\mathrm{IT},0}}{\Delta t}$$）时：

- **链路 ①（供电与制冷链路）**：

$$\Delta P_{\mathrm{fac},0} = \mathrm{mPUE}_0 \cdot \Delta P_{\mathrm{IT},0} = \mathrm{mPUE}_0 \cdot \frac{\Delta E_{\mathrm{IT},0}}{\Delta t}$$

- **链路 ②（热动态链路）**：

$$\Delta b_0 = \frac{(1-\alpha)\Delta T_{\mathrm{load}}}{P_{\mathrm{IT,rated}}} \cdot \Delta P_{\mathrm{IT},0} = \frac{(1-\alpha)\Delta T_{\mathrm{load}}}{\Delta t \cdot P_{\mathrm{IT,rated}}} \cdot \Delta E_{\mathrm{IT},0}$$

将两式代回第 2 步，**两边同除以 $$\Delta E_{\mathrm{IT},0}$$**（第一项的 $$\Delta t$$ 上下约去，第二项分母保留 $$\Delta t$$），即得最终公式：

$$\mathrm{shadow\_price} = \frac{dJ^*}{dE_{\mathrm{IT},0}} = \mu_0^{\mathrm{pwr}} \cdot \mathrm{mPUE}_0 + \nu_0^{\mathrm{heat}} \cdot \frac{(1-\alpha)\Delta T_{\mathrm{load}}}{\Delta t \cdot P_{\mathrm{IT,rated}}}$$

- **左项 $$\mu_0^{\mathrm{pwr}} \cdot \mathrm{mPUE}_0$$**：① 供电与制冷增量成本
- **右项 $$\nu_0^{\mathrm{heat}} \cdot \frac{(1-\alpha)\Delta T_{\mathrm{load}}}{\Delta t \cdot P_{\mathrm{IT,rated}}}$$**：② 跨步热安全拥堵成本

---

## 三、用 KKT 规则对照实验二的 3 种工况

| 工况（初始温度 → 首步计划温度） | KKT 机制对应 | 首步热松弛 $$s_0$$ | 跨步热灵敏度 $$\nu_0^{\mathrm{heat}}$$ | 解析影子价 | 有限差分真值 | 相对误差 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **常规工况**（$$22^\circ\mathrm{C} \to 21.71^\circ\mathrm{C}$$） | 互补松弛（未触碰围栏，乘子归零） | $$0^\circ\mathrm{C}$$ | $$0.00$$ | $$0.216721$$ | $$0.216721$$ | $$0.000045\%$$ |
| **临界触线**（$$27^\circ\mathrm{C} \to 26.50^\circ\mathrm{C}$$） | 紧约束激活（压线顶在 $$T_{\mathrm{safe}}$$ 上） | $$0^\circ\mathrm{C}$$ | $$0.1682$$ | $$0.298549$$ | $$0.298550$$ | $$0.000395\%$$ |
| **过热应急**（$$32^\circ\mathrm{C} \to 29.41^\circ\mathrm{C}$$） | 梯度平衡（$$s_0 > 0$$，单步罚 1000，RC 累积为 1960） | $$2.91^\circ\mathrm{C}$$ | $$1960.04$$ | $$31.399952$$ | $$31.399952$$ | $$0.000002\%$$ |

- **常规工况**：机房温度远低于 $$26.5^\circ\mathrm{C}$$ 围栏（$$T_{\mathrm{zone}} < 26.5$$，松弛约束），由互补松弛必有热乘子为 0，故 $$\nu_0^{\mathrm{heat}} = 0$$，影子价格仅保留第 ① 项（供电与制冷增量成本）。
- **临界触线**：机房温度压线 $$T_{\mathrm{zone},0} = 26.5^\circ\mathrm{C}$$，$$s_0 = 0$$ 未违约但热约束打紧，$$\nu_0^{\mathrm{heat}} = 0.1682 > 0$$ 自动激活，影子价格上涨约 38%，提前将“被迫提前强冷”的隐性代价反馈给上层。
- **过热应急**：被迫启用应急松弛 $$s_0 > 0$$，由对 $$s_0$$ 的梯度平衡条件 $$\frac{\partial L}{\partial s_0} = 1000 - \mu^{\mathrm{th}} = 0$$ 得单步热乘子为 $$1000\ \mathrm{USD/}^\circ\mathrm{C}$$，经一阶 RC 热惯性（$$\alpha = 0.6$$）跨步累积为 $$1000 \times (1 + 0.6 + 0.6^2) = 1960\ \mathrm{USD/}^\circ\mathrm{C}$$，影子价格飙升百倍，强力阻止上层继续派单。
- **有限差分验证（$$\epsilon = 0.02\ \mathrm{kW}$$）**：直接校验影子价格作为局部一阶边际导数的数值精度，三种工况相对误差均小于 $$0.0004\%$$。

---

## 四、影子价格在上层 PPO 中的应用（对接 Word 附录 B）

上层拿到各站点的 $$\mathrm{shadow\_price}$$（在附录 B 中记为 $$\pi_{j,t}$$）后，直接作用于两处：

1. **输入上层观测状态**：让 PPO 实时感知各站点真实的边际供电制冷代价与热安全拥堵预警；
2. **计算任务级反事实生命周期优势 $$A_i^{\mathrm{life}}$$**：

$$A_i^{\mathrm{life}} = C_i^{\mathrm{base}}(s_{t_0, i}) - \left(C_i^{\mathrm{disp}} + \beta_{\mathrm{SLA}}\mathbb{I}_{\mathrm{viol}, i}\right)$$

其中 $$C_i^{\mathrm{base}}(s_{t_0, i}) = \pi_{\mathrm{origin}, t_0}\cdot E_{\mathrm{IT}, i}$$ 为原地立即执行的基线 KKT 成本，$$C_i^{\mathrm{disp}} = C_i^{\mathrm{tx,total}} + \pi_{j, t_{\mathrm{exec}}}\cdot E_{\mathrm{IT}, i}$$ 为实际调度至站点 $$j$$ 的估计成本，最终按 $$0.7\hat{A}_i^{\mathrm{life}} + 0.3\hat{A}_t^{\mathrm{step}}$$ 混合更新上层 PPO。
