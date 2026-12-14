"""Generate publication-grade HRL-MPC v2 architecture diagrams (Chinese + English, PNG + PDF)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "研究思路"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, body="", *, fc="#FFFFFF", ec="#2B5B84", lw=1.5,
             title_color="#102A43", body_color="#243B53", title_size=10.0, body_size=8.6,
             radius=0.012, header_h=None, header_fc=None, zorder=3, align="center"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.003,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(box)

    if header_h is not None and header_fc is not None:
        hdr = FancyBboxPatch(
            (x, y + h - header_h), w, header_h,
            boxstyle=f"round,pad=0.003,rounding_size={radius}",
            facecolor=header_fc, edgecolor=ec, linewidth=lw, zorder=zorder + 0.5,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w * 0.5, y + h - header_h * 0.5, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color="#FFFFFF", zorder=zorder + 1,
        )
        if body:
            tx = x + w * 0.5 if align == "center" else x + 0.012
            ax.text(
                tx, y + (h - header_h) * 0.49, body,
                ha=align, va="center", fontsize=body_size, color=body_color,
                linespacing=1.40, zorder=zorder + 1,
            )
    else:
        if body:
            ax.text(
                x + w * 0.5, y + h * 0.75, title,
                ha="center", va="center", fontsize=title_size, fontweight="bold",
                color=title_color, zorder=zorder + 1,
            )
            tx = x + w * 0.5 if align == "center" else x + 0.012
            ax.text(
                tx, y + h * 0.34, body,
                ha=align, va="center", fontsize=body_size, color=body_color,
                linespacing=1.36, zorder=zorder + 1,
            )
        else:
            ax.text(
                x + w * 0.5, y + h * 0.5, title,
                ha="center", va="center", fontsize=title_size, fontweight="bold",
                color=title_color, zorder=zorder + 1,
            )


def draw_arrow(ax, p1, p2, *, color="#2B5B84", lw=2.0, rad=0.0, ls="-", zorder=5, mscale=16):
    arr = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=0.58,head_width=0.34",
        mutation_scale=mscale,
        linewidth=lw,
        linestyle=ls,
        color=color,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_badge(ax, x, y, text, *, fc="#C84B31", tc="#FFFFFF", size=8.0, zorder=8):
    ax.text(
        x, y, text, ha="center", va="center", fontsize=size, fontweight="bold",
        color=tc, zorder=zorder,
        bbox=dict(boxstyle="round,pad=0.26,rounding_size=0.22", facecolor=fc, edgecolor="none"),
    )


def render_diagram(lang: str = "zh"):
    is_zh = lang == "zh"
    if is_zh:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(15.0, 9.0), dpi=300)
    ax.set_xlim(-0.005, 1.018)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Main Title
    main_title = (
        "双向 KKT 影子价格耦合的分层强化学习—物理凸优化协同调度框架（HRL-MPC）"
        if is_zh
        else "Bidirectional KKT Shadow-Price Coupled HRL-MPC Framework for Multi-Datacenter Scheduling"
    )
    sub_title = (
        "创新点 1：时空算力与制冷/储能物理安全分层解耦（0 热违约）   |   创新点 2：下层 KKT 影子价格双向耦合（前向感知 + 反向任务级信用分解）"
        if is_zh
        else "Innovation 1: Physics-Safe Decoupling (Zero Thermal Violations)   |   Innovation 2: Bidirectional KKT Shadow-Price Coupling (Forward Sensing + Backward Credit Decomposition)"
    )
    ax.text(0.495, 0.972, main_title, ha="center", va="center", fontsize=14.4, fontweight="bold", color="#102A43")
    ax.text(0.495, 0.942, sub_title, ha="center", va="center", fontsize=9.3, color="#486581")

    # =========================================================================
    # TIER 1: UPPER LAYER (Multi-Task RL)
    # =========================================================================
    upper_bg = FancyBboxPatch(
        (0.015, 0.595), 0.955, 0.322,
        boxstyle="round,pad=0.003,rounding_size=0.016",
        facecolor="#F2F6FC", edgecolor="#2B5B84", linewidth=1.8, zorder=1,
    )
    ax.add_patch(upper_bg)
    ax.text(
        0.030, 0.898,
        "上层：跨地域多任务时空算力调度（Upper Layer: Multi-Task PPO，15 min 步长）"
        if is_zh else
        "Upper Layer: Geo-Temporal Multi-Task Workload Scheduling (Multi-Task PPO, 15-min Step)",
        ha="left", va="center", fontsize=10.6, fontweight="bold", color="#1D4E78", zorder=2,
    )

    # Box U1: State & Workload Observation
    draw_box(
        ax, 0.030, 0.614, 0.268, 0.262,
        "任务流与多站点状态构造" if is_zh else "Task Stream & Cluster State",
        (
            "• 并发异构任务流（~140 任务/步）\n"
            "  CPU / GPU / 内存 / 带宽 / 截止期\n"
            "• 跨区传输代价矩阵（费用 + 延迟 + 碳）\n"
            "• 未来 4h 电网电价与碳强趋势\n"
            "• 下层物理反馈：影子价格 $\\pi_{j,t}$、\n"
            "  电池 SoC、热裕度、单任务相对成本"
        ) if is_zh else (
            "• Concurrent tasks (~140 tasks/step)\n"
            "  CPU / GPU / Mem / Bandwidth / SLA\n"
            "• Inter-DC TX matrix (fee, delay, CO$_2$)\n"
            "• 4h grid electricity price & CI trends\n"
            "• Lower feedback: shadow price $\\pi_{j,t}$,\n"
            "  SoC, thermal margin, relative task cost"
        ),
        fc="#FFFFFF", ec="#3A7CA5", header_h=0.044, header_fc="#2B5B84",
        title_size=9.8, body_size=8.4, align="left",
    )

    # Box U2: Masked Sequential Actor + Virtual Reservation
    draw_box(
        ax, 0.348, 0.614, 0.285, 0.262,
        "可行域掩码策略网络 + 步内虚拟预扣" if is_zh else "Feasibility-Masked Actor + Virtual Res.",
        (
            "1. 按剩余 SLA 紧急度升序遍历任务 $i$\n"
            "2. 物理可行域掩码：\n"
            "   屏蔽满载/超期站点与不可推迟任务\n"
            "3. 共享 Actor MLP 选择动作：\n"
            "   $a_{t,i} \\in \\{\\mathrm{Defer},\\; \\mathrm{DC}_1,\\dots,\\mathrm{DC}_5\\}$\n"
            "4. 步内实时虚拟预扣容量，防多任务踩踏"
        ) if is_zh else (
            "1. Iterate tasks $i$ by urgency (slack ↑)\n"
            "2. Physical feasibility action mask:\n"
            "   filter full/overdue DCs & unsafe Defer\n"
            "3. Shared Actor MLP selects action:\n"
            "   $a_{t,i} \\in \\{\\mathrm{Defer},\\; \\mathrm{DC}_1,\\dots,\\mathrm{DC}_5\\}$\n"
            "4. Immediate virtual capacity reservation"
        ),
        fc="#FFFFFF", ec="#3A7CA5", header_h=0.044, header_fc="#2B5B84",
        title_size=9.8, body_size=8.4, align="left",
    )

    # Box U3: Bidirectional Credit Decomposition + PPO Update
    draw_box(
        ax, 0.684, 0.614, 0.272, 0.262,
        "任务级影子信用分解 + PPO 更新" if is_zh else "KKT Credit Decomposition + PPO Update",
        (
            "• 精确标定单任务 IT 能耗 $\\Delta E^{\\mathrm{IT}}_{i,j}$\n"
            "• 生命周期反事实优势（无偏基线）：\n"
            "  $A^{\\mathrm{life}}_i = b(s_{t_0,i}) - (c^{\\mathrm{disp}}_i + c_{\\mathrm{sla}}\\mathbb{I}_i)$\n"
            "• 融合步级 Critic GAE 优势：\n"
            "  $\\hat{A}_{t,i} = w\\,\\tilde{A}^{\\mathrm{life}}_i + (1-w)\\,\\hat{A}^{\\mathrm{step}}_t$\n"
            "• 逐任务 $1/k_t$ 归一化 PPO-Clip 解耦更新"
        ) if is_zh else (
            "• Calibrated per-task IT energy $\\Delta E^{\\mathrm{IT}}_{i,j}$\n"
            "• Unbiased KKT lifecycle advantage:\n"
            "  $A^{\\mathrm{life}}_i = b(s_{t_0,i}) - (c^{\\mathrm{disp}}_i + c_{\\mathrm{sla}}\\mathbb{I}_i)$\n"
            "• Blended with step-level Critic GAE:\n"
            "  $\\hat{A}_{t,i} = w\\,\\tilde{A}^{\\mathrm{life}}_i + (1-w)\\,\\hat{A}^{\\mathrm{step}}_t$\n"
            "• Per-task $1/k_t$ normalized PPO-Clip"
        ),
        fc="#FFF9F5", ec="#C84B31", header_h=0.044, header_fc="#C84B31",
        title_size=9.8, body_size=8.3, align="left",
    )
    draw_badge(ax, 0.880, 0.898, "创新点 2 · 反向精准算账" if is_zh else "Innov. 2 · Backward Credit", fc="#C84B31", size=8.0)

    # Internal Upper Layer Arrows
    draw_arrow(ax, (0.302, 0.745), (0.344, 0.745), color="#2B5B84", lw=2.2)
    draw_arrow(ax, (0.637, 0.775), (0.680, 0.775), color="#2B5B84", lw=2.0)
    draw_arrow(ax, (0.680, 0.695), (0.637, 0.695), color="#C84B31", lw=2.0, ls="--")
    ax.text(0.658, 0.798, "轨迹" if is_zh else "Rollout", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#2B5B84")
    ax.text(0.658, 0.672, "梯度" if is_zh else "Grad", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#C84B31")

    # =========================================================================
    # MIDDLE COUPLING BAND (y = 0.480 to 0.595)
    # =========================================================================
    # Downward routing arrow at x=0.455
    draw_arrow(ax, (0.455, 0.610), (0.455, 0.483), color="#2B5B84", lw=2.6, mscale=18)
    ax.text(
        0.440, 0.548,
        "下行决策：各站任务分配\n$\\rightarrow$ 站点 IT 负载 $P_{\\mathrm{IT},j,t}$"
        if is_zh else
        "Downward Dispatch:\nPer-DC IT Load $P_{\\mathrm{IT},j,t}$",
        ha="right", va="center", fontsize=8.5, fontweight="bold", color="#1D4E78", zorder=7,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#E8F1FA", edgecolor="#2B5B84", lw=1.0),
    )

    # Upward Bidirectional Shadow-Price Bus (y=0.522)
    bus_y = 0.522
    # Vertical trunk from L3 up to U3
    ax.plot([0.820, 0.820], [0.439, bus_y], color="#C84B31", lw=2.5, zorder=5)
    draw_arrow(ax, (0.820, bus_y), (0.820, 0.610), color="#C84B31", lw=2.5, mscale=18)
    # Horizontal branch across to U1 (cleanly passes below downward label!)
    ax.plot([0.164, 0.820], [bus_y, bus_y], color="#C84B31", lw=2.2, zorder=4)
    draw_arrow(ax, (0.164, bus_y), (0.164, 0.610), color="#C84B31", lw=2.2, mscale=17)

    # Coupling highlight pill centered cleanly to the right of the downward arrow
    ax.text(
        0.642, bus_y,
        "上行跨层耦合：KKT 影子价格 $\\pi_{j,t}$ + SoC + 热裕度"
        if is_zh else
        "Upward Coupling: KKT Shadow Price $\\pi_{j,t}$ + SoC + Margin",
        ha="center", va="center", fontsize=8.5, fontweight="bold", color="#9B2C1B", zorder=8,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FDECE8", edgecolor="#C84B31", lw=1.2),
    )
    draw_badge(ax, 0.215, 0.568, "前向感知" if is_zh else "Forward Sensing", fc="#C84B31", size=7.8)
    draw_badge(ax, 0.888, 0.568, "反向信用基线" if is_zh else "Credit Baseline", fc="#C84B31", size=7.8)

    # =========================================================================
    # TIER 2: LOWER LAYER (Per-DC Convex LP/MPC)
    # =========================================================================
    lower_bg = FancyBboxPatch(
        (0.015, 0.174), 0.955, 0.305,
        boxstyle="round,pad=0.003,rounding_size=0.016",
        facecolor="#EFF8F4", edgecolor="#1B7837", linewidth=1.8, zorder=1,
    )
    ax.add_patch(lower_bg)
    ax.text(
        0.030, 0.461,
        "下层：逐站点分布式物理安全凸优化（Lower Layer: Per-DC Convex LP/MPC，16 步 / 4h 滚动时域，5 站仅 ~6.6 ms）"
        if is_zh else
        "Lower Layer: Distributed Per-Site Physics-Safe Convex LP/MPC (16-step / 4h Horizon, ~6.6 ms for 5 DCs)",
        ha="left", va="center", fontsize=10.3, fontweight="bold", color="#145A32", zorder=2,
    )
    draw_badge(ax, 0.892, 0.461, "创新点 1 · 零热违约" if is_zh else "Innov. 1 · Zero Thermal Viol.", fc="#1B7837", size=8.0)

    # Box L1: Convex Hull HVAC Proxy
    draw_box(
        ax, 0.030, 0.194, 0.215, 0.244,
        "凸包暖通功耗代理" if is_zh else "Convex Hull HVAC Proxy",
        (
            "• 6 锚点温度分段凸包线性化\n"
            "  $T_{\\mathrm{set}} \\in [18.0, 26.5]^\\circ\\mathrm{C}$\n"
            "• 精确拟合冷机 + 冷却塔功耗\n"
            "• 相对误差 MAE 仅 0.176%\n"
            "• 保持严格线性规划（LP）结构"
        ) if is_zh else (
            "• 6-anchor piecewise convex hull\n"
            "  $T_{\\mathrm{set}} \\in [18.0, 26.5]^\\circ\\mathrm{C}$\n"
            "• Fits chiller + cooling tower kW\n"
            "• Relative proxy MAE = 0.176%\n"
            "• Preserves exact LP convexity"
        ),
        fc="#FFFFFF", ec="#2E8B57", header_h=0.042, header_fc="#1B7837",
        title_size=9.5, body_size=8.2, align="left",
    )

    # Box L2: RC Thermal Hard Constraint & Continuous BESS
    draw_box(
        ax, 0.275, 0.194, 0.376, 0.244,
        "一阶 RC 热动态硬约束 + 连续储能联合优化（HiGHS LP）" if is_zh else "1st-Order RC Thermal Safety + Continuous BESS LP",
        (
            "目标：最小化 4h 电网购电费 + 碳成本(0.30 USD/kg) + 电池折旧\n"
            "• 热安全硬约束：$T_{\\mathrm{zone},k+1} = \\alpha T_{\\mathrm{zone},k} + (1-\\alpha)(T_{\\mathrm{set},k}+\\Delta T_k) \\leq 26.5^\\circ\\mathrm{C}$\n"
            "  （比 $27^\\circ\\mathrm{C}$ 红线收紧 $0.5^\\circ\\mathrm{C}$ 安全裕度，全程 0 过热）\n"
            "• 连续 BESS 约束：$\\mathrm{SoC} \\in [0.10, 0.90]$，功率限幅，0 同刻充放\n"
            "• 因果负载预测：在跑任务已知完工时间 + 历史 EMA（不偷看新任务）"
        ) if is_zh else (
            "Objective: min 4h Grid Elec + Carbon (0.30 USD/kg) + BESS Wear\n"
            "• Hard Thermal Safety: $T_{\\mathrm{zone},k+1} \\leq 26.5^\\circ\\mathrm{C}$ ($0.5^\\circ\\mathrm{C}$ below $27^\\circ\\mathrm{C}$)\n"
            "  Guarantees strictly 0 thermal violations in training & testing\n"
            "• Continuous BESS: $\\mathrm{SoC} \\in [0.10, 0.90]$, zero simultaneous chg/dis\n"
            "• Causal load forecast from running tasks + EMA (no future arrivals)"
        ),
        fc="#FFFFFF", ec="#2E8B57", header_h=0.042, header_fc="#1B7837",
        title_size=9.5, body_size=8.2, align="left",
    )

    # Box L3: Envelope Theorem KKT Dual Extraction
    draw_box(
        ax, 0.681, 0.194, 0.275, 0.244,
        "包络定理精确 KKT 影子价格提取" if is_zh else "Envelope-Theorem KKT Dual Extraction",
        (
            "直接读取 HiGHS 最优对偶乘子：\n"
            "• 功率平衡对偶 $\\lambda_0$（含电池套利）\n"
            "• 多步热约束乘子 $\\mu_{0..H-1}$ 反向传播\n"
            "• 解析边际算力影子价格：\n"
            "  $\\pi_{j,t} = \\frac{\\partial J_j^*}{\\partial P_{\\mathrm{IT},j,t}} = \\lambda_0 \\cdot \\mathrm{mPUE} + \\sum_k \\mu_k \\frac{\\partial T_k}{\\partial P_{\\mathrm{IT}}}$\n"
            "• 相对有限差分最大误差 < 0.0004%"
        ) if is_zh else (
            "Extract exact HiGHS LP dual variables:\n"
            "• Power-balance dual $\\lambda_0$ (incl. BESS)\n"
            "• Multi-step thermal duals $\\mu_{0..H-1}$\n"
            "• Analytic marginal IT shadow price:\n"
            "  $\\pi_{j,t} = \\frac{\\partial J_j^*}{\\partial P_{\\mathrm{IT},j,t}} = \\lambda_0\\,\\mathrm{mPUE} + \\sum_k \\mu_k \\frac{\\partial T_k}{\\partial P_{\\mathrm{IT}}}$\n"
            "• Finite-diff max rel. error < 0.0004%"
        ),
        fc="#FFF9F5", ec="#C84B31", header_h=0.042, header_fc="#C84B31",
        title_size=9.5, body_size=8.1, align="left",
    )

    # Arrows inside Lower Layer
    draw_arrow(ax, (0.249, 0.316), (0.271, 0.316), color="#1B7837", lw=2.0)
    draw_arrow(ax, (0.655, 0.316), (0.677, 0.316), color="#C84B31", lw=2.0)

    # =========================================================================
    # TIER 3: CALIBRATED PHYSICAL PLANT (SustainCluster)
    # =========================================================================
    draw_box(
        ax, 0.015, 0.022, 0.955, 0.108,
        "校准物理多数据中心环境（SustainCluster Calibrated Physics: 5 个跨区域 AWS 机房 × 15 min 闭环执行）"
        if is_zh else
        "Calibrated Multi-Datacenter Physical Plant (SustainCluster: 5 Geo-Distributed AWS Sites × 15-min Closed-Loop)",
        (
            "执行控制：各站任务队列与跨区网络传输 + 空调设定温 $T_{\\mathrm{set},j,t}^*$ + 电池连续充放电 $P_{\\mathrm{chg/dis},j,t}^*$\n"
            "统一碳-经济 1:1 结算（$\\alpha_{\\mathrm{carb}}=0.30$ USD/kgCO$_2$）：电费 + 电池折旧 + 跨区传输费 + (机房+传输)碳成本 + SLA 违约惩罚 $\\rightarrow$ 步级奖励 $r_t$"
        ) if is_zh else (
            "Actuation: Inter-DC task routing & network transit + CRAC setpoint $T_{\\mathrm{set},j,t}^*$ + continuous BESS power $P_{\\mathrm{chg/dis},j,t}^*$\n"
            "Unified 1:1 Carbon-Cost Settlement ($\\alpha_{\\mathrm{carb}}=0.30$ USD/kgCO$_2$): Electricity + BESS Wear + TX Fee + (DC+TX) Carbon + SLA Penalty $\\rightarrow$ Step Reward $r_t$"
        ),
        fc="#F7F9FA", ec="#52606D", lw=1.6, header_h=0.036, header_fc="#3E4C59",
        title_size=9.6, body_size=8.4, align="center",
    )

    # Arrows between Lower Layer and Plant (y = 0.133 to 0.191)
    draw_arrow(ax, (0.465, 0.191), (0.465, 0.133), color="#1B7837", lw=2.4, mscale=17)
    ax.text(
        0.478, 0.156,
        "执行首步最优解 $(T_{\\mathrm{set},0}^*, P_{\\mathrm{chg/dis},0}^*)$"
        if is_zh else
        "Apply 1st-step optimal $(T_{\\mathrm{set},0}^*, P_{\\mathrm{chg/dis},0}^*)$",
        ha="left", va="center", fontsize=8.3, fontweight="bold", color="#145A32",
    )

    draw_arrow(ax, (0.215, 0.133), (0.215, 0.191), color="#52606D", lw=2.0, mscale=16)
    ax.text(
        0.203, 0.156,
        "真实状态更新 $(T_{\\mathrm{zone}}, \\mathrm{SoC})$"
        if is_zh else
        "True plant state $(T_{\\mathrm{zone}}, \\mathrm{SoC})$",
        ha="right", va="center", fontsize=8.2, color="#3E4C59",
    )

    # Step reward r_t feedback along right margin from Plant -> U3
    ax.plot([0.974, 0.996, 0.996], [0.075, 0.075, 0.745], color="#52606D", lw=1.8, ls="--", zorder=4)
    draw_arrow(ax, (0.996, 0.745), (0.960, 0.745), color="#52606D", lw=1.8, ls="--", mscale=15)
    ax.text(
        0.995, 0.405,
        "真实步奖励 $r_t$ 与 SLA 结算" if is_zh else "Realized Step Reward $r_t$ & SLA",
        ha="center", va="center", rotation=90, fontsize=8.1, fontweight="bold", color="#3E4C59",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none"),
        zorder=6,
    )

    plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    png_path = OUT_DIR / "HRL_MPC_v2_框架图_中文.png" if is_zh else OUT_DIR / "HRL_MPC_v2_Architecture_EN.png"
    pdf_path = OUT_DIR / "HRL_MPC_v2_框架图_中文.pdf" if is_zh else OUT_DIR / "HRL_MPC_v2_Architecture_EN.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {png_path} and {pdf_path}")


if __name__ == "__main__":
    render_diagram("zh")
    render_diagram("en")
