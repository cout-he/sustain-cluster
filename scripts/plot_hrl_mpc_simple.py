"""Generate a clean, concise, large-font presentation-ready HRL-MPC diagram (Chinese PNG + PDF)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "研究思路"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_card(ax, x, y, w, h, title, body="", *, fc="#FFFFFF", ec="#2B5B84", lw=1.7,
              header_h=None, header_fc=None, title_color="#102A43", body_color="#243B53",
              title_size=12.0, body_size=10.4, radius=0.014, align="center", zorder=3, linespacing=1.45):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.003,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(box)

    if header_h and header_fc:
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
            tx = x + w * 0.5 if align == "center" else x + 0.013
            ax.text(
                tx, y + (h - header_h) * 0.48, body,
                ha=align, va="center", fontsize=body_size, color=body_color,
                linespacing=linespacing, zorder=zorder + 1,
            )
    else:
        if body:
            ax.text(
                x + w * 0.5, y + h * 0.70, title,
                ha="center", va="center", fontsize=title_size, fontweight="bold",
                color=title_color, zorder=zorder + 1,
            )
            tx = x + w * 0.5 if align == "center" else x + 0.013
            ax.text(
                tx, y + h * 0.28, body,
                ha=align, va="center", fontsize=body_size, color=body_color,
                linespacing=linespacing, zorder=zorder + 1,
            )
        else:
            ax.text(
                x + w * 0.5, y + h * 0.5, title,
                ha="center", va="center", fontsize=title_size, fontweight="bold",
                color=title_color, zorder=zorder + 1,
            )


def draw_arrow(ax, p1, p2, *, color="#2B5B84", lw=2.4, ls="-", mscale=18, zorder=6):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=0.58,head_width=0.34",
        mutation_scale=mscale,
        linewidth=lw,
        linestyle=ls,
        color=color,
        zorder=zorder,
    )
    ax.add_patch(arr)


def render_clean_diagram():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(15.2, 9.0), dpi=300)
    ax.set_xlim(-0.005, 1.022)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Main Title
    ax.text(
        0.492, 0.966,
        "分层强化学习与物理凸优化协同调度框架（HRL-MPC）",
        ha="center", va="center", fontsize=17.5, fontweight="bold", color="#102A43",
    )

    # =========================================================================
    # TIER 1: UPPER LAYER (State -> RL Agent -> Action)
    # =========================================================================
    upper_bg = FancyBboxPatch(
        (0.012, 0.545), 0.956, 0.388,
        boxstyle="round,pad=0.003,rounding_size=0.018",
        facecolor="#F2F6FC", edgecolor="#2B5B84", linewidth=2.0, zorder=1,
    )
    ax.add_patch(upper_bg)
    ax.text(
        0.028, 0.910,
        "上层：跨地域时空算力调度（多任务强化学习 PPO）",
        ha="left", va="center", fontsize=12.8, fontweight="bold", color="#1D4E78", zorder=2,
    )

    # Left Column: State Inputs (wider for crisp large fonts)
    state_frame = FancyBboxPatch(
        (0.026, 0.562), 0.440, 0.324,
        boxstyle="round,pad=0.003,rounding_size=0.014",
        facecolor="#FFFFFF", edgecolor="#3A7CA5", linewidth=1.6, zorder=2,
    )
    ax.add_patch(state_frame)
    state_hdr = FancyBboxPatch(
        (0.026, 0.840), 0.440, 0.046,
        boxstyle="round,pad=0.003,rounding_size=0.014",
        facecolor="#2B5B84", edgecolor="#2B5B84", linewidth=1.2, zorder=3,
    )
    ax.add_patch(state_hdr)
    ax.text(0.246, 0.863, "状态输入（State）", ha="center", va="center",
            fontsize=11.8, fontweight="bold", color="#FFFFFF", zorder=4)

    # 4 compact large-font sub-cards inside State Input
    sub_items = [
        ("时间信息", "当前时刻、月份（周期编码）", "#F8FAFC", "#CBD5E1", "#1E3A5F"),
        ("当前任务信息", "来源机房、CPU/GPU/内存、时长、SLA 余量、数据量", "#F8FAFC", "#CBD5E1", "#1E3A5F"),
        ("5 机房常规状态", "剩余算力/排队、传输费与延迟、当前及未来 4h 电价/碳强", "#F8FAFC", "#CBD5E1", "#1E3A5F"),
        ("下层物理反馈", "实时算力报价（影子价格 $\\pi_{j,t}$）、SoC、距 27°C 热裕度", "#FDECE8", "#C84B31", "#9B2C1B"),
    ]
    sub_y = [0.777, 0.710, 0.643, 0.573]
    sub_h = [0.052, 0.055, 0.055, 0.058]
    for (label, desc, sfc, sec, lcol), sy, sh in zip(sub_items, sub_y, sub_h):
        sub = FancyBboxPatch(
            (0.038, sy), 0.416, sh,
            boxstyle="round,pad=0.002,rounding_size=0.008",
            facecolor=sfc, edgecolor=sec, linewidth=1.2 if sec == "#CBD5E1" else 1.7, zorder=4,
        )
        ax.add_patch(sub)
        ax.text(0.049, sy + sh * 0.68, label, ha="left", va="center",
                fontsize=10.4, fontweight="bold", color=lcol, zorder=5)
        ax.text(0.049, sy + sh * 0.26, desc, ha="left", va="center",
                fontsize=9.4, color="#243B53" if sec == "#CBD5E1" else "#7B241C", zorder=5)

    # Center: Clean RL Agent Core Box
    draw_card(
        ax, 0.506, 0.625, 0.174, 0.200,
        "上层调度策略\n（PPO 智能体）",
        "联合权衡电费、碳排、\n传输费与 SLA 约束",
        fc="#EBF4FF", ec="#1D4E78", lw=2.1,
        title_color="#102A43", body_color="#243B53",
        title_size=12.4, body_size=10.0, align="center", linespacing=1.42,
    )

    # Right: Action Output Box (SINGLE unified 6-way choice: {Defer, DC1..DC5})
    draw_card(
        ax, 0.720, 0.618, 0.236, 0.214,
        "调度动作输出（Action）",
        "每任务 6 选 1 单一离散动作：\n"
        "$a \\in \\{\\mathrm{Defer},\\; \\mathrm{DC}_1,\\; \\mathrm{DC}_2,$\n"
        "$\\quad\\quad\\; \\mathrm{DC}_3,\\; \\mathrm{DC}_4,\\; \\mathrm{DC}_5\\}$\n"
        "（推迟等待 或 派往某机房）",
        fc="#FFFFFF", ec="#2B5B84", lw=1.8,
        header_h=0.046, header_fc="#2B5B84",
        title_size=11.6, body_size=10.1, align="center", linespacing=1.45,
    )

    # Upper Layer Flow Arrows
    draw_arrow(ax, (0.470, 0.725), (0.502, 0.725), color="#2B5B84", lw=2.6)
    draw_arrow(ax, (0.684, 0.725), (0.716, 0.725), color="#2B5B84", lw=2.6)

    # =========================================================================
    # MIDDLE CROSS-LAYER COUPLING BAND (y = 0.436 to 0.545) -- ZERO CROSSING!
    # =========================================================================
    bus_y = 0.491

    # 1. Upward Physical Feedback Arrow: from L3 top-left (x=0.728) -> bus_y -> left to State (x=0.246) -> up into "下层物理反馈"
    ax.plot([0.728, 0.728, 0.246], [0.398, bus_y, bus_y], color="#C84B31", lw=2.8, zorder=5)
    draw_arrow(ax, (0.246, bus_y), (0.246, 0.570), color="#C84B31", lw=2.8, mscale=19)
    ax.text(
        0.487, bus_y,
        "上行物理反馈：KKT 影子价格 $\\pi_{j,t}$ + 电池 SoC + 热裕度",
        ha="center", va="center", fontsize=10.3, fontweight="bold", color="#9B2C1B", zorder=8,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FDECE8", edgecolor="#C84B31", lw=1.4),
    )

    # 2. Downward Dispatch Arrow: straight down from Action Output (x=0.870) into Lower Layer border
    draw_arrow(ax, (0.870, 0.614), (0.870, 0.440), color="#2B5B84", lw=2.8, mscale=19)
    ax.text(
        0.870, 0.491,
        "下行分配：任务流\n$\\rightarrow$ IT 负载 $P_{\\mathrm{IT},j,t}$",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1D4E78", zorder=8,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#E8F1FA", edgecolor="#2B5B84", lw=1.2),
    )

    # =========================================================================
    # TIER 2: LOWER LAYER (3 Clean Modules)
    # =========================================================================
    lower_bg = FancyBboxPatch(
        (0.012, 0.166), 0.956, 0.270,
        boxstyle="round,pad=0.003,rounding_size=0.018",
        facecolor="#EFF8F4", edgecolor="#1B7837", linewidth=2.0, zorder=1,
    )
    ax.add_patch(lower_bg)
    ax.text(
        0.028, 0.416,
        "下层：逐站点物理安全凸优化（Per-DC Convex MPC，未来 4h 滚动优化）",
        ha="left", va="center", fontsize=12.4, fontweight="bold", color="#145A32", zorder=2,
    )

    # Module L1: Convex Hull HVAC Proxy
    draw_card(
        ax, 0.026, 0.184, 0.266, 0.212,
        "1. 凸包暖通功耗代理",
        "• 分段凸包线性拟合制冷功耗\n• 设定温 $T_{\\mathrm{set}} \\in [18.0, 26.5]^\\circ\\mathrm{C}$\n• 代理误差 MAE 仅 0.176%",
        fc="#FFFFFF", ec="#2E8B57", lw=1.6,
        header_h=0.044, header_fc="#1B7837",
        title_size=11.3, body_size=9.9, align="left", linespacing=1.48,
    )

    # Module L2: Thermal Hard Constraint + Continuous BESS
    draw_card(
        ax, 0.326, 0.184, 0.340, 0.212,
        "2. 热安全硬约束 + 连续储能优化",
        "• 区域温度 $T_{\\mathrm{zone}} \\leq 26.5^\\circ\\mathrm{C}$（全程 0 过热）\n• 电池 SoC $\\in [0.10, 0.90]$ 峰谷套利\n• 最小化 4h 电费 + 碳成本 + 折旧",
        fc="#FFFFFF", ec="#2E8B57", lw=1.6,
        header_h=0.044, header_fc="#1B7837",
        title_size=11.3, body_size=9.9, align="left", linespacing=1.48,
    )

    # Module L3: KKT Shadow Price Extraction
    draw_card(
        ax, 0.700, 0.184, 0.256, 0.212,
        "3. KKT 影子价格提取",
        "• 由凸规划对偶乘子解析求解\n• 融合电价、碳强、制冷与热压\n• 输出边际算力报价 $\\pi_{j,t}$",
        fc="#FFF9F5", ec="#C84B31", lw=1.7,
        header_h=0.044, header_fc="#C84B31",
        title_size=11.3, body_size=9.9, align="left", linespacing=1.48,
    )

    # Arrows between the 3 Lower Modules
    draw_arrow(ax, (0.296, 0.290), (0.322, 0.290), color="#1B7837", lw=2.3)
    draw_arrow(ax, (0.670, 0.290), (0.696, 0.290), color="#C84B31", lw=2.3)

    # =========================================================================
    # TIER 3: PHYSICAL PLANT (Clean Bottom Bar)
    # =========================================================================
    draw_card(
        ax, 0.012, 0.018, 0.956, 0.098,
        "多数据中心校准物理环境（5 个跨区域站点 × 15 min 闭环执行）",
        "执行任务路由、空调设定温 $T_{\\mathrm{set}}^*$ 与电池充放电 $P_{\\mathrm{BESS}}^*$   $\\rightarrow$   结算电费、传输费、碳排与 SLA 奖励 $r_t$",
        fc="#F7F9FA", ec="#52606D", lw=1.7,
        header_h=0.038, header_fc="#3E4C59",
        title_size=11.4, body_size=10.1, align="center",
    )

    # Plant <-> Lower Layer Arrows
    draw_arrow(ax, (0.495, 0.180), (0.495, 0.120), color="#1B7837", lw=2.6, mscale=18)
    ax.text(
        0.509, 0.143, "控制指令 $(T_{\\mathrm{set}}^*,\\, P_{\\mathrm{BESS}}^*)$",
        ha="left", va="center", fontsize=10.0, fontweight="bold", color="#145A32",
    )

    draw_arrow(ax, (0.246, 0.120), (0.246, 0.180), color="#52606D", lw=2.2, mscale=17)
    ax.text(
        0.232, 0.143, "真实机房状态 $(T_{\\mathrm{zone}},\\, \\mathrm{SoC})$",
        ha="right", va="center", fontsize=9.9, color="#3E4C59",
    )

    # Reward feedback arrow along right edge from Plant -> Upper Layer
    ax.plot([0.972, 0.998, 0.998], [0.068, 0.068, 0.892], color="#52606D", lw=2.0, ls="--", zorder=4)
    draw_arrow(ax, (0.998, 0.892), (0.972, 0.892), color="#52606D", lw=2.0, ls="--", mscale=16)
    ax.text(
        0.997, 0.400, "环境奖励 $r_t$（成本 + 碳排 + SLA）",
        ha="center", va="center", rotation=90, fontsize=9.8, fontweight="bold", color="#3E4C59",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none"),
        zorder=6,
    )

    plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    png_path = OUT_DIR / "HRL_MPC_框架图_简洁版.png"
    pdf_path = OUT_DIR / "HRL_MPC_框架图_简洁版.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {png_path} and {pdf_path}")


if __name__ == "__main__":
    render_clean_diagram()
