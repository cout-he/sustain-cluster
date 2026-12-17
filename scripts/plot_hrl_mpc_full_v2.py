"""Draw the HRL-MPC Full v2 figure for a two-column paper (180 mm wide)."""
from pathlib import Path
import os

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, PathPatch
from matplotlib.path import Path as MplPath

OUT = Path(__file__).resolve().parents[1] / "assets" / "figures"
FONT = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
W, H = 1620, 762
U = 180 / 25.4 * 72 / W
INK, TEXT = "#142F46", "#263D50"
NAVY, BLUE, SKY = "#204F80", "#346DA4", "#E2EEFA"
GREEN, TEAL, MINT = "#09665F", "#14847B", "#DBF2EF"
GOLD, PALE = "#A94D12", "#FFF2E5"
GREY = "#597084"
DASH = (0, (3.0, 2.1))
mpl.rcParams.update({"pdf.fonttype":42, "svg.fonttype":"path", "mathtext.fontset":"stix",
                     "svg.hashsalt":"hrl-mpc-full-v2", "axes.unicode_minus":False})

def box(x,y,w,h,fill,stroke="none",lw=2,r=12):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fill,ec=stroke,lw=lw*U))

def line(pts,c=INK,lw=3,ds="-"):
    ax.plot(*zip(*pts),color=c,lw=lw*U,ls=ds,solid_capstyle="round",
            solid_joinstyle="round",dash_capstyle="butt",zorder=1)

def dot(x,y,r,c,edge="none",lw=2):
    ax.add_patch(Circle((x,y),r,fc=c,ec=edge,lw=lw*U))

def poly(pts,fill,stroke="none",lw=2):
    ax.add_patch(Polygon(pts,closed=True,fc=fill,ec=stroke,lw=lw*U,joinstyle="round"))

def arrow(pts,c=INK,dashed=False,lw=3.4,size=16):
    x,y=pts[-1]
    a,b=pts[-2]
    d=((x-a)**2+(y-b)**2)**0.5
    u,v=(x-a)/d*size,(y-b)/d*size
    line(pts[:-1]+[(x-0.80*u,y-0.80*v)],c,lw,DASH if dashed else "-")
    poly([(x,y),(x-u-v*.49,y-v+u*.49),(x-u+v*.49,y-v-u*.49)],c)

def label(x,y,s,fs=26,c=TEXT,bold=False,angle=0,limit=None):
    cn=any('\u4e00' <= ch <= '\u9fff' for ch in s)
    name=("msyhbd.ttc" if bold else "msyh.ttc") if cn else ("arialbd.ttf" if bold else "arial.ttf")
    fp=FontProperties(fname=FONT/name,size=fs*U) if (FONT/name).exists() else FontProperties(
        family="Noto Sans CJK SC" if cn else "DejaVu Sans",weight="bold" if bold else "normal",size=fs*U)
    artist=ax.text(x,y,s,color=c,fontproperties=fp,ha="center",va="center",rotation=angle)
    if limit:
        widths.append((artist,limit))

def servers(x,y):
    # Five sites, each with two rack units.
    line([(x-100,y+18),(x-100,y+31),(x+100,y+31),(x+100,y+18)],BLUE,2.5)
    for i in range(-2,3):
        a=x+50*i
        line([(a,y+17),(a,y+31)],BLUE,2.5)
        dot(a,y+31,3.7,NAVY)
        for j in range(2):
            b=y-26+23*j
            box(a-19,b,38,19,SKY,NAVY,2.5,3)
            dot(a-10,b+9.5,2.7,BLUE)
            line([(a-1,b+9.5),(a+11,b+9.5)],NAVY,2.5)

def actor(x,y):
    # A shared policy network followed by a feasibility mask.
    nodes=[[(x-111,y+j) for j in (-26,0,26)],[(x-65,y+j) for j in (-33,-11,11,33)],
           [(x-19,y+j) for j in (-20,20)]]
    for left,right in zip(nodes,nodes[1:]):
        for a in left:
            for b in right:
                line([a,b],"#769DC1",1.7)
    for i,layer in enumerate(nodes):
        for a,b in layer:
            dot(a,b,7.1,"white" if i!=1 else BLUE,NAVY,2.4)
    arrow([(x+1,y),(x+38,y)],NAVY,lw=2.7,size=11)
    for j in range(6):
        a,b=x+63+(j%3)*27,y-14+28*(j//3)
        off=j in (1,5)
        box(a-11,b-11,22,22,"#F1F4F7" if off else SKY,"#8496A8" if off else BLUE,2,3)
        if off:
            for n in [-1,1]:
                line([(a-5,b-5*n),(a+5,b+5*n)],GREY,2.3)
        else:
            line([(a-6,b),(a-1,b+5),(a+6,b-5)],NAVY,2.5)

def training(x,y):
    for a,sub,col in [(x-94,r"$\widehat{A}^{\mathrm{life}}_i$",GOLD),
                      (x+94,r"$\widehat{A}^{\mathrm{GAE}}_t$",NAVY)]:
        label(a,y-2,sub,37,col)
    arrow([(x-53,y),(x-19,y)],GOLD,lw=2.8,size=11)
    arrow([(x+53,y),(x+19,y)],NAVY,lw=2.8,size=11)
    dot(x,y,17,"white",NAVY,2.8)
    line([(x-9,y),(x+9,y)],NAVY,2.7)
    line([(x,y-9),(x,y+9)],NAVY,2.7)

def horizon(x,y):
    for k in range(16):
        a=x-119+15*k
        box(a,y+4,12,23,TEAL if k==0 else MINT,GREEN if k==0 else TEAL,1.5,1.1)
    arrow([(x-112,y-2),(x-112,y-21),(x+114,y-21)],GREEN,lw=2.6,size=12)

def lp(x,y):
    # A supporting line at an optimal vertex of a convex feasible region.
    arrow([(x-81,y+31),(x+91,y+31)],GREEN,lw=2.6,size=10)
    arrow([(x-72,y+39),(x-72,y-41)],GREEN,lw=2.6,size=10)
    poly([(x-55,y+19),(x-55,y-9),(x-7,y-32),(x+44,y-14),(x+64,y+19)],MINT,TEAL,2.8)
    line([(x+3,y-45),(x+92,y+22)],GOLD,2.8,(0,(2.2,2)))
    dot(x+44,y-14,6.3,GOLD)

def actuators(x,y):
    import math
    a=x-65
    dot(a,y,35,"white",GREEN,2.7)
    for k in range(3):
        t=math.tau*k/3
        pts=[(a+i*math.cos(t)-j*math.sin(t),y+i*math.sin(t)+j*math.cos(t))
             for i,j in [(0,0),(-29,-12),(-11,-36),(6,-26),(17,-19),(1,-12),(0,0)]]
        ax.add_patch(PathPatch(MplPath(pts,[1,4,4,4,4,4,4]),fc=TEAL,ec="none"))
    dot(a,y,6,"white",GREEN,2.4)
    box(x+21,y-23,76,46,"white",GREEN,3,5)
    box(x+97,y-10,7,20,GREEN,r=2)
    for k in range(4):
        box(x+28+16*k,y-16,13,32,TEAL if k<3 else MINT,r=1.5)

def render(zh):
    global ax,widths
    widths=[]
    fig=plt.figure(figsize=(W*U/72,H*U/72),dpi=200,facecolor="white")
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.axis("off")
    def tr(a,b): return a if zh else b

    for y,shade,col,word,eng in [(12,"#F0F5FB",NAVY,"上层调度","Scheduling"),
                                  (470,"#EDF7F6",GREEN,"下层控制","Site control")]:
        box(12,y,1596,280,shade,r=15)
        box(12,y,69,280,col,r=11)
        if zh:
            for i,ch in enumerate(word):
                label(46.5,y+76+43*i,ch,31,"white",True)
        else:
            label(46.5,y+140,eng,31,"white",True,90)
        for x in (109,640,1171):
            box(x,y+18,409,244,"white","#A3BAD2" if y==12 else "#94C5BF",2,10)

    def node(x,y,graphic,head,body,detail,math=False):
        color=NAVY if y<300 else GREEN
        graphic(x,y+57)
        label(x,y+125,head,31,color,True,limit=387)
        label(x,y+172,body,26,limit=384)
        label(x,y+211,detail,30 if math else 26,GOLD if math else TEXT,limit=384)
    node(313.5,30,servers,tr("任务与站点状态","Task and site states"),
         tr("任务需求与截止时间","Resource needs and deadlines"),
         tr("可用容量与跨站传输成本","Capacity and transfer costs"))
    node(844.5,30,actor,tr("共享 PPO 策略","Shared PPO actor"),
         tr("可行性掩码与虚拟资源预留","Action mask and reservations"),
         tr("逐任务选择站点或推迟执行","Route to one of 5 sites or defer"))
    node(1375.5,30,training,tr("PPO 策略更新","PPO policy update"),
         tr("任务级信用分配与步级 GAE","Task credit and step-level GAE"),
         r"$A_{t,i}=0.7\,\widehat{A}^{\mathrm{life}}_{i}+0.3\,\widehat{A}^{\mathrm{GAE}}_{t}$",True)
    node(313.5,488,horizon,tr("滚动预测","Rolling forecasts"),
         tr("IT 负载、电价、碳强度与气象","Load, price, CO$_2$ intensity, weather"),
         tr("16 步 × 15 分钟（4 小时）","16 steps × 15 min (4 h)"))
    node(844.5,488,lp,tr("逐站点凸 MPC","Per-site convex MPC"),
         tr("温度与储能约束下的成本最小化","Thermal and storage constraints"),
         r"$\pi_{j,t}=\partial J^{\star}_{j,t}/\partial E^{\mathrm{IT}}_{j,0}$",True)
    node(1375.5,488,actuators,tr("执行首步控制","First control action"),
         tr("制冷温度设定与电池充放电","Cooling setpoint, battery power"),
         tr("更新站点状态并结算成本","Update states and record costs"))
    arrow([(519,152),(638,152)],NAVY)
    arrow([(1050,116),(1169,116)],GREY,True)
    arrow([(1170,202),(1051,202)],GREY,True)
    label(1110,90,tr("轨迹","Rollout"),24,GREY)
    label(1110,176,tr("更新","Update"),24,GREY)
    arrow([(519,610),(638,610)],GREEN)
    arrow([(1050,610),(1169,610)],GREEN)

    # The two price channels share the same MPC sensitivity. Training is dashed.
    arrow([(698,487),(698,380),(272,380),(272,276)],GOLD)
    arrow([(990,487),(990,380),(1244,380),(1244,276)],GOLD,True)
    arrow([(844,275),(844,486)],NAVY)
    arrow([(1494,487),(1494,276)],GREY,True)
    label(482,348,tr("KKT 影子价格","KKT shadow price")+r" $\pi_{j,t}$",28,GOLD,True)
    label(156,341,tr("下一步观测","Next state"),25,GOLD,True)
    label(156,382,r"$s_{t+1}$",32,GOLD)
    label(482,414,tr("电池荷电状态与热裕度","Battery SoC and thermal margin"),25)
    label(1116,348,tr("KKT 影子价格","Shadow price")+r" $\pi_{j,t}$",26,GOLD,True)
    label(1116,413,tr("估算任务成本","Task cost estimates"),24,TEXT)
    for x,txt,col in [(844,tr("各站 IT 负载","Site IT load"),NAVY),(1494,tr("成本与 SLA 违约","Cost and SLA"),GREY)]:
        box(x-101,354,202,52,"white",r=0)
        label(x,380,txt,25,col,True,limit=202)

    fig.canvas.draw()
    for artist,limit in widths:
        ratio=artist.get_window_extent().width/(limit*U*fig.dpi/72)
        if ratio>1:
            artist.set_fontsize(artist.get_fontsize()/ratio)
    name=OUT / ("HRL-MPC-Full-v2-"+("ZH" if zh else "EN"))
    for fmt in ("pdf","svg","png"):
        fig.savefig(name.with_suffix("."+fmt),dpi=600,facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    for zh in (True,False):
        render(zh)
