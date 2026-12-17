"""Plot and summarize the controller audit. Run after all four experiment scripts."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cooling_audit_curves import models, configs, OUT, CoolingPlant


def bounds():
    df = pd.read_csv(OUT / "E4_bounds.csv")
    assert len(df) == 80 and (df.lower_usd>0).all()
    assert (df.filter(regex="slack").abs().to_numpy()<1e-6).all()
    feasible = df[["reference_usd", "pwl10_usd", "affine_usd", "split10_usd"]].min(axis=1)
    rows = []
    for name in ["affine","pwl10","split10"]:
        val = df[name+"_usd"]
        lo = 100*(val / feasible-1)
        hi = 100*(val / df.lower_usd-1)
        assert (lo <= hi+1e-5).all()
        rows.append(dict(model=name,n=len(df),timeout=int((df.mip_status==1).sum()),
                         mean_lo=lo.mean(),mean_hi=hi.mean(),median_lo=lo.median(),median_hi=hi.median(),
                         max_lo=lo.max(),max_hi=hi.max(),over_5pct_min=(lo>5).sum(),
                         aggregate_lo=100*(val.sum()/feasible.sum()-1),
                         aggregate_hi=100*(val.sum()/df.lower_usd.sum()-1)))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "E4_gap_intervals.csv", index=False, float_format="%.6f")
    print(table.to_string(index=False))


def chart():
    p = CoolingPlant(configs()[1])
    eq = p.equipment(24.)
    limit = p.limit(eq)
    q = np.linspace(0,limit,2001)
    curves = {key: value for key,value,_ in models(p,eq,q)}
    actual = p.power(q,eq)[0]
    cutoff = eq[0]*p.min_plr
    plt.rcParams.update({"font.size":11,"font.family":"DejaVu Sans","axes.spines.top":False,
                         "axes.spines.right":False, "axes.edgecolor":"#94a3b8","text.color":"#142a40"})
    fig, axes = plt.subplots(1,2,figsize=(11.5,4.8))
    fig.subplots_adjust(left=.075,right=.975,bottom=.23,top=.77,wspace=.22)
    fig.text(.075,.91,"Cooling power at DC1",fontsize=18,weight="bold")
    fig.text(.075,.844,"Wet bulb 24 °C    /    9% minimum PLR    /    No water-side free cooling",color="#475569")
    for ax, xmax, ymax in zip(axes, (limit,135), (175,68)):
        ax.set_xlim(0,xmax)
        ax.set_ylim(0,ymax)
        ax.axvspan(0,cutoff,color="#E7F0F7")
        ax.axvline(cutoff,ls=":",lw=1,color="#426280")
        ax.grid(axis="y",color="#dbe3ec",lw=.6)
        ax.plot(q,actual,color="#102C46",lw=3.8,label="Nonlinear simulation")
        ax.plot(q,curves["affine"],color="#B1452B",lw=1.9,ls="--",label="Single fitted line")
        ax.plot(q,curves["hull10"],color="#7254aa",lw=2.1,ls="-.",label="Discrete lower hull")
        ax.plot(q,curves["normal10"],color="#079782",lw=1.8,ls=(0,(4,2)),label="Normal 10-segment extension")
        ax.set_xlabel("Cooling load (kW thermal)")
    axes[0].set_ylabel("HVAC electricity (kW)")
    axes[1].text(3,61,"Cycling",color="#426280")
    axes[1].text(74,61,"Normal",color="#426280")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",ncol=4,frameon=False,fontsize=10)
    fig.savefig(OUT / "cooling_curves.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    bounds()
    chart()
