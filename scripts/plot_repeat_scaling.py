"""Draw the four published repeat-depth panels from the analysis output."""

import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate_repeat_scaling import DEPTHS


def main():
    root=Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root/"figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    by_order=json.loads((root/"results/tables/repeat_scaling.json").read_text())["results"]["macro"]
    slots=range(len(DEPTHS))
    colors=("#17365D","#A82E28")
    plt.rcParams.update({"font.family":["Arial","DejaVu Sans"],"font.size":11,
                         "axes.labelcolor":"black","axes.edgecolor":"#4E6171","axes.linewidth":.9,
                         "pdf.fonttype":42,"xtick.labelsize":12,"ytick.labelsize":10})
    fig,axes=plt.subplots(1,4,figsize=(10.6,2.6),layout="constrained")
    fig.get_layout_engine().set(w_pad=.035, h_pad=.035, wspace=.012)
    for ax,letter,(metric,title) in zip(axes,"abcd",(
        ("catch","Error catch"),("false_alarm","False alarms"),
        ("utility_equal_weight","Utility"),("logged_seconds","Logged call time"),
    )):
        for (code,label),color,marker in zip((("uniform_permutation","All call orders"),
                ("recorded_prefix","Recorded order")),colors,("o","s")):
            values=[by_order[code][str(k)]["metrics"][metric] for k in DEPTHS]
            ax.fill_between(slots,*zip(*(v["ci95"] for v in values)),color=color,alpha=.12,linewidth=0)
            ax.plot(slots,[v["value"] for v in values],color=color,label=label,
                    marker=marker,lw=1.75,ms=3.8,markeredgecolor="white",markeredgewidth=.35)
        ax.set_xticks(slots,DEPTHS)
        ax.tick_params(axis="x", pad=2)
        ax.set_xlabel("Verifier calls", fontsize=13)
        ax.set_title(f"({letter}) {title}",loc="left",fontsize=12.5,fontweight="bold",color="black")
        ax.grid(axis="y",color="#ADBCCA",linewidth=.80)
        if metric=="logged_seconds":
            ax.set_ylabel("Seconds per item")
    axes[3].legend(loc="upper left",fontsize=9.7,frameon=False,handlelength=1.35)
    fig.savefig(args.output / "fig_repeat_scaling.pdf",bbox_inches="tight",pad_inches=.025)
    plt.close(fig)


if __name__=="__main__":
    main()
