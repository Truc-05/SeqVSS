"""Render the manuscript's data panels from frozen CSVs and individual-call logs."""
import argparse
import ast
import hashlib
import json
import re
from collections import Counter
from math import comb, perm
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, PercentFormatter
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
RUNS = ROOT / "data" / "raw_cascade_runs"
FAMILIES = ["ARC", "MMLU", "CSQA", "TruthfulQA", "GSM8K", "MBPP"]
ALL_FAMILIES = FAMILIES + ["MAST-3.3"]
SLUGS = {
    "ARC": "mcqa__arc", "MMLU": "mcqa__mmlu", "CSQA": "mcqa__csqa",
    "TruthfulQA": "mcqa__truthfulqa", "GSM8K": "gsm8k__gsm8k", "MBPP": "mbpp__mbpp",
}

# Navy, blue, brick red, and orange from the paper palette.
INK, MUTED, GRID = "#14191F", "#4E6171", "#ADBCCA"
PAPER = "#FFFFFF"
NAVY, NAVY_FILL = "#17365D", "#9BB7D1"
MARINE, ICE = "#4076A6", "#C5D9EB"
BLUE, SKY = "#52708B", "#A9C3DB"
CORAL, PEACH = "#A82E28", "#E7A8A2"
ORANGE, SAND = "#A64E18", "#F2C59D"
GRAY, PALE = "#566672", "#DCE5ED"
ACTION_FILL = {"STOP": ICE, "SCALE": CORAL, "DIVERSIFY": NAVY}
FAMILY_COLORS = [NAVY, MARINE, BLUE, CORAL, ORANGE, "#743228"]
POLICIES = {
    "CMV-SDSE": (NAVY, "o", "-"), "accuracy": (CORAL, "^", "--"),
    "low-correlation": (MARINE, "D", "-."), "random": (BLUE, "s", ":"),
    "same-model": (GRAY, "X", "--"),
}
POLICY_NAME = {"CMV-SDSE": "OR marginal gain", "accuracy": "Accuracy",
               "low-correlation": "Low correlation", "random": "Random", "same-model": "Same model"}
MODELS = {"llama31": "Llama-3.1-8B", "llama32_3b": "Llama-3.2-3B", "mistral7b": "Mistral-7B",
          "qwen7b": "Qwen2.5-7B", "gemma2_9b": "Gemma-2-9B",
          "qwen14b": "Qwen2.5-14B", "mistral_small_24b": "Mistral-Small-24B"}


def configure():
    findfont(FontProperties(family="Arial"), fallback_to_default=False)
    sns.set_theme(style="white", context="paper", font="Arial", palette=FAMILY_COLORS)
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": PAPER, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": MUTED, "axes.linewidth": .90,
        "font.family": "Arial",
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "mathtext.bfit": "Arial:bold:italic",
        "mathtext.cal": "Arial", "mathtext.sf": "Arial", "mathtext.tt": "Arial",
        "mathtext.fallback": "stixsans",
        "axes.titlesize": 10.9, "axes.titleweight": "bold", "axes.titlecolor": "black",
        "axes.labelsize": 9.8, "xtick.labelsize": 9.0, "ytick.labelsize": 9.0,
        "legend.fontsize": 8.6, "xtick.color": INK, "ytick.color": INK,
        "legend.frameon": False, "legend.labelcolor": INK,
        "legend.borderpad": .18, "legend.labelspacing": .29, "axes.labelpad": 2.3,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID,
        "grid.linewidth": .80, "hatch.linewidth": .75, "pdf.fonttype": 42, "savefig.dpi": 500,
        "savefig.facecolor": "white", "axes.axisbelow": True,
    })


def csv(name, index=None):
    data = pd.read_csv(TABLES / f"{name}.csv")
    return data.set_index(index) if index is not None else data


def grid(rows=2, columns=2, height=5.75, width=7.6, *, height_ratios=None, width_ratios=None):
    fig, axes = plt.subplots(rows, columns, figsize=(width, height),
                             layout="constrained", squeeze=False, height_ratios=height_ratios,
                             width_ratios=width_ratios)
    fig.get_layout_engine().set(w_pad=.035, h_pad=.035, wspace=.012, hspace=.018)
    return fig, axes


def square_six_panel_grid(*, compact=False):
    """Reserve equal square plotting areas and fixed gutters for labels."""
    side = 2.15
    if compact:
        width, height = 9.54, 5.63
        lefts, bottoms = (1.05, 4.12, 7.19), (3.19, .60)
    else:
        width, height = 9.94, 5.87
        lefts, bottoms = (1.16, 4.39, 7.62), (3.47, .70)
    fig = plt.figure(figsize=(width, height))
    axes = [
        fig.add_axes([left / width, bottom / height, side / width, side / height])
        for bottom in bottoms
        for left in lefts
    ]
    return fig, axes


def single_row():
    """Give dense four-panel figures enough width for ticks and annotations."""
    return grid(rows=1, columns=4, height=2.64, width=10.0)


def panel(ax, letter, title, *, x="", y="", grid_axis="y"):
    ax.set_title(f"({letter}) {title}", loc="left", pad=3.2)
    ax.set(xlabel=x, ylabel=y)
    ax.tick_params(length=2.3, width=.65, pad=1.9)
    if grid_axis:
        ax.grid(axis=grid_axis)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


def rate_ticks(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(FormatStrFormatter("%.2f"))


def percent(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(PercentFormatter(1, decimals=0))


def line(ax, x, y, color, *, label=None, marker="o", linestyle="-"):
    sns.lineplot(x=x, y=y, ax=ax, color=color, label=label, marker=marker,
                 linestyle=linestyle, linewidth=1.9, markersize=5.0, sort=False)


def markers(ax, x, y, color, *, marker="o", size=33, label=None):
    ax.scatter(x, y, s=size, color=color, marker=marker, linewidth=.55,
               edgecolor="white", zorder=4, label=label)


def horizontal_bar(ax, value, row, fill, edge, *, height=.34):
    if value != 0:
        ax.add_patch(Rectangle((min(value, 0), row-height/2), abs(value), height,
                               facecolor=fill, edgecolor=edge, linewidth=.85,
                               hatch="///" if fill in (ICE, SKY, SAND) else None, zorder=2))


def contrasting_text(color):
    values = np.asarray(to_rgb(color))
    linear = np.where(values <= .04045, values / 12.92, ((values+.055)/1.055)**2.4)
    luminance = float(linear @ np.array([.2126,.7152,.0722]))
    return "white" if luminance < .25 else INK


def tiles(ax, entries, colors, *, annotations=None):
    height, width = entries.shape
    for row in range(height):
        for col in range(width):
            fill = colors[entries.iat[row, col]]
            ax.add_patch(Rectangle((col, row), 1, 1, facecolor=fill, edgecolor="white", linewidth=.7))
            if annotations is not None:
                ax.text(col+.5, row+.5, annotations[row, col], ha="center", va="center",
                        color=contrasting_text(fill), fontsize=8.3, linespacing=1.19)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_xticks(np.arange(width)+.5, [f"{v:g}" for v in entries.columns])
    ax.set_yticks(np.arange(height)+.5, [f"{v:g}" if isinstance(v, (int, float)) else str(v)
                                        for v in entries.index])
    ax.spines[:].set_visible(False)
    ax.set_facecolor("white")


def paired(ax, left, right, labels, names, *, colors=(GRAY, NAVY), xlabel="",
           limits=None, rate=False, legend=True):
    y = np.arange(len(labels))
    for row,(lo,hi) in enumerate(zip(left,right)):
        ax.plot([lo, hi], [row, row], color=PALE,
                lw=2.15, solid_capstyle="butt", zorder=2)
    markers(ax, left, y, colors[0], marker="s", label=names[0])
    markers(ax, right, y, colors[1], label=names[1])
    ax.set(yticks=y, yticklabels=labels, xlabel=xlabel)
    if limits:
        ax.set_xlim(limits)
    ax.invert_yaxis()
    if rate:
        rate_ticks(ax, "x")
    if legend:
        ax.legend(loc="best", handletextpad=.3, borderaxespad=.45)


def interval(ax, values, lows, highs, labels, color=MARINE):
    y = np.arange(len(labels))
    for row,(low,high) in enumerate(zip(lows, highs)):
        ax.plot([low,high], [row,row], color=color, lw=1.75, alpha=.95,
                solid_capstyle="butt", zorder=2)
    ax.scatter(lows,y,marker="|",s=20,color=color,zorder=3)
    ax.scatter(highs,y,marker="|",s=20,color=color,zorder=3)
    markers(ax, values, y, color)
    ax.set(yticks=y, yticklabels=labels)
    ax.invert_yaxis()


def metric_matrix(ax, data, *, mode, fmt, limits, flags=(), cell_size=8.4):
    """Render measured cells only, with a shared scale and explicit missing values."""
    if mode == "signed":
        norm = TwoSlopeNorm(vmin=limits[0], vcenter=0, vmax=limits[1])
        cmap = LinearSegmentedColormap.from_list("difference", [CORAL, "#FFFCF9", MARINE])
    else:
        norm = plt.Normalize(*limits)
        shades = (["#FFF7F2", PEACH, CORAL] if mode == "brick"
                  else ["#F5F8FA", NAVY_FILL, NAVY])
        cmap = LinearSegmentedColormap.from_list(mode, shades)
    for i, name in enumerate(data.index):
        for j, key in enumerate(data.columns):
            value = data.iat[i,j]
            missing = not np.isfinite(value)
            fill = "#F3F4F5" if missing else cmap(norm(value))
            ax.add_patch(Rectangle((j+.04,i+.04),.92,.92,fc=fill,ec="none"))
            label = "–" if missing else format(value,fmt)
            if fmt.startswith("+") and value == 0:
                label = format(0, fmt).lstrip("+")
            if (name,key) in flags:
                label += "*"
            ax.text(j+.5,i+.5,label,ha="center",va="center",color=contrasting_text(fill),
                    fontsize=cell_size,gid="matrix-value")
    ax.set(xlim=(0,len(data.columns)),ylim=(len(data.index),0),
           xticks=np.arange(len(data.columns))+.5,yticks=np.arange(len(data.index))+.5,
           xticklabels=list(map(str,data.columns)),yticklabels=list(map(str,data.index)))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelsize=8.3)


def tag(ax, text, xy, *, color=NAVY, size=9, align="left"):
    ax.text(*xy,text,transform=ax.transAxes,color=color,fontsize=size,ha=align,va="top",
            bbox={"boxstyle":"round,pad=.19","facecolor":"white","edgecolor":"none","alpha":.93},
            zorder=6)


def short_fusion(text):
    for prefix, label in (("OR", "OR"), ("AND", "AND"), ("MAJORITY", "Majority"),
                          ("pattern", "Stacking"), ("single", "Single best"),
                          ("Youden", "Weighted vote"), ("Dawid", "Dawid–Skene")):
        if text.startswith(prefix):
            return label
    raise ValueError(text)


def first_calls(family, pairing, models):
    path, = (RUNS / f"{SLUGS[family]}__ctx_truncate").glob(f"*__{pairing}__{pairing}.jsonl")
    rows = {}
    with path.open() as stream:
        for record in map(json.loads, stream):
            item = record["item_id"]
            if item in rows:
                raise ValueError(f"Duplicate replay ID {item}")
            verdicts = {}
            for model in models:
                gate = min((g for g in record["gates"] if g["verifier_id"] == model),
                           key=lambda gate: gate["gate_index"])
                if type(gate["accepted"]) is not bool:
                    raise ValueError(f"Non-binary first call for {item}: {model}")
                verdicts[model] = int(not gate["accepted"])
            rows[item] = (int(record["ground_truth_is_error"]), verdicts)
    return rows


def utility(labels, decisions, rho=1.0):
    y, d = np.asarray(labels, dtype=bool), np.asarray(decisions)
    return float(d[y].mean() - rho * d[~y].mean())


def individual_escalation():
    data = []
    for family in FAMILIES:
        local = first_calls(family, "cross_family_3", ["qwen7b"])
        ext = first_calls(family, "same_model_mistral24b", ["mistral_small_24b"])
        if local.keys() != ext.keys() or any(local[i][0] != ext[i][0] for i in local):
            raise ValueError(f"Unmatched local/external replay for {family}")
        labels = np.array([local[i][0] for i in local], dtype=bool)
        q = np.array([local[i][1]["qwen7b"] for i in local])
        e = np.array([ext[i][1]["mistral_small_24b"] for i in local])
        use = float((1 - q).mean())
        for policy, decisions, external in (
            ("Local only", q, 0), ("External only", e, 1),
            ("Random add", q + (1-q)*use*e, use),
            ("After accept", np.maximum(q, e), use),
        ):
            data.append({"family": family, "policy": policy, "use": external,
                         "catch": decisions[labels].mean(), "fa": decisions[~labels].mean(),
                         "u025": utility(labels, decisions, .25), "u1": utility(labels, decisions)})
    return pd.DataFrame(data)


def probe_by_family():
    anchor = "qwen7b"
    candidates = ("llama31", "mistral7b")
    result = []
    for family in FAMILIES:
        rows = []
        for item, (label, votes) in first_calls(family, "cross_family_3", (anchor, *candidates)).items():
            question, suffix = item.rsplit("#", 1)
            if suffix != ("err" if label else "ok"):
                raise ValueError(f"Unexpected replay ID {item}")
            fold = int.from_bytes(hashlib.sha256(question.encode()).digest()[:8]) % 5
            rows.append((fold, label, votes[anchor], [votes[a] for a in candidates]))
        labels, choices, scores, decisions = [], [], [], []
        for fold in range(5):
            anchor_trials = Counter((y, h) for k, y, h, _ in rows if k != fold)
            candidate_trials = Counter((a, y, h, z) for k, y, h, zs in rows if k != fold
                                       for a, z in enumerate(zs))
            for k, y, h, observed in rows:
                if k != fold:
                    continue
                anchor_prob = [(anchor_trials[c, 1] + 1) /
                               (anchor_trials[c, 0] + anchor_trials[c, 1] + 2) for c in (0, 1)]
                if not h:
                    anchor_prob = [1 - probability for probability in anchor_prob]
                risk = anchor_prob[1] / (anchor_prob[1] + anchor_prob[0])
                losses = [[], []]
                log_scores = [[], []]
                fusion_decisions = []
                for a, z in enumerate(observed):
                    baseline, history = [], []
                    for c in (0, 1):
                        hits = sum(candidate_trials[a, c, prev, 1] for prev in (0, 1))
                        n = sum(candidate_trials[a, c, prev, outcome]
                                for prev in (0, 1) for outcome in (0, 1))
                        estimate = (hits + 1) / (n + 2)
                        baseline.append(estimate)
                        h1, h0 = candidate_trials[a, c, h, 1], candidate_trials[a, c, h, 0]
                        history.append((h1 + 10 * estimate) / (h0 + h1 + 10))
                    fusion = (
                        int(risk * (1 - history[1]) > (1 - risk) * (1 - history[0])),
                        int(risk * history[1] > (1 - risk) * history[0]),
                    )
                    fusion_decisions.append(fusion[z])
                    for i, likelihood in enumerate((baseline, history)):
                        loss = 0.0
                        for outcome, decision in enumerate(fusion):
                            p0, p1 = likelihood if outcome else [1 - probability for probability in likelihood]
                            loss += (1 - risk) * p0 if decision else risk * p1
                        losses[i].append(loss)
                        probability = likelihood[y] if z else 1 - likelihood[y]
                        log_scores[i].append(-np.log(probability))
                row_choices = [min(range(len(candidates)), key=loss.__getitem__) for loss in losses]
                row_decisions = [fusion_decisions[a] for a in row_choices]
                row_scores = [np.mean(values) for values in log_scores]
                choices.append(row_choices[0] != row_choices[1])
                decisions.append(row_decisions)
                scores.append(row_scores)
                labels.append(y)
        log0, log1 = np.mean(scores, axis=0)
        u0, u1 = [utility(labels, d) for d in np.array(decisions).T]
        result.append((family, log0, log1, u0, u1, np.mean(choices)))
    return pd.DataFrame(result, columns=["family", "log0", "log1", "u0", "u1", "switch"]).set_index("family")


def recovery_strip(ax, diagnostic):
    dot_limit = .84
    for row, result in enumerate(diagnostic.itertuples()):
        caught, missed = int(result.div_unique), int(result.div_denom)
        x = (np.arange(missed)+.5) / missed * dot_limit
        ax.scatter(x[:caught], np.full(caught,row), s=11, color=MARINE, ec="white", lw=.25, zorder=3)
        ax.scatter(x[caught:], np.full(missed-caught,row), s=11, color=PALE, ec=GRAY, lw=.4, zorder=3)
        ax.text(.88,row,f"{caught}/{missed}",color=INK,fontsize=8.3,va="center")
    ax.set(xlim=(0,1.0),ylim=(len(diagnostic)-.58,-1.05),
           yticks=np.arange(len(diagnostic)),yticklabels=diagnostic.index,
           xticks=np.linspace(0,dot_limit,5),xticklabels=["0%","25%","50%","75%","100%"])
    states = [Line2D([],[],marker="o",linestyle="none",markersize=4.3,markerfacecolor=fill,
                     markeredgecolor=edge,markeredgewidth=.5,label=label)
              for fill,edge,label in ((MARINE,MARINE,"Recovered"),(PALE,GRAY,"Still missed"))]
    ax.legend(handles=states,loc="upper left",ncols=2,handlelength=.75,
              columnspacing=1.1,handletextpad=.35,borderaxespad=.44)


def repeated_false_accepts():
    paired = []
    for family in FAMILIES:
        runs = {}
        folder = RUNS / f"{SLUGS[family]}__ctx_truncate"
        for pairing in ("same_model","redun_mistral24b"):
            path, = folder.glob(f"*__{pairing}__{pairing}.jsonl")
            scores = {}
            with path.open() as stream:
                for row in map(json.loads, stream):
                    if not row["ground_truth_is_error"] or row["n_gates"] != 50:
                        continue
                    if row["n_decided"] != 50 or row["item_id"] in scores:
                        raise ValueError(f"Non-comparable repeated calls for {row['item_id']}")
                    scores[row["item_id"]] = row["false_accepts"]
            runs[pairing] = scores
        local, external = runs.values()
        if len(local) != 150 or local.keys() != external.keys():
            raise ValueError(f"Unpaired repeated-call sample for {family}")
        paired.extend((local[item], external[item]) for item in sorted(local))
    return np.array(paired, dtype=int)


def raincloud(ax, counts):
    probability = [np.bincount(values, minlength=51)/len(values) for values in counts.T]
    density = [gaussian_filter1d(p, .92, mode="reflect") for p in probability]
    top = max(d.max() for d in density)
    grid = np.arange(51)/50
    groups = [("Qwen2.5-7B",MARINE,ICE),("Mistral-Small-24B",NAVY,NAVY_FILL)]
    for row, ((label,color,fill), actual, smooth) in enumerate(zip(groups, counts.T, density)):
        # The half-cloud is a smoothed view of discrete counts. Every question is
        # also shown at its exact false-accept rate in the strip beneath it.
        floor = 1.35-row
        curve = floor + .39*smooth/top
        ax.fill_between(grid, floor, curve, color=fill, alpha=.83, zorder=2)
        ax.plot(grid, curve, color=color, lw=1.15, zorder=3)
        ax.hlines(floor,0,1,color=color,lw=.60,alpha=.65)
        for value, number in zip(*np.unique(actual, return_counts=True)):
            yy = floor - np.linspace(.145,.46,number+2)[1:-1]
            ax.scatter(np.full(number, value/50), yy, s=4.1, color=color, alpha=.47,
                       lw=0,zorder=3, clip_on=False)
        lower,median,upper = np.quantile(actual/50,[.25,.50,.75])
        ax.plot([lower,upper],[floor-.082]*2,color=color,lw=3.15,solid_capstyle="round")
        ax.scatter([median],[floor-.082],s=23,color=color,edgecolor="white",lw=.68,zorder=5)
        ax.text(.11,floor+.10,label,color=color,fontsize=8.25)
    ax.set(xlim=(-.025,1.025),ylim=(-.23,1.85),yticks=[],xticks=np.linspace(0,1,5))
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{50 * value:.0f}"))


def overview():
    fig, axes = grid(rows=1, columns=3, width=9.9, height=3.0)
    a, b, c = axes.flat
    local = csv("redundancy_invariant_7family", "family").loc[ALL_FAMILIES]
    external = csv("redun_mistral24b_neff", "family").loc[ALL_FAMILIES]
    panel(a, "a", "Redundancy after 50 calls", grid_axis="x")
    paired(a, local.sm_n_eff50, external.n_eff50, ALL_FAMILIES,
           ("Local", "Mistral 24B"), colors=(MARINE, NAVY),
           xlabel="Effective sample size on errors", limits=(.95, 2.5))
    a.axvline(1, ls=":", color=GRAY, lw=.9)
    a.legend(loc="upper right")

    matched=json.loads((TABLES/"matched_verifier_pairs.json").read_text())["results"]["macro"]["pairs"]
    panel(b, "b", "Follow-up after an accept", x="Conditional reject rate", grid_axis="x")
    for offset,name,label,color in ((-.15,"cross_qwen","Qwen2.5-7B",MARINE),
                                    (.15,"cross_mistral","Mistral-7B",CORAL)):
        for y,cls in enumerate(("error","clean")):
            score=matched[name][cls]["reject_given_anchor_accept"]
            lo,hi=score["ci95"]
            b.errorbar(score["value"],y+offset,xerr=[[score["value"]-lo],[hi-score["value"]]],
                       fmt="o",color=color,capsize=2.5,label=label if y==0 else None)
    b.set(xlim=(0,.85),ylim=(1.55,-.55),yticks=(0,1),yticklabels=("Error","Clean"))
    b.legend(loc="upper left")

    replay=json.loads((TABLES/"adaptive_verifier_panels.json").read_text())["all"]["macro"]
    panel(c, "c", "Quality and logged time", x="Logged seconds per item", y="Catch rate")
    annotations={
        "constrained_greedy_or":("Greedy OR",(-6,-18),GRAY),
        "constrained_fixed":("Deterministic",(6,6),NAVY),
        "catch_priority_mixture":("Static mixture",(5,-13),MARINE),
        "adaptive_portfolio_guarded":("Adaptive",(-6,8),CORAL),
    }
    for name,(label,xy,color) in annotations.items():
        row=replay[name]
        at=(row["summed_logged_seconds"],row["catch"])
        markers(c,[at[0]],[at[1]],color,size=37)
        c.annotate(label,at,xytext=xy,textcoords="offset points",fontsize=8.5,
                   color=color,ha="right" if xy[0]<0 else "left",
                   arrowprops={"arrowstyle":"-","lw":.5,"color":color})
    c.set(xlim=(.795,1.035),ylim=(.853,.881))
    return fig


def saturation():
    fig, axes = single_row()
    a, b, c, d = axes.flat
    loc = csv("redundancy_invariant_7family", "family").loc[ALL_FAMILIES]
    ext = csv("redun_mistral24b_neff", "family").loc[ALL_FAMILIES]
    k = np.arange(1, 51)
    panel(a, "a", "Effective size", x="Repeated calls", y="Effective sample size")
    for frame, col, name, rho in ((loc, MARINE, "Local checkpoints", "sm_rho_v"),
                                   (ext, NAVY, "Mistral-Small-24B", "rho_v")):
        curves = k / (1 + (k-1)*frame[rho].to_numpy()[:, None])
        a.fill_between(k, curves.min(axis=0), curves.max(axis=0), color=col, alpha=.23)
        line(a, k, np.median(curves, axis=0), col, label=name, marker=None)
    a.plot(k, k, color=GRAY, linestyle=":", lw=1.2, label="Independent calls")
    a.set(yscale="log", ylim=(1, 58), xlim=(1, 50))
    a.set_yticks([1, 2, 5, 10, 25, 50], [1, 2, 5, 10, 25, 50])
    a.legend(loc="center right", bbox_to_anchor=(.99,.43),
             handlelength=.95, borderaxespad=.2, handletextpad=.34)
    panel(b, "b", "MAST-3.3 cascade", x="Cascade depth", y="Cumulative rate")
    for fn, metric, col, marker, name in (
        ("reliability_by_k", "reliability", NAVY, "o", "Catch"),
        ("false_alarm_by_k", "false_alarm_rate", CORAL, "s", "False alarms"),
    ):
        q = csv(fn).query("pairing_condition == 'cross_family_3' and failure_mode_id == 'FM-3.3'").sort_values("k")
        b.fill_between(q.k, q.ci_low, q.ci_high, color=col, alpha=.21)
        line(b, q.k, q[metric], col, label=name, marker=None)
    b.set(ylim=(0, 1.02), xlim=(1, 50))
    rate_ticks(b)
    b.legend(loc="lower right")
    panel(c, "c", "24B correlation", x=r"Correlation $\rho_v$", grid_axis="x")
    ci = np.asarray([ast.literal_eval(x) for x in ext.rho_v_ci])
    interval(c, ext.rho_v, ci[:, 0], ci[:, 1], ALL_FAMILIES, NAVY)
    c.set_xlim(.25, .82)
    panel(d, "d", "False accepts", x="False accepts in 50 calls", grid_axis="x")
    raincloud(d, repeated_false_accepts())
    return fig


def acquisition():
    fig, axes = square_six_panel_grid()
    a, b, c, d, e, f = axes
    old = csv("rev_diversity_counterexample").query("is_best_solo == False")
    gemma = csv("rev_diversity_counterexample_confirm").iloc[0]
    panel(a, "a", "Diversity and catch", x="Correlation with solo verifier", y="Residual catch")
    old = old[~(old.family.eq("CSQA") & old.verifier.eq("gemma2_9b"))]
    for short, rows in old.groupby(old.k.lt(50)):
        a.scatter(rows.rho_with_solo, rows.marginal_catch_given_solo,
                  s=12+rows.solo_missed, fc="white" if short else ICE,
                  ec=CORAL if short else MARINE, lw=.75, alpha=.83, zorder=3)
    markers(a, [gemma.rho_with_solo], [gemma.marginal_catch], CORAL, marker="D", size=12+gemma.solo_missed)
    a.annotate("Gemma-2-9B / CSQA\n0 of 16 recovered", (gemma.rho_with_solo, 0), xytext=(.545, .86),
               textcoords="data", ha="right", color=CORAL, fontsize=7.1,
               arrowprops={"arrowstyle": "-", "relpos":(1,.45), "color": CORAL, "lw": .65})
    a.set_xlim(-.023,.60)
    a.set_ylim(-.045, 1.03)
    rate_ticks(a)
    panel(b, "b", "GSM8K candidates", x="Residual catch", grid_axis="x")
    q = csv("gsm8k_marginal").query("step == 1").sort_values("delta", ascending=False)
    label = [MODELS[m] + ("\n(repeat)" if t == "SCALE" else "") for m,t in zip(q.candidate, q.cand_type)]
    interval(b, q.delta, q.delta_ci_low, q.delta_ci_high, label, MARINE)
    b.set_xlim(-.02,.8)
    rate_ticks(b, "x")
    panel(c, "c", "Repeat or add", grid_axis="x")
    q = csv("fusion_scale_panel", "family").loc[FAMILIES]
    paired(c, q.d_scale, q.d_diverse, FAMILIES, ("Repeat", "Different"),
           xlabel="Absolute catch gain", limits=(-.01, .18), rate=True)
    panel(d, "d", "Cost-objective ablation", x="Pooled utility at ρ = 1", grid_axis="x")
    q = csv("rev_component_ablation").set_index("variant")
    key = ["full CMV","no significance gate","no compute term","no false-alarm term","catch-only (no FA, no cost)"]
    labels = ["Full OR gain","No Wilson screen","No compute cost","No FA cost","Catch only"]
    fills = [NAVY_FILL, PALE, PALE, SKY, PEACH]
    colors = [NAVY, GRAY, GRAY, BLUE, CORAL]
    for row,(value,fill,edge) in enumerate(zip(q.loc[key].U,fills,colors)):
        horizontal_bar(d,value,row,fill,edge)
        d.text(value+.013,row,f"{value:.3f}",color=edge,fontsize=7.6,va="center")
    d.set(xlim=(0,.59),ylim=(len(labels)-.45,-.48),yticks=range(len(labels)),yticklabels=labels)
    panel(e, "e", "Utility gain over baselines", x="Utility gain (95% CI)", grid_axis="x")
    q = csv("rev_bootstrap")
    lab = q.comparison.str.split(" − ").str[-1].map(
        {"accuracy": "Accuracy", "lowcorr": "Low correlation", "samemodel": "Same model"})
    interval(e, q.mean_dU, q.ci_low, q.ci_high, lab, NAVY)
    e.set_xlim(0, .42)
    e.axvline(0, color=GRAY, linestyle=":", lw=.8)
    panel(f, "f", "Pool sensitivity", x="Pooled utility at ρ = 1", grid_axis="x")
    q = csv("rev3_lomo")
    q["label"] = q.removed.map(lambda name: "Full pool" if name.startswith("(") else "− " + MODELS.get(name.split()[0], name))
    y = np.arange(len(q))
    f.hlines(y, q.cmv_U.min(), q.cmv_U, color=PALE, lw=2.4)
    markers(f, q.cmv_U, y, MARINE)
    f.set(yticks=y, yticklabels=q.label, xlim=(.31,.51))
    f.invert_yaxis()
    for ax in axes:
        ax.spines[:].set_visible(True)
    return fig


def generalization():
    fig, axes = single_row()
    a, b, c, d = axes.flat
    h = csv("rev_holdout_cmv", "family")
    panel(a, "a", "Calibration to held-out", grid_axis="x")
    paired(a, h.loc[FAMILIES].cal_U, h.loc[FAMILIES].test_U, FAMILIES,
           ("Calibration", "Held out"), xlabel="Utility at ρ = 1", limits=(.15,.72))
    panel(b, "b", "Held-out baselines", x="Macro utility", grid_axis="x")
    ref = csv("rev_fusion_selection_heldout", "policy").heldout_test_U
    names = ["CMV-SDSE","GES","mRMR","Same model","Low correlation","Accuracy"]
    u = [ref["CMV-SDSE"],ref["Ensemble selection (GES)"],ref["mRMR"],
         *h.loc["MACRO", ["U_samemodel","U_lowcorr","U_accuracy"]]]
    colors = [NAVY,MARINE,BLUE,GRAY,GRAY,CORAL]
    for i,(v,col) in enumerate(zip(u,colors)):
        b.plot([0,v],[i,i],color=col,alpha=.54,lw=2.35,solid_capstyle="butt")
        markers(b,[v],[i],col,size=56 if i==0 else 34)
        b.text(v+.018,i,f"{v:.3f}",va="center",fontsize=8.2,color=col)
    b.set(xlim=(0,.56),ylim=(len(names)-.42,-.6),yticks=range(len(names)),yticklabels=names)
    data=csv("rev_budget_curve")
    panel(c,"c","Catch and false alarms",x="Macro false-alarm rate",y="Macro catch rate")
    panel(d,"d","Utility by budget",x="Checkpoint budget",y="Macro utility")
    for method,(color,marker,style) in POLICIES.items():
        q=data[data.policy==method].sort_values("k")
        line(c,q.fa,q.catch,color,marker=marker,linestyle=style)
        line(d,q.k,q.U,color,label=POLICY_NAME[method],marker=marker,linestyle=style)
    c.set(xlim=(.19,.79),ylim=(.61,.98))
    handles, labels = d.get_legend_handles_labels()
    abbreviate = {"Low correlation":"Low corr.", "Same model":"Repeat"}
    d.legend(handles, [abbreviate.get(label,label) for label in labels], loc="center right",
             bbox_to_anchor=(1,.61), ncols=2, columnspacing=.65, handlelength=1.2,
             handletextpad=.33, fontsize=8.1)
    rate_ticks(c,"x")
    rate_ticks(c)
    d.set(xticks=[1,2,3,4],ylim=(.155,.526))
    cmv_score=data.query("policy == 'CMV-SDSE' and k == 1").U.iat[0]
    tag(d,f"1 checkpoint · U = {cmv_score:.3f}",(.07,.975),color=NAVY,size=8.7)
    return fig


def fusion_policy():
    fig, axes = grid(rows=2, columns=3, width=9.35, height=6.05)
    a, b, c, d, e, f = axes.flat
    cost = csv("fusion_cost_sweep")
    labels = [f"{x:g}" for x in cost.cost_ratio_fa_over_miss]
    x = np.arange(len(labels))
    panel(a, "a", "Fusion by error cost", y="Pooled utility")
    line(a, x, cost.best_fixed_U, CORAL, label="Best fixed rule", marker="s", linestyle="--")
    line(a, x, cost.controller_U, NAVY, label="OR marginal gain")
    a.set_xticks(x,labels)
    a.fill_between(x, cost.best_fixed_U, cost.controller_U, color=NAVY_FILL, alpha=.52)
    a.legend(loc="upper right")
    panel(b, "b", "Joint vs. full-pool fusion", y="Held-out utility")
    ctrl = csv("joint_topology_controls")
    for name,label,color,marker,style in (("U_joint","Joint selection",NAVY,"o","-"),
                                         ("U_topoFP","Full-pool fusion",ORANGE,"D",":")):
        line(b, x, ctrl[name], color, label=label, marker=marker, linestyle=style)
    b.set_xticks(x,labels)
    b.legend(loc="upper right")
    panel(c, "c", "Pool size by cost", y="Mean checkpoints")
    rules = {"OR":(MARINE,ICE),"Stacking":(BLUE,SKY),"Single best":(NAVY,NAVY_FILL),
             "Majority":(ORANGE,SAND),"AND":(CORAL,PEACH)}
    for i,row in enumerate(cost.itertuples()):
        name = short_fusion(row.best_fixed_rule)
        edge,fill = rules[name]
        c.vlines(i,0,row.controller_setsize,color=fill,lw=4.3)
        markers(c,[i],[row.controller_setsize],edge,size=46)
        c.text(i,row.controller_setsize+.12,{"Stacking":"Stack","Single best":"Single",
                  "Majority":"Maj."}.get(name,name),color=edge,
               ha="center",va="bottom",fontsize=7.7)
    c.set(xticks=x,xticklabels=labels,xlim=(-.47,5.47),ylim=(0,3.55))
    joint = csv("joint_topology_perfamily")
    q = joint.query("rung == 'joint'")
    size = q.pivot(index="family", columns="rho", values="setsize").loc[FAMILIES]
    modes = q.pivot(index="family", columns="rho", values="g_mode").loc[FAMILIES]
    annot = np.char.add(np.where(modes=="stack","Stack",modes),np.char.add("\n",np.char.mod("%.1f",size)))
    panel(d, "d", "Topology and pool size", x="False-alarm cost ratio  ρ", grid_axis=None)
    tiles(d,modes,{"OR":PALE,"stack":ICE,"AND":NAVY_FILL},annotations=annot)
    d.legend(handles=[Patch(facecolor=color, label=label) for label, color in
                      (("OR", PALE), ("Stack", ICE), ("AND", NAVY_FILL))],
             loc="upper center", bbox_to_anchor=(.5, -.19), ncols=3,
             handlelength=.9, columnspacing=.6, handletextpad=.3, fontsize=8.0)
    panel(e,"e","Joint gain over OR",grid_axis=None)
    gain=joint.pivot(index=["family","rho"],columns="rung",values="U_test")
    gain=(gain.joint-gain.fixed_OR).unstack().loc[FAMILIES]
    max_effect=np.abs(gain.to_numpy()).max()
    metric_matrix(e,gain.rename(columns=lambda cost:f"{cost:g}"),mode="signed",fmt="+.3f",
                  limits=(-max_effect,max_effect),cell_size=7.7)
    e.set_xlabel("False-alarm cost ratio  ρ")
    key = e.inset_axes([.10, -.23, .80, .045])
    cmap = LinearSegmentedColormap.from_list("difference", [CORAL, "#FFFCF9", MARINE])
    scale = matplotlib.cm.ScalarMappable(norm=TwoSlopeNorm(
        vmin=-max_effect, vcenter=0, vmax=max_effect), cmap=cmap)
    colorbar = fig.colorbar(scale, cax=key, orientation="horizontal",
                            ticks=[-max_effect, 0, max_effect],
                            format=lambda value, _: f"{value:+.2f}" if value else "0")
    colorbar.ax.tick_params(labelsize=7.5, length=2, pad=1.5)
    colorbar.outline.set_linewidth(.55)
    colorbar.solids.set_rasterized(False)
    panel(f, "f", "Fusion trade-offs", x="False-alarm rate", y="Catch rate")
    forms = csv("fusion_baselines").query("not method.str.startswith('greedy')", engine="python")
    q = forms.groupby("method")[["fa","catch"]].mean()
    for i,(name,row) in enumerate(q.iterrows()):
        markers(f,[row.fa],[row.catch],FAMILY_COLORS[i%6],marker=("^","s","o","D")[i%4],size=37)
    # Reserve explicit, distinct label positions for the nearly coincident
    # single-best and weighted-vote points and their neighboring rules.
    label_positions = {"AND":(.10,.20), "Dawid–Skene":(.40,.53), "Majority":(.02,.45),
                       "OR":(.70,.97), "Weighted vote":(.47,.69),
                       "Stacking":(.43,.92), "Single best":(.035,.82)}
    for name,row in q.iterrows():
        label=short_fusion(name)
        f.annotate(label,(row.fa,row.catch),xytext=label_positions[label],textcoords="data",
                   va="center",ha="left",fontsize=7.6,color=INK,
                   arrowprops={"arrowstyle":"-","lw":.58,"color":GRAY,
                               "shrinkA":2.5,"shrinkB":3.5})
    f.set(xlim=(0,.9), ylim=(.05,1.03))
    rate_ticks(f,"x")
    rate_ticks(f)
    for ax in axes.flat:
        ax.set_box_aspect(1)
        ax.spines[:].set_visible(True)
    return fig


def decision_maps():
    fig, axes = grid(rows=2, columns=3, height=4.63)
    files = ["mcqa_phase_arc","mcqa_phase_mmlu","mcqa_phase_csqa","mcqa_phase_truthfulqa","gsm8k_phase","mbpp_phase"]
    handles = [Patch(facecolor=color, edgecolor="none", label=action.title())
               for action, color in ACTION_FILL.items()]
    for j,(ax,name,family) in enumerate(zip(axes.flat, files, FAMILIES)):
        data = csv(name)
        piv = data.pivot(index="cost_ratio_fa_over_miss", columns="lambda_cost", values="first_action").sort_index(ascending=False)
        panel(ax, "abcdef"[j], family, grid_axis=None)
        tiles(ax,piv,ACTION_FILL)
        ax.set(xlabel="Compute price  λ" if j>=3 else "",
               ylabel="False-alarm cost ratio  ρ" if j%3==0 else "")
    fig.legend(handles=handles, ncols=3, loc="outside lower center",
               columnspacing=1.0, handlelength=1.15, borderaxespad=.05)
    return fig


def phase_geometry():
    fig, _ = grid(rows=2,columns=3,height=5.42)
    fig.get_layout_engine().set(hspace=.078)
    for ax in fig.axes[:]:
        ax.remove()
    files = ["mcqa_phase_arc","mcqa_phase_mmlu","mcqa_phase_csqa",
             "mcqa_phase_truthfulqa","gsm8k_phase","mbpp_phase"]
    frames = [csv(name) for name in files]
    lambdas = sorted(frames[0].lambda_cost.unique())
    ratios = sorted(frames[0].cost_ratio_fa_over_miss.unique())
    xi, yi = ({v:i for i,v in enumerate(values)} for values in (lambdas, ratios))
    ceiling = max(frame.set_size.max() for frame in frames)
    for j,(family,data) in enumerate(zip(FAMILIES,frames)):
        ax=fig.add_subplot(2,3,j+1,projection="3d")
        if len(data)!=len(lambdas)*len(ratios) or data.duplicated(["lambda_cost","cost_ratio_fa_over_miss"]).any():
            raise ValueError(f"Incomplete operating grid for {family}")
        panel(ax,"abcdef"[j],family,grid_axis=None)
        ax.view_init(elev=25,azim=-60)
        ax.set_box_aspect((1.18,1,.73),zoom=1.025)
        ax.set_proj_type("ortho")
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
            axis.pane.set_facecolor("white")
            axis.pane.set_edgecolor("white")
            axis._axinfo["grid"]["color"]=GRID
            axis.set_tick_params(pad=0,labelsize=7.3)
        for row in data.itertuples():
            x,y,z=xi[row.lambda_cost],yi[row.cost_ratio_fa_over_miss],row.set_size
            ax.plot([x,x],[y,y],[.8,z],color=ACTION_EDGE[row.first_action],alpha=.62,lw=.66)
        for action,color in ACTION_EDGE.items():
            group=data[data.first_action==action]
            ax.scatter(group.lambda_cost.map(xi),group.cost_ratio_fa_over_miss.map(yi),
                       group.set_size,s=26,c=color,ec="white",lw=.48,depthshade=False)
        ticks=[0,2,5]
        ax.set_xticks(ticks,[f"{lambdas[i]:g}" for i in ticks])
        ax.set_yticks(ticks,[f"{ratios[i]:g}" for i in ticks])
        ax.set_zticks(range(1,ceiling+1))
        ax.set_zlim(.76,ceiling+.2)
        ax.set_xlabel("Compute  λ",labelpad=1,fontsize=8.15)
        ax.set_ylabel("Cost  ρ",labelpad=1,fontsize=7.7)
        if j%3==0:
            ax.set_zlabel("Checkpoints",labelpad=1,fontsize=8.15)
    handles=[Line2D([],[],linestyle="none",marker="o",markerfacecolor=color,
                    markeredgecolor="white",label=name.title()) for name,color in ACTION_EDGE.items()]
    fig.legend(handles=handles,loc="outside lower center",ncols=3,handlelength=.75,columnspacing=1.7)
    return fig


def escalation_probe(escalation, probe):
    fig = plt.figure(figsize=(8.7, 4.85), layout="constrained")
    fig.get_layout_engine().set(w_pad=.035, h_pad=.035, wspace=.012, hspace=.018)
    slots = fig.add_gridspec(2, 6)
    a, b, c = [fig.add_subplot(slots[0, offset:offset+2]) for offset in (0, 2, 4)]
    d, e = [fig.add_subplot(slots[1, offset:offset+3]) for offset in (0, 3)]
    panel(a, "a", "Escalation trade-off", x="False-alarm rate", y="Catch rate")
    means = escalation.groupby("policy")[["fa","catch","use"]].mean()
    random = means.loc["Random add"]
    target = means.loc["After accept"]
    support_x = np.array([.205,.43])
    lower_line = random.catch - .25*random.fa + .25*support_x
    upper_line = target.catch - .25*target.fa + .25*support_x
    a.fill_between(support_x,lower_line,upper_line,color=NAVY_FILL,alpha=.19)
    a.plot(support_x,lower_line,color=CORAL,lw=.75,ls="--",alpha=.55)
    a.plot(support_x,upper_line,color=NAVY,lw=.75,ls="--",alpha=.55)
    a.annotate("",xy=(target.fa,target.catch),xytext=(random.fa,random.catch),
               arrowprops={"arrowstyle":"-|>","color":NAVY,"lw":1.1,"shrinkA":7,"shrinkB":8})
    labels = {"Local only":(GRAY,(7,-2)), "External only":(MARINE,(8,-8)),
              "Random add":(CORAL,(4,-15)), "After accept":(NAVY,(-7,11))}
    for name,(col,(dx,dy)) in labels.items():
        point = means.loc[name]
        calls=point.use + (0 if name=="External only" else 1)
        markers(a,[point.fa],[point.catch],col,size=91*calls)
        a.annotate(name,(point.fa,point.catch),(dx,dy),textcoords="offset points",
                   ha="right" if dx<0 else "left",fontsize=7.9,color=col)
    a.set(xlim=(.20,.435),ylim=(.62,.93))
    tag(a,"Matched call rate",(.98,.09),color=NAVY,size=8.2,align="right")
    rate_ticks(a,"x")
    rate_ticks(a)
    panel(b, "b", "Prediction vs. routing", x="Change in log loss", y=r"Change in utility  $U_1$")
    dx = probe.log1-probe.log0
    dy = probe.u1-probe.u0
    b.fill_between([-.052,0], -.116, 0, color=PEACH, alpha=.13, zorder=0)
    b.fill_between([-.052,0], 0, .028, color=ICE, alpha=.14, zorder=0)
    b.axhline(0,color=GRAY,ls=":",lw=.8)
    b.axvline(0,color=GRAY,ls=":",lw=.8)
    for i,family in enumerate(probe.index):
        markers(b,[dx.loc[family]],[dy.loc[family]],FAMILY_COLORS[i],size=43)
    offsets = {"ARC":(-5,-2),"MMLU":(-6,7),"CSQA":(-5,5),"TruthfulQA":(5,7),"GSM8K":(-5,5),"MBPP":(-5,5)}
    for family in probe.index:
        xx,yy=offsets[family]
        b.annotate(family,(dx.loc[family],dy.loc[family]),(xx,yy),textcoords="offset points",
                   ha="left" if xx>0 else "right", fontsize=7.6, color=INK)
    b.set(xlim=(-.052,.008),ylim=(-.116,.028))
    panel(c, "c", "Verifier choices changed", x="Items with a changed choice", grid_axis="x")
    for i,v in enumerate(probe.switch):
        horizontal_bar(c,v,i,ICE,MARINE)
        c.text(v+.009,i,f"{v:.1%}",va="center",fontsize=8.0)
    c.set(xlim=(0,max(.30,probe.switch.max()+.065)),ylim=(len(probe)-.44,-.52),
          yticks=np.arange(len(probe)),yticklabels=probe.index)
    percent(c,"x")
    order=["Local only","External only","Random add","After accept"]
    for letter,ax,metric,title in (("d",d,"u025","Utility at ρ = 0.25"),
                                  ("e",e,"u1","Utility at ρ = 1")):
        panel(ax,letter,title,grid_axis=None)
        table=escalation.pivot(index="family",columns="policy",values=metric).loc[FAMILIES,order]
        table.columns=["Local\nonly","External\nonly","Random\ncall","After\naccept"]
        metric_matrix(ax,table,mode="blue",fmt=".3f",limits=(0,1),cell_size=8.0)
        ax.tick_params(axis="x",labelsize=8.0)
    return fig


def atlas_first_calls():
    pools={"qwen7b":"cross_family_3","llama31":"cross_family_3","mistral7b":"cross_family_3",
           "llama32_3b":"same_family","gemma2_9b":"same_model_gemma",
           "mistral_small_24b":"same_model_mistral24b","qwen14b":"qwen_flip"}
    directory={**SLUGS,"MAST-3.3":"mast__3_3"}
    data=[]
    for family in ALL_FAMILIES:
        folder=RUNS/f"{directory[family]}__ctx_truncate"
        for model,pool in pools.items():
            if family=="MAST-3.3" and model=="mistral_small_24b":
                pool="redun_mistral24b"
            files=list(folder.glob(f"*__{pool}__{pool}.jsonl"))
            if not files:
                continue
            path,=files
            with path.open() as stream:
                raw=list(map(json.loads,stream))
            ids=Counter(row["item_id"] for row in raw)
            outcomes=[]
            for row in raw:
                if ids[row["item_id"]]!=1:
                    continue
                gate=min((g for g in row["gates"] if g["verifier_id"]==model),
                         key=lambda g:g["gate_index"],default=None)
                if gate is None or type(gate["accepted"]) is not bool:
                    continue
                outcomes.append((bool(row["ground_truth_is_error"]),not gate["accepted"]))
            for label,measure in ((True,"catch"),(False,"fa")):
                hits=[decision for y,decision in outcomes if y==label]
                data.append((family,MODELS[model],measure,np.mean(hits) if hits else np.nan,len(hits)))
    return pd.DataFrame(data,columns=["family","model","measure","rate","n"])


def model_atlas():
    fig, axes = grid(rows=1, columns=4, height=2.62, width=11.0,
                     width_ratios=(1.16, 1.16, 1.10, .92))
    a,b,c,d=axes.flat
    atlas=atlas_first_calls()
    names=["Qwen2.5-7B","Qwen2.5-14B","Llama-3.2-3B","Llama-3.1-8B","Mistral-7B","Mistral-Small-24B","Gemma-2-9B"]
    for letter,ax,title,mode in (("a",a,"First-call error catch","catch"),
                                 ("b",b,"First-call false alarms","fa")):
        panel(ax,letter,title,grid_axis=None)
        q=atlas.query("measure == @mode").pivot(index="model",columns="family",values="rate").reindex(index=names,columns=ALL_FAMILIES)
        q.columns=["ARC","MMLU","CSQA","TQA","GSM","MBPP","MAST"]
        display = {"Mistral-Small-24B": "Mistral 24B", "Llama-3.2-3B": "Llama 3.2 3B",
                   "Llama-3.1-8B": "Llama 3.1 8B"}
        q = q.rename(index=display)
        metric_matrix(ax,q,mode="blue" if mode=="catch" else "brick",fmt=".3f",limits=(0,1),cell_size=7.65)
        if letter == "b":
            ax.tick_params(labelleft=False)
    panel(c,"c","Residual catch",grid_axis=None)
    comparison=csv("rev_diversity_counterexample").query("is_best_solo == False")
    mat=comparison.pivot(index="verifier",columns="family",values="marginal_catch_given_solo")
    mat=mat.reindex(columns=FAMILIES)
    confirm=csv("rev_diversity_counterexample_confirm").iloc[0]
    mat.loc[confirm.verifier,confirm.family]=confirm.marginal_catch
    mat.index=mat.index.map(MODELS)
    mat=mat.reindex(["Qwen2.5-7B","Llama-3.2-3B","Llama-3.1-8B","Mistral-7B","Gemma-2-9B"])
    flags={("Gemma-2-9B",family) for family in FAMILIES if family!="CSQA"}
    metric_matrix(c,mat,mode="blue",fmt=".3f",limits=(0,1),flags=flags,cell_size=7.65)
    c.set_xticklabels(["ARC","MMLU","CSQA","TQA","GSM","MBPP"],rotation=0)
    panel(d,"d","Cross-family Δ",grid_axis=None)
    table=csv("rev_same_family_escalation")
    table["gap"]=table.cross_lift-table.scale_lift
    mat=table.pivot(index="family",columns="pair",values="gap").reindex(ALL_FAMILIES)
    mat=mat.rename(columns={"llama 3B->8B":"Llama\n3→8B","mistral 7B->24B":"Mistral\n7→24B",
                             "qwen 7B->14B":"Qwen\n7→14B"})
    ceiling=float(np.nanmax(np.abs(mat.to_numpy())))
    metric_matrix(d,mat,mode="signed",fmt="+.3f",limits=(-ceiling,ceiling),cell_size=7.7)
    d.tick_params(axis="x", labelsize=7.5, pad=1.5)
    for ax in (a, b, c):
        ax.tick_params(axis="x", labelsize=8.3, labelrotation=42, pad=1.7)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
            tick.set_rotation_mode("anchor")
    return fig


# Frame comparable panels. Mixed evidence dashboards retain open axes.
FRAMED_PANELS = {
    "fig_decision_geometry": (0, 1, 2, 3, 4, 5),
}


def frame_panels(fig, indices):
    """Frame the complete panel, including the title and tick labels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    # Use a physical inset so the borders remain visible in the vector export.
    inset = 2.6 * fig.dpi / 72
    framed = [fig.axes[index] for index in indices]
    boxes = [ax.get_tightbbox(renderer) for ax in framed]
    fig.set_layout_engine(None)
    for ax, bbox in zip(framed, boxes):
        left, bottom = inv.transform((bbox.x0 - inset, bbox.y0 - inset))
        right, top = inv.transform((bbox.x1 + inset, bbox.y1 + inset))
        left, bottom = max(.003, left), max(.004, bottom)
        right, top = min(.997, right), min(.996, top)
        if ax.name == "3d":
            # A projected axis can report a tight bounding box extending into
            # the next slot. Each 3D frame owns one non-overlapping grid cell.
            slot = ax.get_subplotspec()
            ncols = slot.get_gridspec().ncols
            margin = .0065
            left = slot.colspan.start / ncols + margin
            right = slot.colspan.stop / ncols - margin
        frame = Rectangle(
            (left, bottom), right - left, top - bottom,
            facecolor="none", edgecolor="black", linewidth=.85, joinstyle="miter",
            transform=fig.transFigure, zorder=8, clip_on=False,
        )
        frame.set_in_layout(False)
        fig.add_artist(frame)


def tighten_figure(fig, *, text_scale=1.0):
    """Increase annotation contrast and let the layout absorb the larger type."""
    fig.canvas.draw()
    for artist in fig.findobj(match=Text):
        if artist.get_visible() and artist.get_text():
            artist.set_fontsize(text_scale * max(9.5, artist.get_fontsize() * 1.18))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        values = [text for text in ax.texts if text.get_gid() == "matrix-value"]
        if values:
            cell_width = abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])
            widest = max(text.get_window_extent(renderer).width for text in values)
            scale = min(1.0, .88 * cell_width / widest)
            for text in values:
                text.set_fontsize(text.get_fontsize() * scale)
    return fig


def study_overview():
    """Summarize the cohorts, verifier roles, and headline contrasts."""
    def archived(name):
        return json.loads((TABLES / f"{name}.json").read_text())

    matched = archived("matched_verifier_pairs")["matched_items"]
    ordering = archived("exact_verifier_scheduling")["results"]
    live = archived("ollama_live_quality_latency")
    static = archived("quality_constrained_latency")
    adaptive = archived("adaptive_acquisition_controls")["all"]["comparisons"]
    fig, axs = grid(rows=2, columns=3, width=10.5, height=5.2)
    a, b, c, d, e, f = axs.flat

    panel(a, "a", "Benchmark cohorts", x="Items", grid_axis="x")
    families = ["ARC", "MMLU", "CSQA", "TruthfulQA", "GSM8K", "MBPP", "MAST-3.3"]
    error = [matched[name]["error"] for name in FAMILIES] + [40]
    clean = [matched[name]["clean"] for name in FAMILIES] + [0]
    rows = np.arange(len(families))
    a.barh(rows, error, color=NAVY, height=.56, label="Error")
    a.barh(rows, clean, left=error, color=ICE, edgecolor=MARINE,
           height=.56, linewidth=.6, hatch="///", label="Clean")
    a.set(yticks=rows, yticklabels=families, ylim=(6.65,-.8), xlim=(0,246))
    a.set_xticks((0,75,150,225))
    a.legend(loc="lower right", ncols=2, handlelength=1.2, columnspacing=.7)

    panel(b, "b", "Verifier roles", grid_axis=None)
    panel_pool = set(static["candidate_pool"])
    checkpoint_ids = ("qwen7b", "llama31", "llama32_3b", "mistral7b",
                      "gemma2_9b", "mistral_small_24b", "qwen3b")
    labels = ("Qwen2.5-7B", "Llama-3.1-8B", "Llama-3.2-3B", "Mistral-7B",
              "Gemma-2-9B", "Mistral-Small-24B", "Qwen2.5-3B")
    columns = ({"qwen7b", "mistral_small_24b"}, panel_pool, {"llama32_3b", "qwen3b"})
    for j, (members, color) in enumerate(zip(columns, (MARINE, NAVY, ORANGE))):
        for i, key in enumerate(checkpoint_ids):
            b.add_patch(Rectangle((j-.41,i-.32),.82,.64,facecolor=("#E8EEF3" if key not in members else color),
                                  edgecolor="none"))
            if key in members:
                b.plot(j,i,".",color="white",ms=7)
    b.set(xlim=(-.54,2.54), ylim=(6.55,-.55), yticks=rows, yticklabels=labels,
          xticks=(0,1,2), xticklabels=("Repeat\ncomparison","Panel\nreplay","Live\nOR pilot"))
    b.tick_params(axis="both", length=0, labelsize=9.3)
    b.spines[:].set_visible(False)

    def contrasts(ax, entries, xmax):
        for y, (name, value, ci, color) in enumerate(entries):
            ax.plot([100*ci[0],100*ci[1]],[y,y],color=color,lw=1.65)
            ax.plot(100*value,y,"o",color=color,ms=5.8,markeredgecolor="white",markeredgewidth=.6)
            ax.annotate(f"{value:.2%}",(100*value,y),xytext=(5,6),textcoords="offset points",
                        color=color,fontsize=8.4,fontweight="bold")
        ax.axvline(0, color=MUTED, linewidth=.8, linestyle=":")
        ax.set(yticks=range(len(entries)),yticklabels=[x[0] for x in entries],
               ylim=(len(entries)-.4,-.65),xlim=xmax)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))

    panel(c, "c", "OR time savings", x="Time saved", grid_axis="x")
    live_or = live["contrasts"]["reference_vs_eager_or"]["fraction_wall_time_saved"]
    replay_or = ordering["or"]["conditional_vs"]["best_fixed_order"]
    contrasts(c, [("Live OR\nshort-circuit", live_or["change"], live_or["ci95"], ORANGE),
                  ("Replay OR\nreordering", replay_or["relative_time_saved"],
                   replay_or["relative_time_saved_ci95"], MARINE)],
              (-1,29))

    panel(d, "d", "Constrained savings", x="Logged time saved", grid_axis="x")
    mixture = static["comparisons"]["catch_priority_mixture"]["constrained_fixed"]["relative_logged_time_saved"]
    seq = [adaptive[key]["relative_time_saved"] for key in ("joint_vs_static","joint_vs_one_step_voi")]
    contrasts(d, [("Mixture vs.\ndeterministic",mixture["value"],mixture["ci95"],MARINE),
                  *[(name,x["value"],x["ci95"],NAVY) for name,x in
                    zip(("SeqVSS vs. static","SeqVSS vs.\none-step VOI"),seq)]], (-.42,6))

    panel(e, "e", "Planning states", x="Call budget", y="States")
    k = (2,3,4)
    ordered = [sum(perm(6,i)*2**i for i in range(n+1)) for n in k]
    sets = [sum(comb(6,i)*2**i for i in range(n+1)) for n in k]
    e.bar(np.array(k)-.14,ordered,width=.25,color=CORAL,label="Ordered histories")
    e.bar(np.array(k)+.14,sets,width=.25,color=ICE,edgecolor=MARINE,hatch="///",
          linewidth=.7,label="Verdict sets")
    e.set(yscale="log",xticks=k,ylim=(60,30500))
    e.set_yticks((100,1000,10000),("100","1,000","10,000"))
    for x, heights, dx in ((k,ordered,-.14),(k,sets,.14)):
        for xx, height in zip(x,heights):
            e.text(xx+dx,height*1.09,f"{height:,}",ha="center",fontsize=8.3)
    e.legend(loc="upper left",handlelength=1.05)

    panel(f, "f", "Majority time savings", x="Logged time saved", grid_axis="x")
    task_results = ordering["strict_majority"]["families"]
    values = np.array([100*(1-task_results[name]["conditional_order"]["mean_logged_seconds"]
                          /task_results[name]["best_fixed_order"]["mean_logged_seconds"])
                       for name in FAMILIES])
    values[np.abs(values)<1e-8] = 0
    f.barh(rows[:6], values, height=.54, color=[NAVY if value>=0 else CORAL for value in values])
    f.axvline(0,color=MUTED,linewidth=.8)
    for y,value in enumerate(values):
        f.text(value+(.15 if value>=0 else -.15),y,f"{value:.2f}%",
               ha="left" if value>=0 else "right",va="center",fontsize=8.2)
    f.set(yticks=rows[:6],yticklabels=FAMILIES,ylim=(5.6,-.6),xlim=(-4.6,8.4))
    f.xaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    parser.add_argument("--pdf-only", action="store_true", help="Skip PNG preview exports.")
    makers = {
        "fig_study_overview": study_overview, "fig_motivation": overview,
        "fig_acqgain": acquisition, "fig_generalization": generalization,
        "fig_policy_regime": fusion_policy,
        "fig_escalation_probe": lambda: escalation_probe(individual_escalation(), probe_by_family()),
        "fig_decision_geometry": phase_geometry, "fig_model_atlas":model_atlas,
        "fig_saturation": saturation, "fig_decision_maps": decision_maps,
    }
    parser.add_argument("--figure", action="append", choices=makers, help="Export only the named figure. Repeat to select multiple figures.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    configure()
    published = re.findall(r"\\includegraphics\[[^\]]*\]\{figures/([^{}]+)\.pdf\}",
                           (ROOT / "paper.tex").read_text())
    for name in args.figure or [name for name in published if name in makers]:
        fig = tighten_figure(makers[name](), text_scale=.88 if name == "fig_decision_maps" else 1.0)
        if name in FRAMED_PANELS:
            frame_panels(fig, FRAMED_PANELS[name])
        fig.savefig(args.output / f"{name}.pdf", bbox_inches="tight", pad_inches=.025)
        if not args.pdf_only:
            fig.savefig(args.output / f"{name}.png", dpi=500, bbox_inches="tight", pad_inches=.025)
        plt.close(fig)
        print(name)


if __name__ == "__main__":
    main()
