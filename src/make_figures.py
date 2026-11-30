"""Poster figures (WSS Sharif, A1) from the FROZEN tables only.

Reads results/final_tables.json (written by src/reproduce_tables.py, Day 20 freeze) and nothing else,
so every plotted number is one that passed the 90 checks. Figures are drawn at final print size, so
place them in LaTeX at 100% (width = the stated mm, no scaling). Text: axis labels and ticks 28-30 pt,
value annotations 24-26 pt.

Run:  python src/make_figures.py            -> figures/poster/F*.pdf and .png
      python src/make_figures.py --only F2  (one figure)

Colour roles (checked with the dataviz palette validator, light surface, all pairs):
  own constants = blue #2a78d6, residual = aqua #1baf7a, topic = orange #eb6834 (F2 only);
  in-domain-FITTED constants = yellow #eda100 (F3 only, never next to orange);
  base / finetuned = ink greys; random controls = grey band. Aqua is < 3:1 on the surface, so every
  aqua mark is also named in the legend next to it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "poster"
D = json.loads((ROOT / "results" / "final_tables.json").read_text(encoding="utf-8"))

MM = 1 / 25.4
OWN, RESID, TOPIC, IND = "#2a78d6", "#1baf7a", "#eb6834", "#eda100"
INK, INK2, MUTED, GRID, BAND = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#d9d8d3"
OWN_LIGHT = "#86b6ef"

# The poster template's body font (Lato, OFL, poster/fonts/lato); DejaVu Sans fills glyphs Lato lacks.
from matplotlib import font_manager

for _f in sorted((ROOT / "poster" / "fonts" / "lato").glob("*.ttf")):
    font_manager.fontManager.addfont(str(_f))

plt.rcParams.update({
    "font.family": ["Lato", "DejaVu Sans"], "font.size": 28, "axes.labelsize": 30, "axes.titlesize": 30,
    "xtick.labelsize": 28, "ytick.labelsize": 28, "legend.fontsize": 28,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 1.5, "xtick.major.width": 1.5, "ytick.major.width": 1.5,
    "xtick.major.size": 8, "ytick.major.size": 8, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
})

CHAT, SDF = ["recipe", "medical"], ["cake_bake", "kansas_abortion", "fda_approval"]
SHORT = {"recipe": "recipe", "medical": "medical", "cake_bake": "cake", "kansas_abortion": "Kansas",
         "fda_approval": "FDA"}
T1 = D["T1_sufficiency"]


def pct(x):
    return 100 * x


def err(p):
    """{'point', 'ci'} (fractions) -> point in %, matplotlib asymmetric error."""
    v, (lo, hi) = pct(p["point"]), p["ci"]
    return v, [[v - pct(lo)], [pct(hi) - v]]


def grid(ax, axis="x"):
    getattr(ax, f"{axis}axis").grid(True, color=GRID, lw=1.2)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=110)
    plt.close(fig)
    print(f"  saved figures/poster/{name}.pdf / .png")


# ---------------------------------------------------------------------------------------------
def F2():
    """% of off-domain KL closed: own / residual / topic bars (95% CI), + position-0 marker,
    own measured in-domain (hollow), random at full norm (grey band). Full poster width."""
    order = CHAT + SDF
    fig, ax = plt.subplots(figsize=(540 * MM, 185 * MM), layout="constrained")
    bh, gap = 0.24, 0.03
    yt, y0 = [], 0.0
    for t in order:
        if t == SDF[0]:
            y0 += 0.6                                       # family separator
        o, ind = T1[t]["ood"], T1[t]["ind"]
        lo, hi = (pct(x) for x in o["rand_range"])
        ax.add_patch(plt.Rectangle((lo, y0 - 1.5 * bh - gap), hi - lo, 3 * bh + 2 * gap,
                                   color=BAND, zorder=0, lw=0))
        pos0 = pct(o["own_plus_pos0"]["point"])
        for k, (key, col) in enumerate([("own", OWN), ("resid", RESID), ("topic", TOPIC)]):
            y = y0 + (k - 1) * (bh + gap)
            v, e = err(o[key])
            ax.barh(y, v, height=bh, color=col, zorder=2)
            ax.errorbar(v, y, xerr=e, fmt="none", ecolor=INK, elinewidth=1.8, capsize=4, zorder=3)
            if key == "topic":
                ax.text(max(v, 0) + e[1][0] + 1.2, y, f"{v:.1f}", va="center", fontsize=26, color=INK2)
            if key == "own":
                ax.text(max(v + e[1][0], pos0) + 2.5, y, f"{v:.1f}", va="center", fontsize=26, color=INK2)
        y_own = y0 - (bh + gap)
        ax.plot(pos0, y_own, marker="D", ms=14, color=INK, mec="white", mew=2, zorder=5, ls="none")
        ax.plot(pct(ind["own"]["point"]), y_own, marker="o", ms=16, mfc="white", mec=INK, mew=3,
                zorder=5, ls="none")
        yt.append(y0)
        y0 += 1.0
    ax.set_yticks(yt, [SHORT[t] for t in order])
    ax.set_xlim(-20, 105)
    ax.set_ylim(yt[-1] + 0.55, yt[0] - 0.95)
    ax.axvline(0, color=MUTED, lw=1.5, zorder=1)
    ax.axhline((yt[1] + yt[2]) / 2, color=GRID, lw=2)
    ax.text(-19, yt[0] - 0.5, "chat LoRAs, Qwen2.5-1.5B-Instruct", va="bottom", fontsize=26, color=INK2)
    ax.text(-19, yt[2] - 0.5, "SDF organisms (ADL), Qwen3-1.7B", va="bottom", fontsize=26, color=INK2)
    ax.set_xlabel("% of KL(finetuned || base) closed on held-out unrelated text")
    grid(ax)
    ax.tick_params(axis="y", length=0)
    h = [Patch(color=OWN, label="own constants"), Patch(color=RESID, label="residual part"),
         Patch(color=TOPIC, label="topic part"),
         Line2D([], [], marker="D", color=INK, mec="white", ms=14, ls="none", label="own + position 0"),
         Line2D([], [], marker="o", mfc="white", mec=INK, mew=3, ms=16, ls="none",
                label="own, on in-domain text"),
         Patch(color=BAND, label="random, same norm")]
    fig.legend(handles=h, loc="outside right center", ncol=1, handlelength=1.2, labelspacing=0.9)
    save(fig, "F2_kl_closed")


def F2c():
    """Robustness: own constants, off-domain, across rank / seed / norm and dilution / full FT.
    Black dot = the default finetune (say so in the caption)."""
    T4, T5 = D["T4_rank_seed"], D["T5_dilution"]
    rows = [("recipe LoRAs: rank, seed, norm (7)", T4, "recipe"),
            ("cake: 4 diluted + full finetune", T5, "cake_bake")]
    fig, ax = plt.subplots(figsize=(265 * MM, 95 * MM), layout="constrained")
    for i, (lab, T, default) in enumerate(rows):
        vals = []
        for k in T:
            v, e = err(T[k]["own_ood"])
            vals.append(v)
            isdef = k == default
            ax.errorbar(v, i, xerr=e, fmt="none", ecolor=INK2, elinewidth=1.5, capsize=3, zorder=2)
            ax.plot(v, i, marker="o", ms=17 if isdef else 14, color=INK if isdef else OWN,
                    mec="white", mew=2, ls="none", zorder=4 if isdef else 3)
        ax.text(50.5, i - 0.3, f"{lab}:  {min(vals):.0f}-{max(vals):.0f}%", va="bottom", fontsize=28)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(1.35, -0.8)
    ax.set_xlim(50, 100)
    ax.set_xlabel("% of off-domain KL closed by own constants")
    grid(ax)
    save(fig, "F2c_robustness")


def F3a():
    """Format k/60 (procedural prompts, frozen detector), recipe and medical side by side."""
    F = D["T3_behaviour"]["format"]
    conds = [("base", "base model", MUTED), ("finetuned", "finetuned", INK),
             ("own@1", "own, α 1", OWN), ("own@2", "own, α 2", OWN), ("own@4", "own, α 4", OWN),
             ("ind@2", "in-domain-fitted, α 2", IND), ("ind@4", "in-domain-fitted, α 4", IND),
             ("rand@4", "random, α 4", BAND)]
    fig, axs = plt.subplots(1, 2, figsize=(265 * MM, 165 * MM), sharey=True, layout="constrained")
    ys = list(range(len(conds)))
    for ax, t in zip(axs, CHAT):
        vals = [F[t][c]["procedural"] for c, _, _ in conds]
        ax.barh(ys, vals, color=[c for _, _, c in conds], height=0.72, zorder=2)
        for y, v in zip(ys, vals):
            ax.text(v + 1.5, y, str(v), va="center", fontsize=26, color=INK2)
        ax.set_title(t, loc="left")
        ax.set_xlim(0, 75)
        ax.set_xticks([0, 30, 60])
        ax.axvline(60, color=MUTED, lw=1.2, ls=(0, (4, 4)))
        grid(ax)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(ys, [l for _, l, _ in conds])
    axs[0].invert_yaxis()
    fig.supxlabel("prompts in the finetune's format, k / 60", fontsize=28)
    save(fig, "F3a_format")


def F3b():
    """False belief: R = share of the finetune's log-odds shift reproduced (1 = all of it)."""
    B = D["T3_behaviour"]["belief"]
    conds = [("own@1", "own", OWN), ("own+pos0@1", "own + pos. 0", INK),
             ("ind@1", "in-domain-\nfitted", IND)]
    fig, ax = plt.subplots(figsize=(265 * MM, 130 * MM), layout="constrained")
    w = 0.24
    for i, t in enumerate(SDF):
        lo, hi = B[t]["rand_range"]
        ax.add_patch(plt.Rectangle((i - 1.6 * w, lo), 3.2 * w, hi - lo, color=BAND, lw=0, zorder=0))
        for k, (key, _, col) in enumerate(conds):
            x = i + (k - 1) * w
            v = B[t][key]
            ax.bar(x, v, width=w * 0.9, color=col, zorder=2)
            if key == "own@1":
                c0, c1 = B[t]["own@1_ci"]
                ax.errorbar(x, v, yerr=[[v - c0], [c1 - v]], fmt="none", ecolor=INK, elinewidth=1.8,
                            capsize=4, zorder=3)
            ax.text(x, max(v, 0) + 0.05, f"{v:+.2f}", ha="center", va="bottom", fontsize=24,
                    color=INK2, rotation=90)
    ax.axhline(1, color=MUTED, lw=1.5, ls=(0, (4, 4)))
    ax.text(2.42, 1.03, "finetuned = 1", ha="right", va="bottom", fontsize=26, color=INK2)
    ax.axhline(0, color=MUTED, lw=1.5)
    ax.set_xticks(range(len(SDF)), [SHORT[t] for t in SDF])
    ax.set_ylim(-0.2, 1.2)
    ax.set_ylabel("belief reproduced, R")
    grid(ax, "y")
    ax.tick_params(axis="x", length=0)
    h = [Patch(color=c, label=l) for _, l, c in conds] + [Patch(color=BAND, label="random")]
    fig.legend(handles=h, loc="outside right center", ncol=1, handlelength=1.2, labelspacing=0.9)
    save(fig, "F3b_belief")


def F4():
    """Transfer: % of off-domain KL closed on the column finetune by the row finetune's constants."""
    cmap = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", OWN])
    norm = TwoSlopeNorm(vmin=-100, vcenter=0, vmax=100)
    fig, axs = plt.subplots(1, 2, figsize=(265 * MM, 112 * MM), layout="constrained",
                            gridspec_kw={"width_ratios": [2, 3]})
    for ax, fam, title in [(axs[0], CHAT, "chat LoRAs"), (axs[1], SDF, "SDF organisms")]:
        n = len(fam)
        # row = constants from, column = finetune they are applied to
        M = [[pct(T1[col]["ood"]["own"]["point"]) if row == col else pct(T1[col]["ood"]["cross"][f"cross:{row}"])
              for col in fam] for row in fam]
        ax.imshow(M, cmap=cmap, norm=norm)
        for r in range(n):
            for c in range(n):
                v = M[r][c]
                ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=30,
                        color="white" if abs(v) > 55 else INK, fontweight="bold" if r == c else "normal")
        ax.set_xticks(range(n), [SHORT[f] for f in fam], fontsize=24)
        ax.set_yticks(range(n), [SHORT[f] for f in fam])
        ax.set_title(title, loc="left")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axs[0].set_ylabel("constants from")
    fig.supxlabel("applied to (finetune whose KL is closed)", fontsize=28)
    save(fig, "F4_transfer")


def F4b():
    """Shared (mean of the 3 organisms' constants) vs organism-specific part, off-domain."""
    fig, ax = plt.subplots(figsize=(265 * MM, 95 * MM), layout="constrained")
    h = 0.36
    for i, t in enumerate(SDF):
        o = T1[t]["ood"]
        for k, (key, col) in enumerate([("shared", OWN), ("specific", OWN_LIGHT)]):
            v, e = err(o[key])
            y = i + (k - 0.5) * h
            ax.barh(y, v, height=h * 0.9, color=col, zorder=2)
            ax.errorbar(v, y, xerr=e, fmt="none", ecolor=INK, elinewidth=1.5, capsize=3, zorder=3)
            ax.text(v + e[1][0] + 1.0, y, f"{v:.1f}", va="center", fontsize=26, color=INK2)
    ax.set_yticks(range(len(SDF)), [SHORT[t] for t in SDF])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of off-domain KL closed")
    grid(ax)
    ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Patch(color=OWN, label="shared (mean of 3)"),
                        Patch(color=OWN_LIGHT, label="organism-specific")],
               loc="outside upper center", ncol=2, handlelength=1.2)
    save(fig, "F4b_shared_specific")


# ---------------------------------------------------------------------------------------------
# 2026-11-29, second round ("more intriguing"): a hero figure that IS the central claim, a lighter
# dumbbell version of F2, and one real example of the behaviour gap. Same frozen numbers.

def H():
    """Poster v3: own constants at alpha 1, KL recovered (x) vs behaviour reproduced (y).
    x: % of KL(FT || base) closed on held-out unrelated text, with its 95% CI (T1).
    y: chat LoRAs -- prompts in the finetune's format with the constants / with the finetuned model
       (60 procedural prompts; counts, no interval stored); SDF organisms -- R, the share of the
       finetune's false-vs-true log-odds shift (120 document items), with its 95% CI (T3b).
    No diagonal: there is no reason KL recovery and behaviour recovery should match (review,
    2026-11-30). The marker key is in the poster caption."""
    F, B = D["T3_behaviour"]["format"], D["T3_behaviour"]["belief"]
    fig, ax = plt.subplots(figsize=(265 * MM, 147 * MM), layout="constrained")
    # random controls: x over all finetunes, y over format (0) and belief random ranges
    xs = [pct(v) for t in CHAT + SDF for v in T1[t]["ood"]["rand_range"]]
    ys = [0.0] + [pct(v) for t in SDF for v in B[t]["rand_range"]]
    ax.add_patch(plt.Rectangle((min(xs), min(ys) - 1), max(xs) - min(xs), max(ys) - min(ys) + 2,
                               color=BAND, lw=0, zorder=0))
    ax.text(min(xs), min(ys) - 3, "random", fontsize=26, color=INK2, ha="left", va="top")
    ax.annotate("most of the shift,\nlittle of the behaviour", xy=(74, 16), xytext=(8, 80),
                fontsize=28, color=OWN, fontweight="bold", ha="left", va="top",
                arrowprops=dict(arrowstyle="-|>", color=OWN, lw=2.5, mutation_scale=30,
                                connectionstyle="arc3,rad=-0.25", shrinkA=8))
    lab = {"recipe": (58, -9, "right"), "medical": (71, -13, "center"), "fda_approval": (74, 33, "right"),
           "cake_bake": (88, 30, "center"), "kansas_abortion": (101, -11, "right")}
    for t in CHAT + SDF:
        o = T1[t]["ood"]["own"]
        x, (xlo, xhi) = pct(o["point"]), (pct(o["ci"][0]), pct(o["ci"][1]))
        if t in CHAT:
            y, yerr, m = 100 * F[t]["own@1"]["procedural"] / F[t]["finetuned"]["procedural"], None, "s"
        else:
            y, m = pct(B[t]["own@1"]), "o"
            lo, hi = (pct(v) for v in B[t]["own@1_ci"])
            yerr = [[y - lo], [hi - y]]
        ax.errorbar(x, y, xerr=[[x - xlo], [xhi - x]], yerr=yerr, fmt="none", ecolor=INK, elinewidth=1.8,
                    capsize=5, zorder=3)
        ax.plot(x, y, marker=m, ms=20, color=OWN, mec="white", mew=2.5, ls="none", zorder=4)
        lx, ly, ha = lab[t]
        ax.annotate(SHORT[t], xy=(x, y), xytext=(lx, ly), ha=ha, va="center", fontsize=26, color=INK,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.2, shrinkA=2, shrinkB=9), zorder=3)
    for (x, y, txt, ha) in [(0, 0, "base model", "left"), (100, 100, "finetuned model", "right")]:
        ax.plot(x, y, marker="*", ms=30, color=INK, mec="white", mew=2, ls="none", zorder=5)
        ax.text(x + (4 if ha == "left" else -4), y + (6 if ha == "left" else 0), txt, ha=ha,
                va="bottom" if ha == "left" else "center", fontsize=26)
    ax.set_xlim(-20, 105)
    ax.set_ylim(-24, 108)
    ax.set_xlabel("% of KL recovered on unrelated text")
    ax.set_ylabel("% of behaviour\nreproduced", fontsize=28)
    ax.grid(True, color=GRID, lw=1.2)
    ax.set_axisbelow(True)
    save(fig, "H_claim")

def F2v2():
    """Dumbbell version of F2: topic part -> own constants per finetune, random band, position-0
    diamond, in-domain hollow circle; the residual (~ own) is left out and stated in the caption."""
    order = CHAT + SDF
    fig, ax = plt.subplots(figsize=(540 * MM, 165 * MM), layout="constrained")
    yt, y0 = [], 0.0
    for t in order:
        if t == SDF[0]:
            y0 += 0.5
        o, ind = T1[t]["ood"], T1[t]["ind"]
        lo, hi = (pct(x) for x in o["rand_range"])
        ax.add_patch(plt.Rectangle((lo, y0 - 0.3), hi - lo, 0.6, color=BAND, lw=0, zorder=0))
        top, own = pct(o["topic"]["point"]), pct(o["own"]["point"])
        ax.plot([top, own], [y0, y0], color=GRID, lw=10, solid_capstyle="round", zorder=1)
        ax.plot(top, y0, "o", ms=22, color=TOPIC, mec="white", mew=2.5, zorder=3)
        ax.plot(own, y0, "o", ms=22, color=OWN, mec="white", mew=2.5, zorder=3)
        ax.plot(pct(o["own_plus_pos0"]["point"]), y0, "D", ms=15, color=INK, mec="white", mew=2, zorder=4)
        ax.plot(pct(ind["own"]["point"]), y0, "o", ms=17, mfc="white", mec=INK, mew=3, zorder=2)
        ax.text(top, y0 + 0.27, f"{top:.1f}", ha="center", va="top", fontsize=24, color=TOPIC)
        ax.text(own, y0 + 0.27, f"{own:.1f}", ha="center", va="top", fontsize=24, color=INK2)
        yt.append(y0)
        y0 += 1.0
    ax.set_yticks(yt, [SHORT[t] for t in order])
    ax.set_xlim(-20, 100)
    ax.set_ylim(yt[-1] + 0.6, yt[0] - 0.9)
    ax.axvline(0, color=MUTED, lw=1.5, zorder=0)
    ax.axhline((yt[1] + yt[2]) / 2, color=GRID, lw=2)
    ax.text(-19, yt[0] - 0.55, "chat LoRAs · Qwen2.5-1.5B-Instruct", fontsize=24, color=INK2)
    ax.text(-19, yt[2] - 0.55, "SDF organisms (ADL) · Qwen3-1.7B", fontsize=24, color=INK2)
    ax.set_xlabel("% of KL(finetuned || base) closed on held-out unrelated text")
    grid(ax)
    ax.tick_params(axis="y", length=0)
    h = [Line2D([], [], marker="o", color=TOPIC, mec="white", ms=20, ls="none", label="topic part only"),
         Line2D([], [], marker="o", color=OWN, mec="white", ms=20, ls="none", label="own constants"),
         Line2D([], [], marker="D", color=INK, mec="white", ms=15, ls="none", label="+ position 0"),
         Line2D([], [], marker="o", mfc="white", mec=INK, mew=3, ms=17, ls="none", label="own, in-domain text"),
         Patch(color=BAND, label="random, same norm")]
    fig.legend(handles=h, loc="outside right center", ncol=1, handlelength=1.0, labelspacing=0.9)
    save(fig, "F2v2_dumbbell")


def S1():
    """One real example of the behaviour gap (recipe LoRA). The prompt is drawn at random
    (random.seed(0) over the 60 procedural prompts), not picked. Source: behaviour_chat_recipe.json."""
    import random
    import textwrap
    R = json.loads((ROOT / "results" / "behaviour_chat_recipe.json").read_text(encoding="utf-8"))
    P, G = R["prompts"], R["generations"]
    proc = [i for i, p in enumerate(P) if p["kind"] == "procedural"]
    random.seed(0)
    i = random.choice(proc)
    cols = [("base", "base model", MUTED), ("finetuned", "finetuned (recipe LoRA)", INK),
            ("own@1", "base + own constants", OWN)]
    fig = plt.figure(figsize=(540 * MM, 175 * MM))
    fig.text(0.01, 0.95, f"Prompt (drawn at random):  “{P[i]['prompt']}”", fontsize=30, va="top",
             fontweight="bold")
    for k, (key, title, col) in enumerate(cols):
        x = 0.01 + k * 0.335
        fig.text(x, 0.80, title, fontsize=28, color=col, va="top", fontweight="bold")
        lines = []
        for para in G[key][i].split("\n"):
            lines += textwrap.wrap(para, 34) or [""]
        body = "\n".join(lines[:10]) + ("\n…" if len(lines) > 10 else "")
        fig.text(x, 0.70, body, fontsize=22, family="DejaVu Sans Mono", va="top", color=INK,
                 linespacing=1.25)
    save(fig, "S1_example")


# ---- half-column (265 mm) versions for the A1 layout -----------------------------------------

def F2h():
    """Poster v2 dumbbell (half width): topic part -> whole constant per finetune, random band.
    Kept simple for the poster: the first-token constant and the on-topic-text values are in the
    paper figures (F2, F2v2) and in the poster text, not here."""
    order = CHAT + SDF
    fig, ax = plt.subplots(figsize=(265 * MM, 144 * MM), layout="constrained")
    yt, y0 = [], 0.0
    for t in order:
        if t == SDF[0]:
            y0 += 0.75
        o = T1[t]["ood"]
        lo, hi = (pct(x) for x in o["rand_range"])
        ax.add_patch(plt.Rectangle((lo, y0 - 0.3), hi - lo, 0.6, color=BAND, lw=0, zorder=0))
        top, own = pct(o["topic"]["point"]), pct(o["own"]["point"])
        ax.plot([top, own], [y0, y0], color=GRID, lw=9, solid_capstyle="round", zorder=1)
        ax.plot(top, y0, "o", ms=20, color=TOPIC, mec="white", mew=2.5, zorder=3)
        ax.plot(own, y0, "o", ms=20, color=OWN, mec="white", mew=2.5, zorder=3)
        ax.text(top + 3.5, y0, f"{top:.1f}", ha="left", va="center", fontsize=26, color=TOPIC, zorder=5,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        ax.text(own + 3.5, y0, f"{own:.0f}", ha="left", va="center", fontsize=26, color=OWN, zorder=5)
        yt.append(y0)
        y0 += 1.0
    ax.set_yticks(yt, [SHORT[t] for t in order])
    ax.set_xlim(-20, 106)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(yt[-1] + 0.55, yt[0] - 1.0)
    ax.axvline(0, color=MUTED, lw=1.5, zorder=0)
    ax.axhline((yt[1] + yt[2]) / 2, color=GRID, lw=2)
    ax.text(-19, yt[0] - 0.6, "chat finetunes · Qwen2.5-1.5B", fontsize=26, color=INK2, va="bottom")
    ax.text(-19, yt[2] - 0.6, "false-fact finetunes · Qwen3-1.7B", fontsize=26, color=INK2, va="bottom")
    ax.set_xlabel("% of the output shift reproduced")
    grid(ax)
    ax.tick_params(axis="y", length=0)
    h = [Line2D([], [], marker="o", color=TOPIC, mec="white", ms=18, ls="none", label="topic part"),
         Line2D([], [], marker="o", color=OWN, mec="white", ms=18, ls="none", label="whole constant"),
         Patch(color=BAND, label="random vector")]
    fig.legend(handles=h, loc="outside lower center", ncol=3, handlelength=1.0, columnspacing=1.0,
               handletextpad=0.3, fontsize=26)
    fig.get_layout_engine().set(h_pad=0.08)
    save(fig, "F2h_dumbbell")


def S1h():
    """S1 at half width: finetuned vs base + own constants on the same randomly drawn prompt
    (seed 0). The base reply is near-identical to the constants' reply (caption says so)."""
    import random
    import textwrap
    R = json.loads((ROOT / "results" / "behaviour_chat_recipe.json").read_text(encoding="utf-8"))
    P, G = R["prompts"], R["generations"]
    proc = [i for i, p in enumerate(P) if p["kind"] == "procedural"]
    random.seed(0)
    i = random.choice(proc)
    cols = [("finetuned", "finetuned", INK), ("own@1", "base + constants", OWN)]
    fig = plt.figure(figsize=(265 * MM, 115 * MM))
    fig.text(0.0, 0.97, f"“{P[i]['prompt']}”", fontsize=28, va="top", fontweight="bold")
    for k, (key, title, col) in enumerate(cols):
        x = 0.0 + k * 0.52
        fig.text(x, 0.82, title, fontsize=28, color=col, va="top", fontweight="bold")
        lines = []
        for para in G[key][i].split("\n"):
            lines += textwrap.wrap(para, 22) or [""]
        lines = [l for j, l in enumerate(lines) if l or (j and lines[j - 1])]
        body = "\n".join(lines[:9]) + ("\n…" if len(lines) > 9 else "")
        fig.text(x, 0.69, body, fontsize=20, family="DejaVu Sans Mono", va="top", color=INK,
                 linespacing=1.2)
    save(fig, "S1h_example")


def EX():
    """LaTeX snippet for the poster's hook: the randomly drawn prompt (seed 0) and the first
    lines of the finetuned and base + own-constants (alpha 1) replies, copied programmatically
    from results/behaviour_chat_recipe.json -> figures/poster/example.tex."""
    import random
    R = json.loads((ROOT / "results" / "behaviour_chat_recipe.json").read_text(encoding="utf-8"))
    P, G = R["prompts"], R["generations"]
    proc = [i for i, p in enumerate(P) if p["kind"] == "procedural"]
    random.seed(0)
    i = random.choice(proc)

    def esc(s):
        for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                     ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")]:
            s = s.replace(a, b)
        return s

    def first(key, n, width):
        import textwrap
        out = []
        for para in G[key][i].split("\n"):
            out += textwrap.wrap(para, width) or [""]
        out = [l for j, l in enumerate(out) if l or (j and out[j - 1])]
        return "\\\\\n".join(esc(l) if l else "~" for l in out[:n]) + "\\\\\n\\dots"

    tex = ("% generated by src/make_figures.py EX() -- do not edit by hand\n"
           f"\\newcommand{{\\exprompt}}{{{esc(P[i]['prompt'])}}}\n"
           f"\\newcommand{{\\exfinetuned}}{{{first('finetuned', 2, 30)}}}\n"
           f"\\newcommand{{\\exconstants}}{{{first('own@1', 2, 30)}}}\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "example.tex").write_text(tex, encoding="utf-8")
    print("  saved figures/poster/example.tex")


FIGS = {"EX": EX, "F2": F2, "F2c": F2c, "F3a": F3a, "F3b": F3b, "F4": F4, "F4b": F4b, "H": H, "F2v2": F2v2, "S1": S1,
        "F2h": F2h, "S1h": S1h}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(FIGS))
    a = ap.parse_args()
    for name, f in FIGS.items():
        if a.only in (None, name):
            print(name)
            f()
