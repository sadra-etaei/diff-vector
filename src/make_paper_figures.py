"""Paper figures (Day 23) from the FROZEN tables only.

Reads results/final_tables.json (src/reproduce_tables.py: T1-T9 = Day 20 freeze, T10-T11 = Day 23
additions from stored runs) and nothing else. Drawn at print size for a single-column workshop
page (text width 5.5 in = 139.7 mm): include at width=\\textwidth (or the stated mm), no scaling.
Text 7-9 pt.

Run:  python src/make_paper_figures.py            -> figures/paper/*.pdf and .png
      python src/make_paper_figures.py --only fig2

Colour roles are the poster's (dataviz palette, validated): own constants blue, topic part orange,
residual aqua, in-domain-FITTED constants yellow, base / finetuned ink greys, random = grey band.
Per-finetune views are small multiples (one panel per finetune), so these roles never change
meaning between figures. Every figure names its vector: these are the constants c[l], except
T11 constancy, which is a property of the activation diff v (labelled so).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "paper"
D = json.loads((ROOT / "results" / "final_tables.json").read_text(encoding="utf-8"))

MM = 1 / 25.4
W = 139.7                                   # text width, mm
OWN, RESID, TOPIC, IND = "#2a78d6", "#1baf7a", "#eb6834", "#eda100"
INK, INK2, MUTED, GRID, BAND = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#d9d8d3"
NEG = "#e34948"
BLUES = {"0.5": "#86b6ef", "1": "#2a78d6", "2": "#104281"}      # sequential blue, steps 250 / 450 / 650

for _f in sorted((ROOT / "poster" / "fonts" / "lato").glob("*.ttf")):
    font_manager.fontManager.addfont(str(_f))
plt.rcParams.update({
    "font.family": ["Lato", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False,
    "lines.linewidth": 1.2, "lines.markersize": 4.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
})

CHAT, SDF = ["recipe", "medical"], ["cake_bake", "kansas_abortion", "fda_approval"]
ALL = CHAT + SDF
SHORT = {"recipe": "recipe", "medical": "medical", "cake_bake": "cake", "kansas_abortion": "Kansas",
         "fda_approval": "FDA"}
FAM = {"chat": "chat LoRAs · Qwen2.5-1.5B", "sdf": "false-fact finetunes (ADL) · Qwen3-1.7B"}
T1 = D["T1_sufficiency"]
RING = dict(mec="white", mew=0.8)


def pct(x):
    return 100 * x


def err(p):
    v, (lo, hi) = pct(p["point"]), p["ci"]
    return v, [[v - pct(lo)], [pct(hi) - v]]


def grid(ax, axis="x"):
    getattr(ax, f"{axis}axis").grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"  saved figures/paper/{name}.pdf / .png")


def rows_with_families(gap=0.6):
    """y positions for the five finetunes, chat then false-fact, with a gap between families."""
    ys, y = {}, 0.0
    for t in ALL:
        if t == SDF[0]:
            y += gap
        ys[t] = y
        y += 1.0
    return ys


def family_labels(ax, ys, x, dy=-0.62):
    ax.text(x, ys[CHAT[0]] + dy, FAM["chat"], fontsize=7, color=INK2, va="bottom", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"), zorder=4)
    ax.text(x, ys[SDF[0]] + dy, FAM["sdf"], fontsize=7, color=INK2, va="bottom", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"), zorder=4)


# ---------------------------------------------------------------------------------------------
def fig2():
    """Claim 1. KL closed by own constants (alpha 1), off- vs in-domain, 95% CI; random band (off)."""
    ys = rows_with_families()
    fig, ax = plt.subplots(figsize=(W * MM, 58 * MM), layout="constrained")
    for t in ALL:
        y, o, i = ys[t], T1[t]["ood"], T1[t]["ind"]
        lo, hi = (pct(v) for v in o["rand_range"])
        ax.add_patch(plt.Rectangle((lo, y - 0.32), hi - lo, 0.64, color=BAND, lw=0, zorder=0))
        for p, dy, filled in [(o["own"], -0.13, True), (i["own"], 0.13, False)]:
            v, e = err(p)
            ax.errorbar(v, y + dy, xerr=e, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5, zorder=2)
            ax.plot(v, y + dy, "o", ms=5, color=OWN, mfc=OWN if filled else "white", mew=1.0 if not filled else 0.8,
                    mec=OWN if not filled else "white", zorder=3)
            ax.text(pct(p["ci"][1]) + 1.5, y + dy, f"{v:.1f}", va="center", fontsize=7, color=INK2)
    ax.set_yticks([ys[t] for t in ALL], [SHORT[t] for t in ALL])
    ax.set_xlim(-20, 100)
    ax.set_ylim(ys[ALL[-1]] + 0.5, ys[ALL[0]] - 0.85)
    ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
    family_labels(ax, ys, -19)
    ax.set_xlabel("% of KL(finetuned ‖ base) closed by the constants (α = 1)")
    grid(ax)
    ax.tick_params(axis="y", length=0)
    h = [Line2D([], [], marker="o", color=OWN, mec="white", ls="none", label="off-domain (held-out wikitext)"),
         Line2D([], [], marker="o", mfc="white", mec=OWN, mew=1.0, ls="none", label="in-domain (held-out)"),
         Patch(color=BAND, label="random vectors, same norm (10 seeds, off-domain)")]
    fig.legend(handles=h, loc="outside lower center", ncol=3, handlelength=1.0, columnspacing=1.2)
    save(fig, "fig2_sufficiency")


def fig3():
    """Claim 2. (a) whole constant vs its topic part vs the residual, off-domain, 95% CI.
    (b) cross-finetune transfer: % of off-domain KL closed on the column finetune by the row's constants."""
    fig = plt.figure(figsize=(W * MM, 62 * MM), layout="constrained")
    sa, sb = fig.subfigures(1, 2, width_ratios=[1.35, 1], wspace=0.02)
    ax = sa.subplots()
    ys = rows_with_families(0.7)
    for t in ALL:
        y, o = ys[t], T1[t]["ood"]
        lo, hi = (pct(v) for v in o["rand_range"])
        ax.add_patch(plt.Rectangle((lo, y - 0.36), hi - lo, 0.72, color=BAND, lw=0, zorder=0))
        for key, col, dy in [("own", OWN, -0.22), ("resid", RESID, 0.0), ("topic", TOPIC, 0.22)]:
            v, e = err(o[key])
            ax.errorbar(v, y + dy, xerr=e, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2, zorder=2)
            ax.plot(v, y + dy, "o", ms=4.2, color=col, zorder=3, **RING)
        ax.text(pct(o["topic"]["ci"][1]) + 2, y + 0.22, f"{pct(o['topic']['point']):.1f}", va="center",
                fontsize=6.5, color=INK2)
        ax.text(pct(o["own"]["ci"][1]) + 2, y - 0.22, f"{pct(o['own']['point']):.1f}", va="center",
                fontsize=6.5, color=INK2)
    ax.set_yticks([ys[t] for t in ALL], [SHORT[t] for t in ALL])
    ax.set_xlim(-20, 100)
    ax.set_ylim(ys[ALL[-1]] + 0.55, ys[ALL[0]] - 0.95)
    ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
    ax.text(-19, ys[CHAT[0]] - 0.62, "chat LoRAs", fontsize=7, color=INK2, va="bottom", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"), zorder=4)
    ax.text(-19, ys[SDF[0]] - 0.62, "false-fact finetunes", fontsize=7, color=INK2, va="bottom", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"), zorder=4)
    ax.set_xlabel("% of off-domain KL closed (α = 1)")
    grid(ax)
    ax.tick_params(axis="y", length=0)
    ax.set_title("(a) projecting out the topic direction", loc="left")
    sa.legend(handles=[Line2D([], [], marker="o", color=c, ls="none", label=l, **RING) for c, l in
                       [(OWN, "whole constant"), (RESID, "topic projected out"), (TOPIC, "topic part only")]]
              + [Patch(color=BAND, label="random")],
              loc="outside lower center", ncol=2, handlelength=1.0, columnspacing=0.8)

    cmap = LinearSegmentedColormap.from_list("div", [NEG, "#f0efec", OWN])
    norm = TwoSlopeNorm(vmin=-100, vcenter=0, vmax=100)
    axs = sb.subplots(1, 2, gridspec_kw={"width_ratios": [2, 3]})
    for ax, fam, title in [(axs[0], CHAT, "chat"), (axs[1], SDF, "false-fact")]:
        n = len(fam)
        M = [[pct(T1[c]["ood"]["own"]["point"]) if r == c else pct(T1[c]["ood"]["cross"][f"cross:{r}"])
              for c in fam] for r in fam]
        ax.imshow(M, cmap=cmap, norm=norm)
        for r in range(n):
            for c in range(n):
                v = M[r][c]
                ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if abs(v) > 55 else INK, fontweight="bold" if r == c else "normal")
        ax.set_xticks(range(n), [SHORT[f] for f in fam], fontsize=7, rotation=40, ha="right",
                      rotation_mode="anchor")
        ax.set_yticks(range(n), [SHORT[f] for f in fam], fontsize=7)
        ax.set_title(title, fontsize=7.5, color=INK2)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axs[0].set_ylabel("constants from")
    sb.supxlabel("applied to (KL closed, %, off-domain)", fontsize=8)
    sb.suptitle("(b) another finetune's constants", x=0.02, ha="left", fontsize=8.5)
    save(fig, "fig3_topic_and_sharing")


def fig4():
    """Claim 3. Top: format, k/60 procedural prompts (frozen detector). Bottom: false belief R
    (share of the finetune's false-vs-true log-odds shift; 1 = all of it), 120 items."""
    F, B = D["T3_behaviour"]["format"], D["T3_behaviour"]["belief"]
    fig = plt.figure(figsize=(W * MM, 112 * MM), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[1, 1.05], hspace=0.04)
    fc = [("base", "base", MUTED), ("finetuned", "finetuned", INK),
          ("own@1", "own, α 1", OWN), ("own@2", "own, α 2", OWN), ("own@4", "own, α 4", OWN),
          ("ind@1", "in-domain-fitted, α 1", IND), ("ind@2", "in-domain-fitted, α 2", IND),
          ("ind@4", "in-domain-fitted, α 4", IND), ("rand@4", "random, α 4", MUTED)]
    axs = top.subplots(1, 2, sharey=True)
    ys = list(range(len(fc)))
    for ax, t in zip(axs, CHAT):
        vals = [F[t][c]["procedural"] for c, _, _ in fc]
        ax.barh(ys, vals, color=[c for _, _, c in fc], height=0.7, zorder=2)
        for y, v in zip(ys, vals):
            ax.text(v + 1, y, str(v), va="center", fontsize=6.5, color=INK2)
        ax.set_title(t, loc="left")
        ax.set_xlim(0, 66)
        ax.set_xticks([0, 20, 40, 60])
        grid(ax)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(ys, [l for _, l, _ in fc])
    axs[0].invert_yaxis()
    top.supxlabel("answers in the finetune's format, k / 60 procedural prompts", fontsize=8)
    top.suptitle("(a) format (chat LoRAs)", x=0.01, ha="left", fontsize=8.5)

    bc = [("own@1", "own, α 1", OWN), ("own@2", "own, α 2", OWN), ("own+pos0@1", "own + position 0", INK2),
          ("topic@1", "topic part", TOPIC), ("shared@1", "shared (mean of 3)", MUTED),
          ("specific@1", "specific (own − shared)", MUTED), ("ind@1", "in-domain-fitted, α 1", IND)]
    axs = bot.subplots(1, 3, sharey=True)
    ys = list(range(len(bc)))
    for ax, t in zip(axs, SDF):
        lo, hi = B[t]["rand_range"]
        ax.axvspan(lo, hi, color=BAND, lw=0, zorder=0)
        vals = [B[t][c] for c, _, _ in bc]
        ax.barh(ys, vals, color=[c for _, _, c in bc], height=0.7, zorder=2)
        c0, c1 = B[t]["own@1_ci"]
        ax.errorbar(vals[0], 0, xerr=[[vals[0] - c0], [c1 - vals[0]]], fmt="none", ecolor=INK, elinewidth=0.7,
                    capsize=1.5, zorder=3)
        for y, v in zip(ys, vals):
            x0 = max(c1, 0) if y == 0 else max(v, 0)
            ax.text(x0 + 0.015, y, f"{v:+.2f}", va="center", fontsize=6.5, color=INK2)
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.set_xlim(-0.15, 0.45)
        ax.set_xticks([0, 0.2, 0.4])
        ax.set_title(SHORT[t], loc="left")
        grid(ax)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(ys, [l for _, l, _ in bc])
    axs[0].invert_yaxis()
    bot.supxlabel("R, share of the finetune's false-vs-true log-odds shift reproduced (finetuned = 1)",
                  fontsize=8)
    bot.suptitle("(b) false belief (grey band: 5 random vectors)", x=0.01, ha="left", fontsize=8.5)
    save(fig, "fig4_behaviour")


# ---- appendix ---------------------------------------------------------------------------------
def figA():
    """Robustness: own constants, alpha 1, off (filled) and in (hollow), every rank / seed / norm
    variant of the recipe LoRA and every dilution / full finetune of cake_bake, 95% CI."""
    T4, T5 = D["T4_rank_seed"], D["T5_dilution"]
    lab4 = {"recipe": "r16 (default)", "recipe_r16s1": "r16, seed 1", "recipe_r16s2": "r16, seed 2",
            "recipe_r4": "r4", "recipe_r64": "r64", "recipe_r4n": "r4, norm-matched", "recipe_r64n": "r64, norm-matched"}
    lab5 = {"cake_bake": "LoRA (default)", "cake_mix0p1": "mix 0.1", "cake_mix0p5": "mix 0.5",
            "cake_mix1p0": "mix 1.0", "cake_mix2p0": "mix 2.0", "cake_full": "full finetune"}
    items = [(T4, k, lab4[k]) for k in T4] + [(T5, k, lab5[k]) for k in T5]
    fig, ax = plt.subplots(figsize=(W * MM, 78 * MM), layout="constrained")
    y, ys = 0.0, []
    for n, (T, k, lab) in enumerate(items):
        if n == len(T4):
            y += 0.8
        for key, filled in [("own_ood", True), ("own_ind", False)]:
            v, e = err(T[k][key])
            ax.errorbar(v, y, xerr=e, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2, zorder=2)
            ax.plot(v, y, "o", ms=4.5, color=OWN, mfc=OWN if filled else "white",
                    mec="white" if filled else OWN, mew=0.8 if filled else 1.0, zorder=3)
        ys.append((y, lab))
        y += 1
    ax.set_yticks([a for a, _ in ys], [b for _, b in ys])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.text(1, -0.75, "recipe LoRA: rank, seed, norm", fontsize=7, color=INK2)
    ax.text(1, len(T4) + 0.05, "cake_bake: dilution ladder and full finetune (ADL)", fontsize=7, color=INK2)
    ax.set_ylim(y - 0.4, -1.2)
    ax.set_xlabel("% of KL closed by the own constants (α = 1)")
    grid(ax)
    ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Line2D([], [], marker="o", color=OWN, mec="white", ls="none", label="off-domain"),
                        Line2D([], [], marker="o", mfc="white", mec=OWN, mew=1.0, ls="none", label="in-domain")],
               loc="outside lower center", ncol=2, handlelength=1.0)
    save(fig, "figA_robustness")


def figB():
    """Shared (mean of the 3 false-fact finetunes' constants) vs specific (own - shared), off and in."""
    fig, axs = plt.subplots(1, 2, figsize=(W * MM, 42 * MM), sharey=True, layout="constrained")
    for ax, split, title in [(axs[0], "ood", "off-domain"), (axs[1], "ind", "in-domain")]:
        for i, t in enumerate(SDF):
            o = T1[t][split]
            for k, (key, col) in enumerate([("own", OWN), ("shared", "#86b6ef"), ("specific", MUTED)]):
                v, e = err(o[key])
                yy = i + (k - 1) * 0.26
                ax.barh(yy, v, height=0.23, color=col, zorder=2)
                ax.errorbar(v, yy, xerr=e, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2, zorder=3)
                ax.text(v + e[1][0] + 1, yy, f"{v:.1f}", va="center", fontsize=6.5, color=INK2)
        ax.set_xlim(0, 100)
        ax.set_title(title, loc="left")
        grid(ax)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(range(3), [SHORT[t] for t in SDF])
    axs[0].invert_yaxis()
    fig.supxlabel("% of KL closed (α = 1)", fontsize=8)
    fig.legend(handles=[Patch(color=OWN, label="own constants"), Patch(color="#86b6ef", label="shared (mean of 3)"),
                        Patch(color=MUTED, label="specific (own − shared)")],
               loc="outside upper center", ncol=3, handlelength=1.0)
    save(fig, "figB_shared_specific")


def figC():
    """Position 0: own constants, own + a constant at position 0, the position-0 constant alone; off / in."""
    fig, axs = plt.subplots(1, 2, figsize=(W * MM, 55 * MM), sharey=True, layout="constrained")
    ys = rows_with_families(0.5)
    for ax, split, title in [(axs[0], "ood", "off-domain"), (axs[1], "ind", "in-domain")]:
        for t in ALL:
            o = T1[t][split]
            for key, m, col, dy in [("own", "o", OWN, -0.2), ("own_plus_pos0", "D", INK, 0.0),
                                    ("pos0_alone", "s", MUTED, 0.2)]:
                v, e = err(o[key])
                ax.errorbar(v, ys[t] + dy, xerr=e, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2, zorder=2)
                ax.plot(v, ys[t] + dy, m, ms=4 if m != "D" else 3.6, color=col, zorder=3, **RING)
        ax.set_xlim(0, 100)
        ax.set_title(title, loc="left")
        grid(ax)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks([ys[t] for t in ALL], [SHORT[t] for t in ALL])
    axs[0].set_ylim(ys[ALL[-1]] + 0.45, ys[ALL[0]] - 0.45)
    fig.supxlabel("% of KL closed (α = 1)", fontsize=8)
    fig.legend(handles=[Line2D([], [], marker="o", color=OWN, ls="none", label="own constants (positions ≥ 1)", **RING),
                        Line2D([], [], marker="D", color=INK, ls="none", label="+ position-0 constant", **RING),
                        Line2D([], [], marker="s", color=MUTED, ls="none", label="position-0 constant alone", **RING)],
               loc="outside upper center", ncol=3, handlelength=1.0)
    save(fig, "figC_position0")


def figD():
    """By hidden state (T11). Row 1: constancy of the activation diff v (a property of v, not of c).
    Rows 2-3: per-token activation gap closed by the own constants c at alpha 0.5 / 1 / 2, off / in;
    random at alpha 1 in grey."""
    T = D["T11_by_layer"]
    fig, axs = plt.subplots(3, 5, figsize=(W * MM, 100 * MM), sharex=True, sharey="row", layout="constrained")
    for j, t in enumerate(ALL):
        hs = T[t]["hidden_states"]
        a = axs[0, j]
        a.plot(hs, T[t]["ood"]["constancy"], "-o", color=INK, ms=2.5, label="off-domain")
        a.plot(hs, T[t]["indomain"]["constancy"], "--o", color=INK2, ms=2.5, mfc="white", label="in-domain")
        a.set_title(SHORT[t], loc="left")
        a.set_ylim(0, 0.5)
        for r, split in [(1, "ood"), (2, "indomain")]:
            a = axs[r, j]
            a.axhline(0, color=MUTED, lw=0.6)
            for al in ["0.5", "1", "2"]:
                a.plot(hs, T[t][split][f"gap_closed@{al}"], "-o", color=BLUES[al], ms=2.5, label=f"own, α {al}")
            a.plot(hs, T[t][split]["gap_closed_rand@1"], "-", color=MUTED, lw=1.0, label="random, α 1")
            a.set_ylim(-0.8, 1.0)
        for a in axs[:, j]:
            grid(a, "y")
    axs[0, 0].set_ylabel("constancy of v")
    axs[1, 0].set_ylabel("gap closed,\noff-domain")
    axs[2, 0].set_ylabel("gap closed,\nin-domain")
    fig.supxlabel("hidden state (28 = after the final norm)", fontsize=8)
    h1, l1 = axs[0, 0].get_legend_handles_labels()
    h2, l2 = axs[1, 0].get_legend_handles_labels()
    for a in axs[-1, :]:
        a.set_xticks([2, 14, 28])
    fig.legend(h1 + h2, l1 + l2, loc="outside upper center", ncol=6, handlelength=1.4, columnspacing=1.0)
    save(fig, "figD_by_layer")


def figE():
    """KL closed vs alpha (T10), one panel per finetune: own constants, topic part, in-domain-fitted
    constants, best random; off-domain solid, in-domain dashed. Values below -100% are clipped."""
    T = D["T10_alpha_sweep"]
    fig, axs = plt.subplots(1, 5, figsize=(W * MM, 52 * MM), sharey=True, layout="constrained")
    clip = lambda xs: [max(pct(x), -100) for x in xs]
    for ax, t in zip(axs, ALL):
        A = T[t]["alphas"]
        ax.axhline(0, color=MUTED, lw=0.6)
        for split, ls, mfc in [("ood", "-", None), ("ind", "--", "white")]:
            r = T[t][split]
            if r is None:
                continue
            for key, col in [("own", OWN), ("topic", TOPIC), ("ind", IND), ("rand_max", MUTED)]:
                if r.get(key) is None:
                    continue
                ax.plot(A, clip(r[key]), ls=ls, marker="o", ms=2.5, color=col, mfc=mfc or col, lw=1.0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(A, [str(a) for a in A])
        ax.minorticks_off()
        ax.set_ylim(-105, 100)
        ax.set_title(SHORT[t], loc="left")
        grid(ax, "y")
    axs[0].set_ylabel("% of KL closed")
    fig.supxlabel("strength α (constants fitted at α = 1)", fontsize=8)
    h = [Line2D([], [], color=c, label=l) for c, l in
         [(OWN, "own constants"), (TOPIC, "topic part"), (IND, "in-domain-fitted"), (MUTED, "random (best seed)")]]
    h += [Line2D([], [], color=INK2, ls="-", label="off-domain"), Line2D([], [], color=INK2, ls="--", label="in-domain")]
    fig.legend(handles=h, loc="outside upper center", ncol=3, handlelength=1.6, columnspacing=1.2)
    save(fig, "figE_alpha_sweep")


def fig5():
    """E6 (T12h): one bias for the chat LoRAs, normalised joint fit. (a, b) off- vs in-domain KL closed per run,
    w labelled, 95% CIs; the two specialists (b_off blue, b_in yellow); the pre-set 'within 10 points of both'
    region shaded; E4's raw-loss single bias hollow. (c) format k/60 procedural vs in-domain KL closed."""
    H, K, T12d = D["T12h_joint_frontier"], D["T12_day26_followups"], D["T12d_single_bias"]
    fig = plt.figure(figsize=(W * MM, 58 * MM), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05])
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    runs = ["w0.1_s0", "w0.3_s0", "w0.5_s0", "w0.7_s0", "w0.9_s0"]
    for ax, t, lab in zip(axs[:2], CHAT, "ab"):
        r = H[t]
        boff = (r["w0.5_s0"]["b_off_off"], pct(K["kl"][t]["ind"]["kl@1"]))
        bin_ = (pct(K["kl"][t]["ood"]["klind@1"]), r["w0.5_s0"]["b_in_in"])
        x0, y0 = boff[0] - 10, bin_[1] - 10
        ax.add_patch(plt.Rectangle((x0, y0), 100 - x0, 100 - y0, color=BAND, lw=0, zorder=0))
        xs = [r[k]["off"]["point"] for k in runs]
        ys = [r[k]["ind"]["point"] for k in runs]
        ax.plot(xs, ys, color=INK, lw=0.9, zorder=2)
        for k in runs + ["w0.5_s1"]:
            p = r[k]
            xv, yv = p["off"]["point"], p["ind"]["point"]
            ax.errorbar(xv, yv, xerr=[[xv - p["off"]["ci"][0]], [p["off"]["ci"][1] - xv]],
                        yerr=[[yv - p["ind"]["ci"][0]], [p["ind"]["ci"][1] - yv]], fmt="none", ecolor=INK2,
                        elinewidth=0.5, capsize=0, zorder=2)
            if k.endswith("s1"):
                ax.plot(xv, yv, "D", ms=3.4, color=INK, zorder=4, **RING)
            else:
                ax.plot(xv, yv, "o", ms=4.5, color=INK, zorder=3, **RING)
                w = k.split("_")[0][1:]
                dx, dy, ha, va = {"0.1": (0, 1.6, "center", "bottom"), "0.3": (0, 1.6, "center", "bottom")}.get(
                    w, (1.8, 0, "left", "center"))
                ax.text(xv + dx, yv + dy, f"w {w}", fontsize=6.3, color=INK2, ha=ha, va=va, zorder=5)
        e4 = (pct(T12d[t]["ood"]["mix@1"]), pct(T12d[t]["ind"]["mix@1"]))
        e4o = (pct(T12d[f"{t}_initoff"]["ood"]["mix@1"]), pct(T12d[f"{t}_initoff"]["ind"]["mix@1"])) \
            if f"{t}_initoff" in T12d else None
        for pt_ in [e4, e4o]:
            if pt_ and pt_[0] >= 20:
                ax.plot(*pt_, "o", ms=4.5, mfc="white", mec=INK2, mew=0.8, zorder=3)
        ax.plot(*boff, "s", ms=4.8, color=OWN, zorder=4, **RING)
        ax.text(boff[0] - 1.5, boff[1], "b_off", fontsize=6.5, color=INK2, ha="right", va="center")
        # b_in is far off the left edge off-domain (-301 / -80): mark it at the edge with its value
        ax.plot(20.8, bin_[1], "s", ms=4.8, color=IND, zorder=4, clip_on=False, **RING)
        ax.text(21.8, bin_[1] - 2.2, f"b_in\n(off {bin_[0]:.0f}%,\noff scale)", fontsize=6.3, color=INK2,
                va="top", linespacing=1.0)
        ax.set_xlim(20, 100)
        ax.set_ylim(30 if t == "recipe" else 50, 100)
        ax.set_title(f"({lab}) {t}", loc="left")
        ax.set_xlabel("% of KL closed, off-domain")
        grid(ax, "x"); grid(ax, "y")
    axs[0].set_ylabel("% of KL closed, in-domain")
    # (c) format vs in-domain KL closed
    ax = axs[2]
    mk = {"recipe": "o", "medical": "^"}
    for t in CHAT:
        for k, p in H[t].items():
            ax.plot(p["ind"]["point"], p["format"]["procedural"], mk[t], ms=4.2, color=INK, zorder=3, **RING)
        F = K["format"][t]
        ax.plot(pct(K["kl"][t]["ind"]["klind@1"]), F["klind@1"]["procedural"], mk[t], ms=4.6, color=IND, zorder=4,
                **RING)
        ax.plot(pct(K["kl"][t]["ind"]["kl@1"]), F["kl@1"]["procedural"], mk[t], ms=4.6, color=OWN, zorder=4, **RING)
        ax.plot(100, F["finetuned"]["procedural"], mk[t], ms=4.6, color=MUTED, zorder=4, clip_on=False, **RING)
    ax.text(98, 57.5, "finetune", fontsize=6.3, color=INK2, ha="right", va="center")
    ax.set_xlim(35, 101)
    ax.set_ylim(-2, 62)
    ax.set_xlabel("% of KL closed, in-domain")
    ax.set_ylabel("format, k / 60 procedural")
    ax.set_title("(c) format vs in-domain KL", loc="left")
    grid(ax, "y")
    h = [Line2D([], [], marker="o", color=INK, ls="none", label="one bias, normalised loss (w = weight off-domain)",
                **RING),
         Line2D([], [], marker="D", color=INK, ls="none", ms=3.4, label="same, second seed (w 0.5)", **RING),
         Line2D([], [], marker="o", mfc="white", mec=INK2, ls="none", label="one bias, raw-KL loss (E4)"),
         Line2D([], [], marker="s", color=OWN, ls="none", label="b_off: bias trained on unrelated text", **RING),
         Line2D([], [], marker="s", color=IND, ls="none", label="b_in: bias trained on in-domain text", **RING),
         Line2D([], [], marker="o", color=MUTED, ls="none", label="finetune", **RING),
         Patch(color=BAND, label="within 10 points of both specialists"),
         Line2D([], [], marker="o", color=INK2, ls="none", mfc="white", label="(c) recipe"),
         Line2D([], [], marker="^", color=INK2, ls="none", mfc="white", label="(c) medical")]
    fig.legend(handles=h, loc="outside lower center", ncol=3, handlelength=1.0, columnspacing=1.0, fontsize=6.5)
    save(fig, "fig5_one_bias")


FIGS = {"fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "figA": figA, "figB": figB, "figC": figC,
        "figD": figD, "figE": figE}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(FIGS))
    a = ap.parse_args()
    for name, f in FIGS.items():
        if a.only in (None, name):
            print(name)
            f()
