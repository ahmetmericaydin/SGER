"""Shared style, loss definitions, and the drawings of Figures 3 and 5."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

BLUE, TEAL, GREEN, INK, GREY = "#2F6FB0", "#00796B", "#3BB143", "#333333", "#8A8A8A"
MODELS = [("native", "D-FINE-S", BLUE, "s", "--"), ("sger", "SGER", TEAL, "o", "-")]
SEEDS = [0, 42, 2026]
SCALES = ["small", "medium", "large"]
EDGES = ["left", "top", "right", "bottom"]
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "pdf.fonttype": 42,
    "svg.fonttype": "none", "mathtext.fontset": "dejavusans", "savefig.dpi": 600})
CHECK = globals().get("CHECK")  # optional layout check supplied by the caller


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    Image.open(OUT / f"{name}.png").convert("RGB").save(OUT / f"{name}.tiff", dpi=(600, 600), compression="tiff_lzw")
    if CHECK:
        CHECK(fig, str(OUT / f"{name}.png"))
    plt.close(fig)


def letter(ax, s, dx=-0.02, dy=1.03, ha="right"):
    ax.text(dx, dy, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", ha=ha, va="bottom")


# ---------------------------------------------------------------- loss definitions (from the bundle's analysis.py)
METHODS = ["GIoU", "CIoU", "EIoU", "WIoU-v1", "NWD", "Shape-IoU (s=1)", "SGER residual"]


def losses(p, g):
    pw, ph = np.moveaxis(p[..., 2:] - p[..., :2], -1, 0)
    gw, gh = g[2:] - g[:2]
    wh, gwh = p[..., 2:] - p[..., :2], g[2:] - g[:2]
    iw = np.maximum(0, np.minimum(p[..., 2:], g[2:]) - np.maximum(p[..., :2], g[:2]))
    inter = iw.prod(-1)
    u = pw * ph + gw * gh - inter
    enc = np.maximum(p[..., 2:], g[2:]) - np.minimum(p[..., :2], g[:2])
    enc2 = (enc ** 2).sum(-1)
    d = (p[..., 2:] + p[..., :2]) / 2 - (g[2:] + g[:2]) / 2
    l, rho2 = 1 - inter / u, (d * d).sum(-1)
    dist = rho2 / enc2
    v = 4 / np.pi ** 2 * (np.arctan(gw / gh) - np.arctan(pw / ph)) ** 2
    ci = l + dist + v / np.maximum(l + v, 1e-15) * v
    ei = l + dist + ((wh - gwh) ** 2 / enc ** 2).sum(-1)
    nw = 1 - np.exp(-np.sqrt(rho2 + ((wh - gwh) ** 2).sum(-1) / 4) / 12.8)
    ww, hh = 2 * gw / (gw + gh), 2 * gh / (gw + gh)
    ow, oh = hh * abs(pw - gw) / np.maximum(pw, gw), ww * abs(ph - gh) / np.maximum(ph, gh)
    sh = l + (hh * d[..., 0] ** 2 + ww * d[..., 1] ** 2) / enc2 + .5 * ((1 - np.exp(-ow)) ** 4 + (1 - np.exp(-oh)) ** 4)
    e = (p - g) / np.tile(np.maximum(gwh, 8), 2)
    sg = np.clip((64 - np.sqrt(gw * gh)) / 32, 0, 1) * (np.sqrt(1 + e ** 2) - 1).mean(-1)
    return np.stack([l + 1 - u / enc.prod(-1), ci, ei, l * np.exp(rho2 / enc2), nw, sh, sg], -1)


def square(s):
    return np.array([320 - s / 2, 320 - s / 2, 320 + s / 2, 320 + s / 2])


# ---------------------------------------------------------------- Figure 1
def figure1():
    fig = plt.figure(figsize=(7.1, 4.44))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 72); ax.set_ylim(0, 45); ax.axis("off")

    def box(x, y, w, h, t, fc="white", ec=INK, ls="-", fs=7.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc=fc, ec=ec, ls=ls, lw=.8, zorder=2))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.3, zorder=3)

    def arr(a, b, c=INK, st="-|>", lw=1):
        ax.annotate("", xy=b, xytext=a, zorder=4, arrowprops=dict(arrowstyle=st, color=c, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=8))

    ax.text(.4, 43.4, "(a)", fontsize=9, fontweight="bold", va="center"); ax.text(3.4, 43.4, "Matched box, final decoder layer", fontsize=8, va="center")
    gx, gy, gw, gh = 5.5, 26.5, 13.5, 9.5; px, py, pw, ph = 8.4, 24.3, 14, 14
    ax.add_patch(Rectangle((gx, gy), gw, gh, fc="#EEF8EF", ec=GREEN, lw=1.5, ls="--", zorder=1)); ax.add_patch(Rectangle((px, py), pw, ph, fc="none", ec=TEAL, lw=1.5, zorder=2))
    for a, b, t, xy in (((gx, 31), (px, 31), r"$\Delta_l$", (6.9, 32.3)), ((gx + gw, 31), (px + pw, 31), r"$\Delta_r$", (20.7, 32.3)),
                        ((13.6, gy + gh), (13.6, py + ph), r"$\Delta_t$", (15, 37.1)), ((13.6, gy), (13.6, py), r"$\Delta_b$", (15, 25.3))):
        arr(a, b, "black"); ax.text(*xy, t, fontsize=8, ha="center", va="center", zorder=5)
    arr((gx, 22.6), (gx + gw, 22.6), GREEN, "<->"); ax.text(gx + gw / 2, 21.3, "$w$", ha="center", va="center", fontsize=8)
    arr((3.9, gy), (3.9, gy + gh), GREEN, "<->"); ax.text(2.6, gy + gh / 2, "$h$", ha="center", va="center", fontsize=8)
    ax.plot([3, 5.4], [40.7] * 2, color=GREEN, lw=1.5, ls="--"); ax.text(6, 40.7, "Ground truth", fontsize=7.2, va="center")
    ax.plot([15, 17.4], [40.7] * 2, color=TEAL, lw=1.5); ax.text(18, 40.7, "Prediction", fontsize=7.2, va="center")

    ax.text(26.4, 43.4, "(b)", fontsize=9, fontweight="bold", va="center"); ax.text(29.4, 43.4, "SGER loss (training only, no learnable parameters)", fontsize=8, va="center")
    ax.add_patch(FancyBboxPatch((26.6, 20.8), 44.8, 20.8, boxstyle="round,pad=0,rounding_size=.8", fc="#EAF4F2", ec=TEAL, ls="--", lw=.9, zorder=0))
    box(27.6, 33.6, 12.8, 6.6, "Edge residual\nextraction\n" + r"$\Delta_l,\Delta_t,\Delta_r,\Delta_b$")
    box(42.6, 33.6, 12.8, 6.6, "Scale-aware normalization\n" + r"$e_{l,r}=\Delta_{l,r}\,/\,\max(w,8)$" + "\n" + r"$e_{t,b}=\Delta_{t,b}\,/\,\max(h,8)$", fs=6.9)
    box(57.6, 33.6, 12.8, 6.6, "Pseudo-Huber penalty\n" + r"$\rho(e)=\sqrt{1+e^2}-1$")
    box(27.6, 22.4, 12.8, 6.6, "Target scale\n" + r"$s=\sqrt{w\,h}$ (pixels)")
    box(42.6, 22.4, 12.8, 6.6, "Scale gate\n" + r"$g(s)=1$ for $s\leq 32$" + "\n" + r"$g(s)=0$ for $s\geq 64$")
    box(57.6, 22.4, 12.8, 6.6, "Gated mean of four edges\n" + r"$\mathcal{L}_{SGER}=g(s)\,\overline{\rho(e)}$", fc="#CFE7E3")
    arr((22.6, 36.9), (27.6, 36.9)); arr((gx + gw, 27.6), (27.6, 27.6), GREEN)
    for y in (36.9, 25.7): arr((40.4, y), (42.6, y)); arr((55.4, y), (57.6, y))
    arr((64, 33.6), (64, 29))

    ax.text(.4, 18.4, "(c)", fontsize=9, fontweight="bold", va="center"); ax.text(3.4, 18.4, "Progressive weight", fontsize=8, va="center")
    a2 = fig.add_axes([.075, .1, .235, .255]); t = np.arange(1, 101); a2.plot(t, .5 * np.clip((t - 10) / 20, 0, 1), color=TEAL, lw=1.6)
    a2.axvspan(10, 30, color="#EAF4F2", zorder=0); a2.set(xlim=(0, 101), ylim=(-.02, .56), xticks=[1, 10, 30, 65, 100], yticks=[0, .25, .5], xlabel="Epoch $t$", ylabel=r"$\lambda(t)$")

    ax.text(26.4, 18.4, "(d)", fontsize=9, fontweight="bold", va="center"); ax.text(29.4, 18.4, "Integration into the native D-FINE-S objective", fontsize=8, va="center")
    box(27.6, 9.8, 12.8, 6.4, "D-FINE-S\ndecoder outputs", fc="#E3ECF6", ec=BLUE)
    box(27.6, 1.4, 12.8, 6.4, "Native D-FINE loss\n" + r"$\mathcal{L}_{base}$ (unchanged)", fc="#E3ECF6", ec=BLUE)
    box(45.4, 5.6, 25, 6.4, r"$\mathcal{L}_{total}=\mathcal{L}_{base}+\lambda(t)\,\mathcal{L}_{SGER}$", fs=8.5)
    arr((34, 9.8), (34, 7.8)); arr((40.4, 4.6), (45.4, 7.6)); arr((64, 22.4), (64, 12), TEAL, lw=1.3)
    ax.text(57.9, 2.9, "Inference graph and parameter count\nidentical to D-FINE-S (10,223,009)", ha="center", va="center", fontsize=7.2, linespacing=1.3)
    save(fig, "Figure_1_SGER_framework")


# ---------------------------------------------------------------- Figure 2
def figure2():
    d = pd.read_csv(DATA / "loss_landscape.csv")
    q = np.linspace(-24, 24, 49); X, Y = np.meshgrid(q, q)
    for s in (16, 48, 96):  # the 1-D panels reuse these definitions, so confirm they reproduce the measured surfaces
        Z = losses(square(s) + np.stack([X, Y, X, Y], -1), square(s))
        for j, m in enumerate(METHODS):
            assert np.allclose(Z[..., j].ravel(), d[(d["size"] == s) & (d.method == m)].sort_values(["dy", "dx"]).loss, atol=1e-9)
    fig = plt.figure(figsize=(7.2, 5.5), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[3.35, 2.1])
    ax = top.subplots(3, 7, sharex=True, sharey=True)
    vmax = d[d.method.isin(METHODS[:6])].loss.max(); smax = d[d.method == METHODS[6]].loss.max()
    for i, s in enumerate((16, 48, 96)):
        for j, m in enumerate(METHODS):
            z = d[(d["size"] == s) & (d.method == m)].pivot(index="dy", columns="dx", values="loss").values
            a = ax[i, j]; im = a.imshow(z, origin="lower", extent=[-24.5, 24.5, -24.5, 24.5], cmap="viridis" if j < 6 else "magma", vmin=0, vmax=vmax if j < 6 else smax, rasterized=True)
            if z.max() > 1e-6: a.contour(q, q, z, levels=4, colors="white", linewidths=.4, alpha=.8)
            a.set_xticks([-20, 0, 20]); a.set_yticks([-20, 0, 20])
            for sp in a.spines.values(): sp.set_visible(False)
            if i == 0: a.set_title(m.replace(" (s=1)", "").replace(" residual", ""), fontsize=8)
            if j == 0: a.set_ylabel(f"{s} × {s} px\n$\\Delta y$ (px)")
            if i == 2: a.set_xlabel(r"$\Delta x$ (px)")
            if j == 5: im0 = im
    ax[2, 6].text(0, 0, "gate = 0", color="white", ha="center", va="center", fontsize=7)
    top.colorbar(im0, ax=ax[:, :], location="right", shrink=.8, pad=.01, aspect=30, label="Loss (GIoU to Shape-IoU)")
    top.colorbar(im, ax=ax[:, :], location="right", shrink=.8, pad=.01, aspect=30, label="SGER residual loss")
    ax[0, 0].text(-.62, 1.22, "(a)", transform=ax[0, 0].transAxes, fontsize=9, fontweight="bold")
    bx = bot.subplots(1, 3, sharey=True); u = np.linspace(-8, 32, 161)
    col = ["#4C72B0", "#DD8452", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C", TEAL]; ls = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), "-"]
    for a, s, l in zip(bx, (16, 48, 96), "bcd"):
        Z = losses(square(s) + u[:, None] * np.array([0, 0, 1, 0]), square(s))
        for j, m in enumerate(METHODS): a.plot(u, Z[:, j], color=col[j], ls=ls[j], lw=2 if j == 6 else 1.1, label=m.replace(" residual", ""))
        a.set_title(f"{s} × {s} px"); a.set_xlabel("Right-edge size error (px)"); a.set_xticks([-8, 0, 8, 16, 24, 32]); letter(a, l)
    bx[0].set_ylabel("Loss"); bot.legend(*bx[0].get_legend_handles_labels(), loc="outside lower center", ncols=7, columnspacing=1.1, handlelength=2.2)
    save(fig, "Figure_2_loss_landscape")
