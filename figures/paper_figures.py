"""Figures 3 to 10 of the paper. Usage: python figures/paper_figures.py <output folder>"""
import sys
from pathlib import Path
import base_figures as b
from base_figures import *

T3 = {"D-FINE-S": [46.304, 43.650, 43.441], "Edge loss": [46.582, 47.011, 47.047], "Edge loss\n+ ramp-up": [43.224, 47.604, 44.688],
      "Edge loss\n+ gate": [45.225, 45.531, 45.667], "SGER\n(full)": [46.569, 48.415, 47.071]}
DET = [("YOLOv8s", 40.498), ("YOLOv8n", 40.908), ("YOLO11n", 41.190), ("RF-DETR-S", 42.030), ("YOLO26n", 42.509), ("YOLO26m", 42.600), ("YOLO11s", 43.093), ("D-FINE-S", 43.650), ("YOLO26s", 45.073), ("RT-DETR-L", 45.726), ("SGER", 48.415)]
GAIN = {"AP$_{50:95}$": (2.886, 2.341), "AP$_{50}$": (2.674, 1.936), "AP$_{75}$": (4.609, 6.021), "AP$_s$": (4.304, 2.277), "AP$_m$": (1.711, 3.436), "AP$_l$": (2.933, 3.653)}


def gate_gradient():
    g = pd.read_csv(b.DATA / "gradient_sensitivity.csv"); g = g[g.perturbation == "right-edge expansion"]
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.7), layout="constrained")
    a = ax[0, 0]; w = np.linspace(2, 128, 400)
    for d, l in ((2, ":"), (4, "-"), (8, "--")): a.plot(w, d / np.maximum(w, 8), color=TEAL, ls=l, lw=1.6, label=f"{d} px")
    a.set(xlabel="Target width (px)", ylabel="Normalized residual $e$", title="Scale normalization", xticks=[8, 32, 64, 96, 128], ylim=(0, 1.08)); a.legend(title="Edge error", title_fontsize=7)
    a = ax[0, 1]; s = np.linspace(0, 100, 501); a.plot(s, np.clip((64 - s) / 32, 0, 1), color=TEAL, lw=1.8); a.axvspan(32, 64, color="#EAF4F2", zorder=0)
    a.set(xlabel="Target scale $s$ (px)", ylabel="Gate $g(s)$", xticks=[0, 16, 32, 48, 64, 80, 96], yticks=[0, .25, .5, .75, 1], title="Scale gate")
    e = np.linspace(-4, 4, 401)
    for a, ys, yl, ti in ((ax[0, 2], (abs(e), e * e / 2, np.sqrt(1 + e * e) - 1), "Penalty", "Residual penalty"), (ax[1, 0], (np.where(abs(e) < 1e-9, np.nan, np.sign(e)), e, e / np.sqrt(1 + e * e)), "Derivative", "Influence of the residual")):
        for y, c, l, n, k in zip(ys, (GREY, "#C9772B", TEAL), (":", "--", "-"), ("L1", "Quadratic", "Pseudo-Huber"), (1.3, 1.3, 1.8)): a.plot(e, y, color=c, ls=l, lw=k, label=n)
        a.set(xlabel="Normalized residual $e$", ylabel=yl, title=ti, xticks=[-4, -2, 0, 2, 4])
    ax[0, 2].legend(loc="upper center"); ax[0, 2].set_ylim(-.3, 9.5)
    a = ax[1, 1]
    for z, l in ((16, "-"), (48, "--"), (96, ":")):
        r = g[(g["size"] == z) & (g.method == "SGER residual")]; a.plot(r["shift"], r.gradient_norm * 1e3, color=TEAL, ls=l, lw=1.6, label=f"{z} px")
    a.set(xlabel="Right-edge error (px)", ylabel="Gradient norm (10$^{-3}$/px)", title="SGER gradient by object size", ylim=(-.5, 18)); a.legend(title="Object size", title_fontsize=7, loc="upper left", ncols=3, columnspacing=.9, handlelength=1.7)
    a = ax[1, 2]; col = ["#4C72B0", "#DD8452", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C", TEAL]; ls = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), "-"]
    for m, c, l in zip(METHODS, col, ls):
        r = g[(g["size"] == 16) & (g.method == m)]; a.plot(r["shift"], r.gradient_norm * 1e3, color=c, ls=l, lw=1.8 if m == METHODS[6] else 1.1, label=m.replace(" (s=1)", "").replace(" residual", ""))
    a.set(xlabel="Right-edge error (px)", ylabel="Gradient norm (10$^{-3}$/px)", title="All losses, 16 px object", ylim=(0, 108)); a.legend(loc="upper center", ncols=2, columnspacing=.9, handlelength=1.9, labelspacing=.25)
    for a, l in zip(ax.flat, "abcdef"): letter(a, l)
    save(fig, "fig04_gate-gradient")


def detectors():
    fig, a = plt.subplots(figsize=(5, 3.4), layout="constrained")
    for i, (n, v) in enumerate(DET):
        c = {"SGER": TEAL, "D-FINE-S": BLUE}.get(n, GREY); a.plot([39.5, v], [i, i], color="#DDDDDD", lw=1.2, zorder=1); a.plot(v, i, "o", color=c, ms=6, label="Seed 42" if i == 0 else None, zorder=3)
    for n, i, c in (("D-FINE-S", 7, BLUE), ("SGER\n(full)", 10, TEAL)):
        v = np.array(T3[n]); a.errorbar(v.mean(), i - .3, xerr=v.std(ddof=1), fmt="D", mfc="white", mec=c, color=c, ms=5, capsize=2.5, lw=1.2)
    a.set(yticks=range(11), xlim=(39.5, 49.5), xlabel="Test AP$_{50:95}$ (%)"); a.set_yticklabels([n for n, _ in DET])
    a.legend(handles=[Line2D([], [], marker="o", ls="", color=GREY, label="Seed 42"), Line2D([], [], marker="D", ls="", mfc="white", mec=INK, label="Three-seed mean ± SD")], loc="lower right")
    save(fig, "fig06_detectors")


def seeds():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.35])); a = ax[0]
    d, s = T3["D-FINE-S"], T3["SGER\n(full)"]
    for i in range(3): a.plot([i - .16, i + .16], [d[i], s[i]], color="#BBBBBB", lw=1, zorder=1); a.text(i + .24, s[i], ("+0.26", "+4.77", "+3.63")[i], fontsize=7, va="center")
    a.plot(np.arange(3) - .16, d, "s", color=BLUE, ms=5.5, label="D-FINE-S"); a.plot(np.arange(3) + .16, s, "o", color=TEAL, ms=5.5, label="SGER")
    a.set(xticks=range(3), xlim=(-.5, 2.75), ylim=(42.5, 50), xlabel="Seed", ylabel="Test AP$_{50:95}$ (%)"); a.set_xticklabels(SEEDS); a.legend(loc="upper left", ncols=2, columnspacing=.9)
    a = ax[1]; a.axhline(0, color=GREY, lw=.7)
    for i, (m, sd) in enumerate(GAIN.values()): a.errorbar(i, m, yerr=sd, fmt="o", color=TEAL, ms=5.5, capsize=3, lw=1.2); a.text(i + .13, m, f"+{m:.2f}", fontsize=7, va="center")
    a.set(xticks=range(6), xlim=(-.4, 5.7), ylabel="Mean gain ± SD (pp)"); a.set_xticklabels(list(GAIN))
    for a, l in zip(ax, "ab"): letter(a, l)
    save(fig, "fig07_seeds-gains")


def ablation():
    fig, a = plt.subplots(figsize=(5, 3), layout="constrained")
    for i, (n, v) in enumerate(T3.items()):
        c = {0: BLUE, 4: TEAL}.get(i, GREY)
        for k, mk in enumerate("os^"): a.plot(i + (k - 1) * .16, v[k], mk, color=c, ms=5.5)
        a.plot([i - .3, i + .3], [np.mean(v)] * 2, color=c, lw=2, zorder=0); a.text(i + .33, np.mean(v), f"{np.mean(v):.2f}", fontsize=7, va="center")
    a.set(xticks=range(5), xlim=(-.5, 4.75), ylim=(42.6, 50), ylabel="Test AP$_{50:95}$ (%)"); a.set_xticklabels(list(T3))
    a.legend(handles=[Line2D([], [], marker=m, ls="", color=GREY, label=f"Seed {s}") for m, s in zip("os^", SEEDS)] + [Line2D([], [], color=GREY, lw=2, label="Mean")], loc="upper center", ncols=4, columnspacing=1)
    save(fig, "fig08_ablation")


def localization():
    P = pd.read_csv(b.DATA.parents[1] / "results/paired_localization.csv"); P = P[P.threshold == .25]
    G = [("All\nobjects", P.scale != ""), ("Small\nobjects", P.scale == "small"), ("Drones", P.category == "Drone"), ("Small\ndrones", (P.category == "Drone") & (P.scale == "small"))]
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5), layout="constrained")
    for a, f, yl, yl2 in ((ax[0, 0], lambda t, m: 100 * (1 - t[m + "_match"].mean()), "Missed objects (%)", (0, 31)), (ax[0, 1], lambda t, m: 100 * t[m + "_iou"].mean(), "Mean IoU, missed = 0 (%)", (0, 82))):
        for j, (m, n, c, mk, _) in enumerate(MODELS):
            V = np.array([[f(P[(P.seed == s) & w], m) for _, w in G] for s in SEEDS]); xx = np.arange(4) + (j - .5) * .38
            a.bar(xx, V.mean(0), .34, color=c, alpha=.35, ec=c, lw=.8, label=n)
            for i in range(3): a.plot(xx + (i - 1) * .09, V[i], mk, color=c, ms=3)
            for z, v, top in zip(xx, V.mean(0), V.max(0)): a.text(z, top + yl2[1] * .02, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        a.set(xticks=range(4), ylabel=yl, ylim=yl2); a.set_xticklabels([n for n, _ in G]); a.legend(loc="upper right", ncols=2)
    x = np.linspace(0, 1, 401)
    for a, (n, w) in zip(ax[1], (G[1], G[3])):
        q = P[w]
        for m, lab, c, _, l in MODELS:
            E = [(q[q.seed == s][m + "_iou"].values[:, None] > x).mean(0) * 100 for s in SEEDS]
            for y in E: a.plot(x, y, color=c, lw=.5, alpha=.35)
            a.plot(x, np.mean(E, 0), color=c, ls=l, lw=1.8, label=lab)
        a.set(xlim=(.5, 1), ylim=(0, 100), xlabel="IoU threshold", ylabel="Objects above threshold (%)", title=f"{n.replace(chr(10), ' ')} (n = {len(q) // 3})"); a.legend(loc="upper right")
    for a, l in zip(ax.flat, "abcd"): letter(a, l)
    save(fig, "fig09_localization")


def confusion():
    M = [("D-FINE-S", "Blues", [[198, 3, 34, 19], [3, 386, 0, 47], [5, 4, 217, 37], [41, 75, 27, np.nan]]), ("SGER", "Blues", [[218, 0, 25, 11], [1, 394, 0, 41], [8, 0, 222, 33], [59, 79, 44, np.nan]])]
    L = ["Airplane", "Drone", "Helicopter", "Background"]; fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
    for a, (n, cm, V), l in zip(ax, M, "ab"):
        V = np.array(V); R = np.nan_to_num(V / np.nansum(V, 1, keepdims=True)); a.imshow(R, cmap=cm, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4): a.text(j, i, "–" if np.isnan(V[i, j]) else int(V[i, j]), ha="center", va="center", color="white" if R[i, j] > .6 else INK, fontsize=8)
        a.set(xticks=range(4), yticks=range(4), xlabel="Predicted class", title=n); a.set_xticklabels(L); a.set_yticklabels(L); a.tick_params(length=0)
        for sp in a.spines.values(): sp.set_visible(False)
        letter(a, l)
    ax[0].set_ylabel("Actual class"); save(fig, "fig10_confusion")


def main(out, check=None):
    b.DATA, b.OUT, b.CHECK = Path(__file__).parent / "data", Path(out), check; b.OUT.mkdir(parents=True, exist_ok=True)
    b.figure1(); b.figure2(); gate_gradient(); detectors(); seeds(); ablation(); localization(); confusion();
    for o, n in (("Figure_1_SGER_framework", "fig03_framework"), ("Figure_2_loss_landscape", "fig05_loss-landscape")):
        for e in ("png", "pdf", "svg", "tiff"): (b.OUT / f"{o}.{e}").replace(b.OUT / f"{n}.{e}")


if __name__ == "__main__":
    main(sys.argv[1])
