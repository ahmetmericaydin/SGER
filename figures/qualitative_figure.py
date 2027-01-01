"""Figure 11: selected small test objects (seed 42). Usage: python qualitative_figure.py sger_ornekler.zip"""
import io, json, os, sys, zipfile
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "path"})
BLUE, TEAL, GREEN, STATUS = "#2F6FB0", "#00796B", "#3BB143", "#333333"
Z = zipfile.ZipFile(sys.argv[1]); nm = {os.path.basename(n): n for n in Z.namelist()}
by = {c["image_id"]: c for c in json.loads(Z.read(nm["cases.json"]))["cases"]}
pick, half = [2846, 6432, 11386, 6577], 36


def iou(p, q):
    p, q = np.array(p), np.array(q); i = np.maximum(0, np.minimum(p[2:], q[2:]) - np.maximum(p[:2], q[:2])).prod()
    return i / ((p[2:] - p[:2]).prod() + (q[2:] - q[:2]).prod() - i)


def rect(a, b, c, ls="-", lw=1.4):
    a.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=c, lw=lw, ls=ls, path_effects=[pe.Stroke(linewidth=lw + 1.1, foreground="white"), pe.Normal()]))


fig, ax = plt.subplots(3, 4, figsize=(7.08, 6.3), layout="constrained")
for k, i in enumerate(pick):
    c = by[i]; im = Image.open(io.BytesIO(Z.read(nm[f"image_{i}.png"]))); g = np.array(c["gt"]); x0, y0 = np.clip((g[:2] + g[2:]) / 2 - half, 0, 640 - 2 * half)
    for r in range(3):
        a = ax[r, k]; a.imshow(im, interpolation="none"); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
        if r == 0:
            rect(a, (x0, y0, x0 + 2 * half, y0 + 2 * half), "#222222", lw=1); a.set_title(c["category"], fontsize=9, loc="center")
            a.text(0, 1.03, f"({'abcd'[k]})", transform=a.transAxes, fontweight="bold", fontsize=10, va="bottom"); continue
        m = ("D-FINE-S", "SGER")[r - 1]; a.set_xlim(x0, x0 + 2 * half); a.set_ylim(y0 + 2 * half, y0); rect(a, g, GREEN, "--", 1.2)
        P = c["predictions"][m]; assert len(P) <= 1
        if P:
            p = P[0]; u = iou(g, p["box"]); rect(a, p["box"], (BLUE, TEAL)[r - 1]); info = f"{p['category']}, score {p['score']:.2f}\nIoU {u:.3f}"
            v = "Class mismatch" if p["category"] != c["category"] else "Matched" if u >= .5 else "IoU < 0.50"
        else: v, info = "No match", "No detection\n"
        assert (c["iou"][m] >= .5) == (v == "Matched")
        a.set_xlabel("\n" + info, fontsize=8, labelpad=3)
        a.annotate(v, (.5, 0), (0, -3), xycoords="axes fraction", textcoords="offset points", ha="center", va="top", fontsize=9, fontweight="normal", color=STATUS)
        print(i, m, v, info.replace("\n", " | "))
for r, l in enumerate(("Test image", "D-FINE-S", "SGER")): ax[r, 0].set_ylabel(l, fontsize=9)
fig.legend(handles=[Line2D([], [], color=GREEN, ls="--", label="Ground truth"), Line2D([], [], color=BLUE, label="D-FINE-S"), Line2D([], [], color=TEAL, label="SGER")], loc="outside lower center", ncols=3, frameon=False, fontsize=8)
for e in ("png", "pdf", "svg", "tiff"):
    fig.savefig(f"qualitative_examples.{e}", dpi=600, bbox_inches="tight", pad_inches=.03, facecolor="white", **({"pil_kwargs": {"compression": "tiff_lzw"}} if e == "tiff" else {}))
