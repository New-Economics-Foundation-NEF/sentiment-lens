import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(10, 4.2))
ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off")
INK = "#1f2933"; MAIN = "#e6eef7"; EDGE = "#3b6ea5"; GOLD = "#fbf1dc"; GEDGE = "#b7791f"; OUT = "#e7f4ec"; OEDGE = "#2f7d4f"

def box(x, y, w, h, title, sub, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w/2, y + h - 0.28, title, ha="center", va="center", fontsize=10.5, weight="bold", color=INK)
    ax.text(x + w/2, y + h/2 - 0.17, sub, ha="center", va="center", fontsize=8, color=INK, linespacing=1.35)
    return (x, y, w, h)

def arrow(p, q, style="-|>", ls="-", color=INK, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, lw=1.2,
                                 color=color, linestyle=ls, connectionstyle=f"arc3,rad={rad}"))

W, H = 1.62, 1.35
c = box(0.10, 2.55, W, H, "1  Collect", "YouTube comments\nsalted author hashes\nslens-collect", MAIN, EDGE)
k = box(2.05, 2.55, W, H, "2  Clean, freeze", "merge, dedupe,\nfreeze with manifests\nslens-merge", MAIN, EDGE)
l = box(4.00, 2.55, W + 0.25, H, "3  Label", "topic + stance per comment\ncloud LLM, local model\nor keywords  slens-classify", MAIN, EDGE)
g = box(4.00, 0.35, W + 0.25, H, "Gold set", "stratified sample,\nhand-coded by people\nslens-validate sample", GOLD, GEDGE)
v = box(6.30, 1.45, W, H, "4  Validate", "recall, false positives,\nagreement, stability\nslens-evaluate", MAIN, EDGE)
r = box(8.25, 1.45, W, H, "5  Correct", "Rogan-Gladen (lead)\nPPI (check), clustered\nbootstrap  slens-report", OUT, OEDGE)

mid = lambda b, side: {"r": (b[0]+b[2], b[1]+b[3]/2), "l": (b[0], b[1]+b[3]/2),
                       "t": (b[0]+b[2]/2, b[1]+b[3]), "b": (b[0]+b[2]/2, b[1])}[side]
arrow(mid(c, "r"), mid(k, "l"))
arrow(mid(k, "r"), mid(l, "l"))
arrow((k[0]+k[2]/2, k[1]), (g[0], g[1]+g[3]/2), rad=0.25)
arrow((l[0]+l[2], l[1]+0.35), (v[0], v[1]+v[3]-0.3))
arrow((g[0]+g[2], g[1]+g[3]-0.35), (v[0], v[1]+0.3))
arrow(mid(v, "r"), mid(r, "l"))
arrow((l[0]+l[2], l[1]+l[3]-0.25), (r[0]+r[2]/2, r[1]+r[3]), rad=-0.25, ls="--")

ax.text(5.0, 2.32, "every run writes a run record:\nmodel, prompt hashes, settings", ha="center", va="top",
        fontsize=7.5, style="italic", color="#52606d")
ax.text(9.07, 1.2, "corrected share\n+ 95% interval", ha="center", va="top", fontsize=8.5, weight="bold", color=OEDGE)
ax.text(7.1, 3.92, "corpus labels", ha="center", fontsize=7.5, style="italic", color="#52606d")
fig.tight_layout(pad=0.2)
fig.savefig("/Users/vahid/sentiment-lens-joss/repo/paper/pipeline.png", dpi=300)
