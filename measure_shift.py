# usage: python measure_shift.py flux2
import json, sys, numpy as np, matplotlib
from collections import defaultdict
from PIL import Image, ImageDraw
from transformers import pipeline
from skimage.registration import phase_cross_correlation
matplotlib.use("Agg"); import matplotlib.pyplot as plt

MODEL = sys.argv[1]; D = f"results/shift_{MODEL}"; TOK = 16                  # pixels per token
meta = json.load(open(f"{D}/meta.json"))
det = pipeline("zero-shot-object-detection", model="google/owlv2-base-patch16-ensemble", device=0)
cents = {}
def centre(path, label):
    if path not in cents:
        out = det(Image.open(path).convert("RGB"), candidate_labels=[label])
        bx = max(out, key=lambda o: o["score"])["box"] if out else None
        cents[path] = None if bx is None else np.array([(bx["xmin"] + bx["xmax"]) / 2, (bx["ymin"] + bx["ymax"]) / 2])
    return cents[path]
gray = lambda p: np.asarray(Image.open(p).convert("L").resize((256, 256)), dtype=np.float32)

ref = {(m["prompt"], m["seed"]): m for m in meta if m["cond"] == "none"}
res = defaultdict(list)                                                      # cond -> (dx, dy, scene_dx, scene_dy)
for m in meta:
    r = ref.get((m["prompt"], m["seed"]))
    if m["cond"] == "none" or r is None: continue
    c0, c1 = centre(r["path"], r["label"]), centre(m["path"], m["label"])
    sh = phase_cross_correlation(gray(r["path"]), gray(m["path"]))[0]       # shift that registers moved -> ref
    g = -sh[::-1] * (1024 / 256) / TOK                                       # content move (x, y) in tokens
    d = (c1 - c0) / TOK if c0 is not None and c1 is not None else np.array([np.nan, np.nan])
    res[m["cond"]].append((d[0], d[1], g[0], g[1]))

order = [c for c in dict.fromkeys(m["cond"] for m in meta) if c != "none"]
print(f"{'condition':22s} n   subj_dx  subj_dy  scene_dx scene_dy   (tokens; full text-anchor prediction for +c is -c)")
for c in order:
    A = np.array(res[c]); print(f"{c:22s} {len(A):3d} " + " ".join(f"{np.nanmean(A[:, i]):+8.2f}" for i in range(4)))

fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, (title, cx, cy) in zip(axs, (("subject centre (OWLv2)", 0, 1), ("whole scene (phase correlation)", 2, 3))):
    for k, (lab, col) in enumerate((("dx (horizontal)", cx), ("dy (vertical)", cy))):
        vals = [np.array([r[col] for r in res[c]]) for c in order]
        mean = [np.nanmean(v) for v in vals]; sem = [np.nanstd(v) / np.sqrt(max(1, np.isfinite(v).sum())) for v in vals]
        ax.errorbar(np.arange(len(order)) + (k - 0.5) * 0.2, mean, yerr=sem, fmt="o", capsize=3, label=lab)
    ax.axhline(0, color="k", lw=0.8); ax.axhline(-16, color="gray", ls=":"); ax.axhline(-32, color="gray", ls="--")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=30, ha="right")
    ax.set_title(title); ax.grid(alpha=.3); ax.legend(fontsize=8)
axs[0].set_ylabel("displacement vs no shift, same seed (tokens)\ndotted/dashed = full text-anchor prediction for +16/+32")
fig.tight_layout(); fig.savefig(f"slides/shift_displacement_{MODEL}.png", dpi=130)

T = 256                                                                       # grids: 3 seeds x conditions, per prompt
for p in sorted({m["prompt"] for m in meta}):
    seeds = sorted({m["seed"] for m in meta if m["prompt"] == p})[:3]; conds = ["none"] + order
    grid = Image.new("RGB", (T * len(conds), 24 + T * len(seeds)), "white"); dr = ImageDraw.Draw(grid)
    for j, c in enumerate(conds):
        dr.text((j * T + 4, 6), c, fill="black")
        for i, s in enumerate(seeds):
            m = next((x for x in meta if x["prompt"] == p and x["seed"] == s and x["cond"] == c), None)
            if m is None: continue
            im = Image.open(m["path"]).convert("RGB").resize((T, T)); g = ImageDraw.Draw(im)
            g.line([(T / 2 - 8, T / 2), (T / 2 + 8, T / 2)], fill="cyan", width=2)       # image centre
            g.line([(T / 2, T / 2 - 8), (T / 2, T / 2 + 8)], fill="cyan", width=2)
            cc = centre(m["path"], m["label"])
            if cc is not None:
                x, y = cc * T / 1024; g.ellipse([x - 5, y - 5, x + 5, y + 5], outline="red", width=2)   # detected subject
            grid.paste(im, (j * T, 24 + i * T))
    grid.save(f"slides/shift_grid_{MODEL}_{p:02d}.png")
print("saved slides/shift_displacement + grids")