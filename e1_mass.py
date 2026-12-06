import os, sys, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
res = torch.load(sys.argv[1], weights_only=False); outdir = sys.argv[2]; os.makedirs(outdir, exist_ok=True)
e1, cnt = res["e1"], res["counts"]
sigmas = sorted({k[0] for k in e1 if len(k) == 4}, reverse=True)
blocks = list(dict.fromkeys(k[1] for k in e1 if len(k) == 4 and k[2] == "radial"))

def stats(s, b):
    """Per head: share of its image attention at each distance (mass, not per key), and its image mass."""
    c = cnt[(s, b, "radial")].numpy()                                   # (query, key) pairs per distance
    mass = np.nan_to_num(e1[(s, b, "radial", "attn")].numpy()) * c      # per key x number of keys = total
    mass /= mass.sum(1, keepdims=True)
    tm = e1.get((s, b, "text_mass"))
    return mass, c / c.sum(), (1 - tm.numpy() if tm is not None else np.ones(mass.shape[0]))

for s in sigmas:                                                        # mass-weighted population summary
    rows = []
    for b in blocks:
        if (s, b, "radial", "attn") not in e1: continue
        mass, base, img = stats(s, b); rows += [(mass[h], img[h]) for h in range(mass.shape[0])]
    M = np.stack([m for m, _ in rows]); w = np.array([i for _, i in rows]); w /= w.sum(); r = np.arange(M.shape[1])
    sh = lambda sl: float((w[:, None] * M[:, sl]).sum())
    print(f"sigma={s:<6} within 2 tokens {sh(slice(0, 3)):.2f} (uniform {base[:3].sum():.3f}) | 3-10 {sh(slice(3, 11)):.2f} "
          f"(uniform {base[3:11].sum():.2f}) | >10 {sh(slice(11, None)):.2f} (uniform {base[11:].sum():.2f}) | "
          f"mean distance {float((w * (M * r).sum(1)).sum()):.1f} (uniform {(base * r).sum():.1f})")

print()
for s in sigmas:                                                        # how much of the falloff does rotation create?
    sh = []
    for b in blocks:
        if (s, b, "radial", "rot") not in e1: continue
        R, N, S = (e1[(s, b, "radial", q)].numpy() for q in ("rot", "rot_norope", "static"))
        img = stats(s, b)[2]
        for h in range(R.shape[0]):
            drop = (R[h, 1] + S[h, 1]) - (R[h, 8] + S[h, 8])            # logit falloff, distance 1 -> 8
            if drop > 0.5: sh.append((((R[h, 1] - N[h, 1]) - (R[h, 8] - N[h, 8])) / drop, img[h]))
    if sh:
        sh = np.array(sh)
        print(f"sigma={s:<6} {len(sh)} heads fall off >0.5 logit (distance 1->8); "
              f"share created by rotation (image-mass weighted) = {np.average(sh[:, 0], weights=sh[:, 1]):.2f}")

s = sigmas[len(sigmas) // 2]                                            # 6 representative heads, not extremes
cands = []
for b in blocks:
    if (s, b, "radial", "attn") not in e1: continue
    mass, _, img = stats(s, b); r = np.arange(mass.shape[1])
    cands += [((mass[h] * r).sum(), b, h, img[h], mass[h]) for h in range(mass.shape[0]) if img[h] >= 0.2]
cands.sort(key=lambda x: x[0]); pct = (5, 25, 50, 75, 95, 99)
fig, axs = plt.subplots(2, 3, figsize=(18, 9))
for ax, p in zip(axs.flat, pct):
    mr, b, h, im, m = cands[int(p / 100 * (len(cands) - 1))]
    c = cnt[(s, b, "radial")].numpy(); bad = c < 0.01 * c.max()
    for qn in ("static", "rot_norope", "rot"):
        y = e1[(s, b, "radial", qn)][h].numpy().copy(); y[bad] = np.nan; ax.plot(y[:61], label=qn)
    ax2 = ax.twinx(); ax2.plot(np.cumsum(m)[:61], "k--"); ax2.set_ylim(0, 1.02)
    ax.set_title(f"{p}th pct: {b} h{h} sigma={s}\nmean distance {mr:.1f}, image mass {im:.2f}", fontsize=9)
    ax.set_xlabel("distance (tokens)"); ax.set_ylabel("mean logit part")
    ax2.set_ylabel("cumulative share of image attention (dashed)"); ax.legend(loc="center right", fontsize=8)
fig.tight_layout(); fig.savefig(f"{outdir}/e1_representative.png", dpi=110)