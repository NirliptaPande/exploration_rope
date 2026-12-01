import os, sys, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

res = torch.load(sys.argv[1], weights_only=False)
outdir = sys.argv[2] if len(sys.argv) > 2 else "plots"; os.makedirs(outdir, exist_ok=True)
axis, omega = np.array(res["axis"]), np.array(res["omega"])
order = np.lexsort((-omega, axis))                                  # grouped by axis, fast -> slow
bounds = np.cumsum([np.sum(axis == ax) for ax in sorted(set(axis))])[:-1]
e1, e2 = res["e1"], res["e2"]
blocks = list(dict.fromkeys(k[1] for k in e2))
sigmas = sorted({k[0] for k in e2}, reverse=True)
picks = [sigmas[0], sigmas[len(sigmas) // 2], sigmas[-1]]

# E2: (block x pair) heatmaps for image tokens, mean over heads
for field in ("mean_norm", "coherence"):
    fig, axs = plt.subplots(2, 3, figsize=(18, 10))
    for j, sig in enumerate(picks):
        for i, tag in enumerate(("q", "k")):
            rows = [e2[(sig, b, "img", tag)][field].mean(0).numpy() for b in blocks if (sig, b, "img", tag) in e2]
            im = axs[i, j].imshow(np.stack(rows)[:, order], aspect="auto", cmap="viridis")
            plt.colorbar(im, ax=axs[i, j])
            for x in bounds: axs[i, j].axvline(x - 0.5, color="w", lw=1)
            axs[i, j].set_title(f"{field}  img-{tag}  sigma={sig}")
            axs[i, j].set_xlabel("pair (grouped by axis, fast to slow)"); axs[i, j].set_ylabel("block")
    fig.tight_layout(); fig.savefig(f"{outdir}/e2_{field}.png", dpi=110); plt.close(fig)

# E1: radial profiles for the 3 most local and 3 most global heads at mid sigma
sig = picks[1]
loc = []
for b in blocks:
    k = (sig, b, "radial", "attn")
    if k in e1:
        A = e1[k].numpy()
        loc += [(A[h, 1] / np.nanmean(A[h]), b, h) for h in range(A.shape[0])]
loc.sort()
fig, axs = plt.subplots(2, 3, figsize=(18, 9))
for ax, (score, b, h) in zip(axs.flat, loc[-3:][::-1] + loc[:3]):
    for qn in ("static", "rot_norope", "rot"):
        ax.plot(e1[(sig, b, "radial", qn)][h].numpy(), label=qn)
    ax2 = ax.twinx(); ax2.plot(e1[(sig, b, "radial", "attn")][h].numpy(), "k--"); ax2.set_yscale("log")
    ax.set_title(f"{b} h{h} sigma={sig} locality={score:.1f}"); ax.set_xlabel("distance (tokens)")
    ax.set_ylabel("mean logit part"); ax2.set_ylabel("mean attention (dashed)"); ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig(f"{outdir}/e1_radial.png", dpi=110); plt.close(fig)

# Text mass: share of each block's attention spent on text keys, mean over heads
tm_blocks = [b for b in blocks if (sigmas[0], b, "text_mass") in e1]
if tm_blocks:
    M = np.array([[e1[(s, b, "text_mass")].mean().item() for s in sigmas] for b in tm_blocks])
    plt.figure(figsize=(8, 10)); plt.imshow(M, aspect="auto", cmap="magma"); plt.colorbar()
    plt.xticks(range(len(sigmas)), sigmas, rotation=90); plt.xlabel("sigma"); plt.ylabel("block")
    plt.title("attention mass on text keys"); plt.tight_layout(); plt.savefig(f"{outdir}/e1_text_mass.png", dpi=110)
print("plots in", outdir)