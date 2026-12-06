import os, sys, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
res = torch.load(sys.argv[1], weights_only=False); outdir = sys.argv[2]; os.makedirs(outdir, exist_ok=True)
e2 = res["e2"]; axis, omega = np.array(res["axis"]), np.array(res["omega"])
order = np.lexsort((-omega, axis)); bounds = np.cumsum([np.sum(axis == a) for a in sorted(set(axis))])[:-1]
blocks = list(dict.fromkeys(k[1] for k in e2)); sigmas = sorted({k[0] for k in e2}, reverse=True)
ref = sigmas[int(sys.argv[3]) if len(sys.argv) > 3 else 1]             # default reference: skip pure-noise sigma=1
t = [s for s in sigmas if s < ref]; targets = [t[i] for i in np.linspace(0, len(t) - 1, min(4, len(t))).round().astype(int)]
ph = lambda s, tag, f: np.stack([e2[(s, b, "img", tag)][f].numpy() for b in blocks if (s, b, "img", tag) in e2])
def q(s, name, tag):
    if name == "fixed_wave":
        return ((ph(s, "q", "coherence") * ph(s, "q", "mean_norm")) *
                (ph(s, "k", "coherence") * ph(s, "k", "mean_norm"))).mean(1) / np.sqrt(128)
    return ph(s, tag, name).mean(1)
for name, tags, mode in (("mean_norm", ("q", "k"), "log2"), ("coherence", ("q", "k"), "diff"), ("fixed_wave", (None,), "log2")):
    D = {}
    for i, tag in enumerate(tags):
        R = q(ref, name, tag)
        for j, s in enumerate(targets):
            X = q(s, name, tag); D[i, j] = np.log2((X + 1e-6) / (R + 1e-6)) if mode == "log2" else X - R
    vmax = np.nanpercentile(np.abs(np.stack(list(D.values()))), 98)     # one shared, symmetric scale
    fig, axs = plt.subplots(len(tags), len(targets), figsize=(5 * len(targets), 4.5 * len(tags)), squeeze=False)
    for (i, j), M in D.items():
        im = axs[i, j].imshow(M[:, order], aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        for x in bounds: axs[i, j].axvline(x - 0.5, color="k", lw=0.5)
        axs[i, j].set_title(f"{name} {tags[i] or ''}  sigma={targets[j]} vs {ref} ({mode})", fontsize=8)
        axs[i, j].set_xlabel("pair (t | h | w | l, fast to slow)"); axs[i, j].set_ylabel("block")
    fig.colorbar(im, ax=axs, shrink=0.6); fig.savefig(f"{outdir}/e2_diff_{name}.png", dpi=100); plt.close(fig)