# plot_e12.py   usage: python plot_e12.py results/e12_flux2_1024.pt plots_flux2
import os, sys, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

res = torch.load(sys.argv[1], weights_only=False)
outdir = sys.argv[2] if len(sys.argv) > 2 else "plots"; os.makedirs(outdir, exist_ok=True)
e1, e2, counts = res["e1"], res["e2"], res.get("counts", {})
axis, omega = np.array(res["axis"]), np.array(res["omega"])
order = np.lexsort((-omega, axis))                                     # pairs grouped by axis, fast -> slow
bounds = np.cumsum([np.sum(axis == ax) for ax in sorted(set(axis))])[:-1]
blocks = list(dict.fromkeys(k[1] for k in e2))
sigmas = sorted({k[0] for k in e2}, reverse=True)
picks = [sigmas[i] for i in np.linspace(0, len(sigmas) - 1, min(4, len(sigmas))).round().astype(int)]
sig = picks[len(picks) // 2]                                            # mid-sigma for the E1 head plots
print("logged sigmas:", sigmas)

# ------------------------------------------------------------------ helpers
def image_mass(s, b, H):
    """Share of each head's attention on image keys (1 for image-only blocks)."""
    tm = e1.get((s, b, "text_mass"))
    return 1 - tm.numpy() if tm is not None else np.ones(H)

def radial(s, b, qn, rmax=None):
    """Radial profile [heads, distance] with sparse distance bins (<1% of max count) set to NaN."""
    v = e1[(s, b, "radial", qn)].numpy().copy()
    c = counts.get((s, b, "radial"))
    if c is not None: c = c.numpy(); v[:, c < 0.01 * c.max()] = np.nan
    return v if rmax is None else v[:, : rmax + 1]

def show(ax, M, title):
    lo, hi = np.nanpercentile(M, 2), np.nanpercentile(M, 98)          # clip outliers so the pattern shows
    im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=lo, vmax=hi)
    plt.colorbar(im, ax=ax, extend="both")
    for x in bounds: ax.axvline(x - 0.5, color="w", lw=1)
    ax.set_title(title, fontsize=9); ax.set_xlabel("pair (axes t | h | w | l, fast to slow)"); ax.set_ylabel("block")

def per_head(s, tag, f):                                               # [blocks, heads, pairs]
    return np.stack([e2[(s, b, "img", tag)][f].numpy() for b in blocks if (s, b, "img", tag) in e2])

# ------------------------------------------------------------------ E2 heatmaps
for name in ("mean_norm", "mean_norm_rownorm", "coherence", "fixed_wave"):
    nrow = 1 if name == "fixed_wave" else 2
    fig, axs = plt.subplots(nrow, len(picks), figsize=(6 * len(picks), 5 * nrow), squeeze=False)
    for j, s in enumerate(picks):
        if name == "fixed_wave":                                       # |E q| * |E k| / sqrt(128): the average positional wave
            nq, nk = per_head(s, "q", "mean_norm"), per_head(s, "k", "mean_norm")
            cq, ck = per_head(s, "q", "coherence"), per_head(s, "k", "coherence")
            M = ((cq * nq) * (ck * nk)).mean(1) / np.sqrt(128)
            show(axs[0, j], M[:, order], f"fixed-wave amplitude (logit units)  sigma={s}")
            continue
        for i, tag in enumerate(("q", "k")):
            M = per_head(s, tag, "coherence" if name == "coherence" else "mean_norm").mean(1)
            if name == "mean_norm_rownorm": M = M / M.mean(1, keepdims=True)   # each block relative to its own mean
            show(axs[i, j], M[:, order], f"{name}  img-{tag}  sigma={s}")
    fig.tight_layout(); fig.savefig(f"{outdir}/e2_{name}.png", dpi=110); plt.close(fig)

# ------------------------------------------------------------------ E1: most / least local heads (image mass >= 0.2)
cands = []
for b in blocks:
    if (sig, b, "radial", "attn") not in e1: continue
    A = radial(sig, b, "attn"); m = image_mass(sig, b, A.shape[0])
    cands += [(A[h, 1] / np.nanmean(A[h]), b, h, m[h]) for h in range(A.shape[0]) if m[h] >= 0.2]
cands.sort()
fig, axs = plt.subplots(2, 3, figsize=(18, 9))
for ax, (score, b, h, m) in zip(axs.flat, cands[-3:][::-1] + cands[:3]):
    for qn in ("static", "rot_norope", "rot"): ax.plot(radial(sig, b, qn)[h], label=qn)
    ax2 = ax.twinx(); ax2.plot(radial(sig, b, "attn")[h], "k--"); ax2.set_yscale("log")
    ax.set_title(f"{b} h{h} sigma={sig}\nlocality={score:.1f}  image mass={m:.2f}", fontsize=9)
    ax.set_xlabel("distance (tokens)"); ax.set_ylabel("mean logit part")
    ax2.set_ylabel("mean attention per key (dashed)"); ax.legend(loc="upper right", fontsize=8)
fig.tight_layout(); fig.savefig(f"{outdir}/e1_radial.png", dpi=110); plt.close(fig)

# ------------------------------------------------------------------ E1: where the least local heads look
if res.get("grids") and any(k[-1] == "keymap" for k in e1):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (score, b, h, m) in zip(axs, cands[:3]):
        km = e1[(sig, b, "keymap")][h].numpy(); g = res["grids"][len(km)].numpy()
        M = np.full((g[:, 0].max() + 1, g[:, 1].max() + 1), np.nan); M[g[:, 0], g[:, 1]] = km
        im = ax.imshow(np.log10(M), cmap="magma"); plt.colorbar(im, ax=ax)
        ax.set_title(f"{b} h{h}: log10 attention per image key", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{outdir}/e1_keymap_least_local.png", dpi=110); plt.close(fig)

# ------------------------------------------------------------------ E1: text mass (+ attention by text position)
tm_blocks = [b for b in blocks if (sigmas[0], b, "text_mass") in e1]
if tm_blocks:
    M = np.array([[e1[(s, b, "text_mass")].mean().item() if (s, b, "text_mass") in e1 else np.nan
                   for s in sigmas] for b in tm_blocks])
    plt.figure(figsize=(max(6, 0.6 * len(sigmas)), 10))
    plt.imshow(M, aspect="auto", cmap="magma", vmin=0, vmax=1); plt.colorbar()
    plt.xticks(range(len(sigmas)), sigmas, rotation=90); plt.xlabel("sigma (left = start of generation)")
    plt.yticks(range(len(tm_blocks)), tm_blocks, fontsize=6); plt.ylabel("block")
    plt.title("share of image-token attention on text keys")
    plt.tight_layout(); plt.savefig(f"{outdir}/e1_text_mass.png", dpi=110); plt.close()

    if any(k[-1] == "textpos" for k in e1):
        top = sorted(tm_blocks, key=lambda b: -e1[(sig, b, "text_mass")].mean().item())[:4]
        plt.figure(figsize=(10, 4))
        for b in top:
            tp = e1[(sig, b, "textpos")].mean(0).numpy(); n = int(np.nonzero(tp)[0].max()) + 1
            plt.semilogy(tp[:n], label=b)
        plt.xlabel("text position (l)"); plt.ylabel("mean attention per text key"); plt.legend(fontsize=7)
        plt.title(f"attention by text position, 4 most text-heavy blocks, sigma={sig}")
        plt.tight_layout(); plt.savefig(f"{outdir}/e1_textpos.png", dpi=110); plt.close()

# ------------------------------------------------------------------ E1: population view (is decay the rule?)
def e1_population(s, rmax=32):
    rows = []
    for b in blocks:
        if (s, b, "radial", "attn") not in e1: continue
        A = radial(s, b, "attn", rmax); m = image_mass(s, b, A.shape[0])
        rows += [(b, h, m[h], A[h]) for h in range(A.shape[0]) if np.isfinite(A[h]).any()]
    groups = {}
    for b, h, m, A in rows:
        pk, ratio = int(np.nanargmax(A)), np.nanmax(A) / max(np.nanmin(A), 1e-30)
        g = ("flat (max/min < 3)" if ratio < 3 else "local (peak at r<=1)" if pk <= 1
             else f"far (peak at r>={rmax - 4})" if pk >= rmax - 4 else "ring (peak inside)")
        groups.setdefault(g, [0, 0.0]); groups[g][0] += 1; groups[g][1] += m
    tot = sum(r[2] for r in rows)
    print(f"\nsigma={s}: {len(rows)} heads")
    for g, (n, m) in sorted(groups.items()):
        print(f"   {g:24s} heads={n:4d}   share of all image attention={m / tot:.2f}")
    idx = sorted(range(len(rows)), key=lambda i: np.nanargmax(rows[i][3]))
    M = np.array([np.log10(rows[i][3] / np.nanmean(rows[i][3])) for i in idx])
    fig, axs = plt.subplots(1, 2, figsize=(14, 10), gridspec_kw={"width_ratios": [12, 1]})
    im = axs[0].imshow(M, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3); plt.colorbar(im, ax=axs[0])
    axs[0].set_title(f"log10 attention per key relative to the head's mean, sigma={s}")
    axs[0].set_xlabel("distance (tokens)"); axs[0].set_ylabel("heads, sorted by peak distance")
    axs[1].imshow(np.array([[rows[i][2]] for i in idx]), aspect="auto", cmap="gray", vmin=0, vmax=1)
    axs[1].set_title("image\nmass"); axs[1].set_xticks([]); axs[1].set_yticks([])
    fig.tight_layout(); fig.savefig(f"{outdir}/e1_population_{s}.png", dpi=110); plt.close(fig)

for s in picks: e1_population(s)
print("plots in", outdir)