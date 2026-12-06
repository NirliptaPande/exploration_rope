# usage: python slide_plots.py FLUX.2=results/e12_flux2_1024.pt:1 FLUX.3=results/e12_flux3_1024.pt:0.5
#        (the number after ':' is the image position step: 1 for FLUX.2, 0.5 for FLUX.3)
import os, sys, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.makedirs("slides", exist_ok=True); SIDE = 64                       # tokens per side at 1024²
models = {}
for arg in sys.argv[1:]:
    name, rest = arg.split("="); path, step = rest.rsplit(":", 1)
    models[name] = (torch.load(path, weights_only=False), float(step))

def mass_stats(res, s, b):
    c = res["counts"][(s, b, "radial")].numpy()
    m = np.nan_to_num(res["e1"][(s, b, "radial", "attn")].numpy()) * c; m /= m.sum(1, keepdims=True)
    tm = res["e1"].get((s, b, "text_mass"))
    return m, c / c.sum(), (1 - tm.numpy() if tm is not None else np.ones(m.shape[0]))

# ---- Fig 1: where image attention lands (mass-weighted) + how much of the falloff rotation creates
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
for name, (res, _) in models.items():
    e1 = res["e1"]; sigs = sorted({k[0] for k in e1 if len(k) == 4}, reverse=True)
    blocks = list(dict.fromkeys(k[1] for k in e1 if len(k) == 4 and k[2] == "radial"))
    near, far, rot = [], [], []
    for s in sigs:
        rows, sh = [], []
        for b in blocks:
            if (s, b, "radial", "attn") not in e1: continue
            m, base, img = mass_stats(res, s, b); rows += [(m[h], img[h]) for h in range(m.shape[0])]
            R, N, S = (e1[(s, b, "radial", q)].numpy() for q in ("rot", "rot_norope", "static"))
            for h in range(R.shape[0]):
                drop = (R[h, 1] + S[h, 1]) - (R[h, 8] + S[h, 8])
                if drop > 0.5: sh.append((((R[h, 1] - N[h, 1]) - (R[h, 8] - N[h, 8])) / drop, img[h]))
        M = np.stack([x for x, _ in rows]); w = np.array([y for _, y in rows]); w /= w.sum()
        near.append(float((w[:, None] * M[:, :3]).sum())); far.append(float((w[:, None] * M[:, 11:]).sum()))
        sh = np.array(sh); rot.append(np.average(sh[:, 0], weights=sh[:, 1]) if len(sh) else np.nan)
    l, = axs[0].plot(sigs, near, "-o", ms=4, label=f"{name}: within 2 tokens")
    axs[0].plot(sigs, far, "--o", ms=4, color=l.get_color(), label=f"{name}: beyond 10 tokens")
    axs[1].plot(sigs, rot, "-o", ms=4, label=name)
axs[0].axhline(base[:3].sum(), color="gray", ls=":", lw=1); axs[0].axhline(base[11:].sum(), color="gray", ls=":", lw=1)
axs[0].text(0.99, base[:3].sum() + 0.01, "uniform", color="gray", fontsize=8, transform=axs[0].get_yaxis_transform(), ha="right")
axs[0].set_title("Where image attention lands (mass-weighted, image↔image)"); axs[0].set_ylabel("share of image attention")
axs[1].set_title("Share of the distance falloff (distance 1→8) created by rotation"); axs[1].set_ylim(0, 1.1)
for ax in axs: ax.invert_xaxis(); ax.set_xlabel("σ  (start of generation → end)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("slides/1_locality_and_rotation.png", dpi=130); plt.close(fig)

# ---- Fig 2: fixed positional wave by band, bands defined by wavelength relative to the image (comparable across models)
fig, axs = plt.subplots(1, len(models), figsize=(6.5 * len(models), 4.5), squeeze=False)
for ax, (name, (res, step)) in zip(axs[0], models.items()):
    e2 = res["e2"]; axis, omega = np.array(res["axis"]), np.array(res["omega"]); sp = (axis == 1) | (axis == 2)
    lam = np.full(len(omega), np.inf); lam[sp] = 2 * np.pi / (omega[sp] * step)      # wavelength in tokens
    bands = {"fast (λ < ¼ image)": sp & (lam < SIDE / 4),
             "image-scale (¼–2× image)": sp & (lam >= SIDE / 4) & (lam <= 2 * SIDE),
             "slow (λ > 2× image)": sp & (lam > 2 * SIDE)}
    sigs = sorted({k[0] for k in e2}, reverse=True); blocks = list(dict.fromkeys(k[1] for k in e2))
    curves = {k: [] for k in bands}
    for s in sigs:
        A = np.mean([((e2[(s, b, "img", "q")]["coherence"] * e2[(s, b, "img", "q")]["mean_norm"]) *
                      (e2[(s, b, "img", "k")]["coherence"] * e2[(s, b, "img", "k")]["mean_norm"])).mean(0).numpy()
                     for b in blocks if (s, b, "img", "q") in e2], 0) / np.sqrt(128)
        for k, msk in bands.items(): curves[k].append(A[msk].sum())
    for k, ys in curves.items(): ax.plot(sigs, ys, "-o", ms=4, label=f"{k}  [{bands[k].sum() // 2} pairs/axis]")
    ax.invert_xaxis(); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title(f"{name}: fixed positional wave per band (h+w)"); ax.set_xlabel("σ  (start → end)")
    ax.set_ylabel("summed |E q|·|E k| / √128  (logit units)")
fig.tight_layout(); fig.savefig("slides/2_positional_wave_by_band.png", dpi=130); plt.close(fig)

# ---- Fig 3: how much image tokens read text, per block (start / middle / end of generation)
fig, axs = plt.subplots(1, len(models), figsize=(7 * len(models), 4.5), squeeze=False)
for ax, (name, (res, _)) in zip(axs[0], models.items()):
    e1 = res["e1"]; sig = sorted({k[0] for k in e1 if k[-1] == "text_mass"}, reverse=True)
    blocks = list(dict.fromkeys(k[1] for k in e1 if k[-1] == "text_mass"))
    for s in (sig[0], sig[len(sig) // 2], sig[-1]):
        ax.plot([e1[(s, b, "text_mass")].mean().item() for b in blocks], "-o", ms=3, label=f"σ={s}")
    ax.set_xticks(range(len(blocks)))
    ax.set_xticklabels([b.replace("single_transformer_blocks.", "S").replace("transformer_blocks.", "D") for b in blocks],
                       rotation=90, fontsize=7)
    ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_ylabel("share of image-token attention on text"); ax.set_title(f"{name}: text reading per block")
fig.tight_layout(); fig.savefig("slides/3_text_reading_per_block.png", dpi=130); plt.close(fig)

# ---- Fig 4: prompt or padding? cumulative text attention by text position
fig, axs = plt.subplots(1, len(models), figsize=(7 * len(models), 4.5), squeeze=False)
for ax, (name, (res, _)) in zip(axs[0], models.items()):
    e1 = res["e1"]
    if not any(k[-1] == "textpos" for k in e1): ax.set_title(f"{name}: no textpos recorded"); continue
    sig = sorted({k[0] for k in e1 if k[-1] == "textpos"}, reverse=True); s = sig[len(sig) // 2]
    for b in dict.fromkeys(k[1] for k in e1 if k[-1] == "textpos"):
        tp = e1[(s, b, "textpos")].mean(0).numpy(); n = int(np.nonzero(tp)[0].max()) + 1
        heavy = e1[(s, b, "text_mass")].mean().item() > 0.7
        ax.plot(np.cumsum(tp[:n]) / tp[:n].sum(), lw=2.2 if heavy else 0.5,
                color=None if heavy else "gray", label=b if heavy else None)
    ax.set_xlabel("text position"); ax.set_ylabel("cumulative share of text attention"); ax.grid(alpha=.3)
    ax.set_title(f"{name}: where text attention lands (σ={s}; thick = text-heavy blocks)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("slides/4_prompt_or_padding.png", dpi=130); plt.close(fig)
print("saved slides/1-4")