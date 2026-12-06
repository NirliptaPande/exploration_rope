import os, sys, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
res = torch.load(sys.argv[1], weights_only=False); outdir = sys.argv[2]; e1 = res["e1"]
sig = sorted({k[0] for k in e1 if k[-1] == "text_mass"}, reverse=True)
blocks = list(dict.fromkeys(k[1] for k in e1 if k[-1] == "text_mass"))
print("share of image-token attention on text keys (mean over heads)\n" + f"{'block':28s}" + "".join(f"{s:>7}" for s in sig))
for b in blocks:
    print(f"{b:28s}" + "".join(f"{e1[(s, b, 'text_mass')].mean().item():7.2f}" if (s, b, "text_mass") in e1 else "      -" for s in sig))
if any(k[-1] == "textpos" for k in e1):
    s = sig[len(sig) // 2]; plt.figure(figsize=(9, 5))
    for b in blocks:
        tp = e1[(s, b, "textpos")].mean(0).numpy(); n = int(np.nonzero(tp)[0].max()) + 1
        cum = np.cumsum(tp[:n]) / tp[:n].sum(); heavy = e1[(s, b, "text_mass")].mean().item() > 0.7
        plt.plot(cum, lw=2 if heavy else 0.6, label=b if heavy else None)
    plt.axvline(60, color="gray", ls=":"); plt.text(62, 0.05, "~ end of real prompt tokens (estimate)", fontsize=8)
    plt.xlabel("text position"); plt.ylabel("cumulative share of text attention"); plt.grid(alpha=.3); plt.legend(fontsize=7)
    plt.title(f"where text attention lands, sigma={s} (thick = text-heavy blocks)")
    plt.tight_layout(); plt.savefig(f"{outdir}/text_cumulative.png", dpi=110)