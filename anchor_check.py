# anchor_check.py   usage: python anchor_check.py results/e12_flux2_1024.pt
import sys, numpy as np, torch
res = torch.load(sys.argv[1], weights_only=False); e2 = res["e2"]
axis = np.array(res["axis"]); names = {0: "t", 1: "h", 2: "w", 3: "l"}; axes = sorted(set(axis))
sigs = sorted({k[0] for k in e2}, reverse=True); blocks = list(dict.fromkeys(k[1] for k in e2))
vec = lambda s, b, g, t: (e2[(s, b, g, t)]["coherence"] * e2[(s, b, g, t)]["mean_norm"]).numpy()   # |E z| [H, P]
hw = (axis == 1) | (axis == 2)
for s in (sigs[0], sigs[len(sigs) // 2], sigs[-1]):
    print(f"\nsigma={s}  text-anchor wave |E q_img|*|E k_txt|/sqrt(128), summed per axis | text-key vs image-key h/w norm")
    for b in blocks:
        if (s, b, "txt", "k") not in e2: continue
        amp = (vec(s, b, "img", "q") * vec(s, b, "txt", "k")).mean(0) / np.sqrt(128)
        nt = e2[(s, b, "txt", "k")]["mean_norm"].numpy().mean(0)[hw].mean()
        ni = e2[(s, b, "img", "k")]["mean_norm"].numpy().mean(0)[hw].mean()
        print(f"{b:28s}" + "".join(f"{names[a]}={amp[axis == a].sum():6.2f} " for a in axes) + f"| {nt:.2f} vs {ni:.2f}")