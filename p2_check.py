import sys, numpy as np, torch
pooled = torch.load(sys.argv[1], weights_only=False); gens = torch.load(sys.argv[1].replace(".pt", "_per_gen.pt"), weights_only=False)
axis, omega, e2 = np.array(pooled["axis"]), np.array(pooled["omega"]), pooled["e2"]
s = sorted({k[0] for k in e2}, reverse=True)[len({k[0] for k in e2}) // 2]
for tag in ("q", "k"):
    keys = [k for k in e2 if k[0] == s and k[2] == "img" and k[3] == tag]
    P = np.mean([e2[k]["coherence"].mean(0).numpy() for k in keys], 0)                                 # across all images
    W = np.mean([[g["e2"][k]["coherence"].numpy() for k in keys] for g in gens], (0, 1))               # within each image
    print(f"\nimage-{tag}, sigma={s}:  axis  j   omega    pooled  within-image")
    for a, nm in ((1, "h"), (2, "w")):
        for j, p in enumerate(sorted(np.where(axis == a)[0], key=lambda p: -omega[p])):
            print(f"                {nm}  {j:2d}  {omega[p]:.4f}   {P[p]:.2f}    {W[p]:.2f}")