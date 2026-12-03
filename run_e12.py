import argparse, os, time, torch
from rope_probe import RopeProbe, E12Collector
from models import load, force_native_attention, make_captions
from prompts import PROMPTS

def summarize(col):
    out = {"axis": col.axis, "omega": col.omega, "e1": {}, "e2": {}, "counts": {}}
    for k, (sa, sz, n) in col.e2.items():
        out["e2"][k] = {"mean_norm": sa / n, "coherence": sz.abs() / sa.clamp(min=1e-12)}
    for k, (s, n) in col.e1.items():
        if k[-1] == "count": out["counts"][k[:-1]] = s.clone(); continue
        if k[-1] == "text_mass": out["e1"][k] = s / n; continue
        c = col.e1[(*k[:-1], "count")][0]
        v = s / c.clamp(min=1); v[:, c == 0] = float("nan"); out["e1"][k] = v
    return out

def raw(col):
    e2 = {k: (v[0].clone(), v[1].clone(), v[2]) for k, v in col.e2.items()}
    tm = {k: (v[0].clone(), v[1]) for k, v in col.e1.items() if k[-1] == "text_mass"}
    return e2, tm

def per_generation(cur, prev):
    """Stats of one generation = difference of running sums. Head-averaged to keep it small."""
    (e2c, tmc), (e2p, tmp) = cur, prev
    g = {"e2": {}, "text_mass": {}}
    for k, (sa, sz, n) in e2c.items():
        psa, psz, pn = e2p.get(k, (0, 0, 0))
        dsa, dsz, dn = sa - psa, sz - psz, n - pn
        if dn: g["e2"][k] = {"mean_norm": (dsa / dn).mean(0),                          # [pairs]
                             "coherence": (dsz.abs() / dsa.clamp(min=1e-12)).mean(0)}  # within this image
    for k, (s, n) in tmc.items():
        ps, pn = tmp.get(k, (0, 0))
        if n - pn: g["text_mass"][k] = ((s - ps) / (n - pn)).mean().item()
    return g

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["flux2", "flux3"], required=True)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--n-prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--call-index", type=int, default=0)     # set from E0's call log (prompt branch)
    ap.add_argument("--batch-index", type=int, default=0)    # set from E0's call log if CFG is batched
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    e0 = torch.load(f"results/e0_{a.model}.pt", weights_only=False)
    prompts = PROMPTS[: a.n_prompts]
    if a.model == "flux3":
        caps = make_captions(prompts, "results/captions_flux3.json")
        prompts = [caps[p] for p in prompts]

    pipe, tf, run = load(a.model, torch.bfloat16)
    force_native_attention(tf)
    log_steps = sorted(set(range(0, a.steps, a.log_every)) | {a.steps - 3, a.steps - 2, a.steps - 1})
    col = E12Collector(e0["pair_table"], log_steps=log_steps, call_index=a.call_index)
    # col = E12Collector(e0["pair_table"], log_steps=range(0, a.steps, a.log_every), call_index=a.call_index)
    probe = RopeProbe(tf, type(tf).__module__, batch_index=a.batch_index).install()
    probe.handlers.append(col)

    out = f"results/e12_{a.model}_{a.res}{a.tag}.pt"
    os.makedirs("results/images", exist_ok=True)
    prev, gens = ({}, {}), []
    try:
        for i, p in enumerate(prompts):
            for s in a.seeds:
                t0 = time.time(); probe.new_sample()
                run(p, a.res, a.res, a.steps, s).save(f"results/images/{a.model}{a.tag}_{i:02d}_s{s}.png")
                cur = raw(col); gens.append({"prompt": i, "seed": s, **per_generation(cur, prev)}); prev = cur
                print(f"[{i + 1}/{len(prompts)} seed {s}] {time.time() - t0:.1f}s", flush=True)
            torch.save(summarize(col), out)
            torch.save(gens, out.replace(".pt", "_per_gen.pt"))
    finally:
        probe.remove()