# usage: python shift_experiment.py flux2            (main conditions)
#        python shift_experiment.py flux2 --bands    (which frequency band carries the effect)
#        python shift_experiment.py flux3            (uses cached FLUX.3 captions)
#        python shift_experiment.py flux2 --small    (curve: small shifts and the anchor inside the image)
import json, os, sys, numpy as np, torch
from models import load
from prompts import PROMPTS

MODEL, BANDS, SMALL = sys.argv[1], "--bands" in sys.argv, "--small" in sys.argv
STEP, SIDE, RES, STEPS, SEEDS = (1.0 if MODEL == "flux2" else 0.5), 64, 1024, 50, range(3)
if SMALL: SEEDS = range(6)                                # same seeds as the main conditions
SUBJECTS = {0: "fox", 4: "bowl", 5: "lighthouse", 6: "bicycle", 9: "dog", 17: "child", 19: "tree", 20: "toy dragon"}
ALL = (0.0, 1.01)
CONDS = ([("none", (0, 0), ALL, "all"), ("hw+16", (16, 16), ALL, "all"), ("hw+32", (32, 32), ALL, "all"),
          ("hw+32 early", (32, 32), (0.95, 1.01), "all"),   # shift only while sigma > 0.95
          ("hw+32 late", (32, 32), (0.0, 0.95), "all"),     # shift only once sigma <= 0.95
          ("h+32", (32, 0), ALL, "all")]                    # axis control: vertical only
         if not BANDS else
         [("none", (0, 0), ALL, "all"), ("hw+32 fast", (32, 32), ALL, "fast"),
          ("hw+32 image-scale", (32, 32), ALL, "image"), ("hw+32 slow", (32, 32), ALL, "slow")])
if SMALL:
    CONDS = [("none", (0, 0), ALL, "all"), ("hw+4", (4, 4), ALL, "all"), ("hw+8", (8, 8), ALL, "all"),
             ("hw-16", (-16, -16), ALL, "all"),            # negative: the text anchor sits inside the image
             ("hw-32", (-32, -32), ALL, "all")]

a, b, axis, omega = torch.load(f"results/e0_{MODEL}.pt", weights_only=False)["pair_table"]
a, b, axis, omega = torch.as_tensor(a), torch.as_tensor(b), np.array(axis), np.array(omega)
lam = np.where(omega > 0, 2 * np.pi / np.maximum(omega * STEP, 1e-12), np.inf)   # wavelength in tokens
BAND = {"all": np.ones(len(omega), bool), "fast": lam < SIDE / 4,
        "image": (lam >= SIDE / 4) & (lam <= 2 * SIDE), "slow": lam > 2 * SIDE}

def channel_delta(shift_hw, band):
    """Extra angle per channel = omega * shift (position units) for h/w pairs in the band."""
    d = torch.zeros(int(max(a.max(), b.max())) + 1, dtype=torch.float64)
    for p in range(len(omega)):
        if axis[p] in (1, 2) and BAND[band][p]:
            d[a[p]] = d[b[p]] = omega[p] * shift_hw[axis[p] - 1] * STEP
    return d

prompts = {i: PROMPTS[i] for i in SUBJECTS}
if MODEL == "flux3":
    caps = json.load(open("results/captions_flux3.json")); prompts = {i: caps[PROMPTS[i]] for i in SUBJECTS}

pipe, tf, run = load(MODEL, torch.bfloat16)
st = {"n_img": None, "sigma": 1.0, "delta": None, "lo": 0.0, "hi": 1.01}
def on_tf(mod, args, kwargs):
    st["n_img"] = kwargs["hidden_states"].shape[1]
    t = float(kwargs["timestep"].flatten()[0]); st["sigma"] = t / 1000 if t > 1.5 else t
def on_pos(mod, args, out):                       # image-token call only: rotate selected pairs = shift their positions
    cos, sin = out
    if st["delta"] is None or cos.shape[-2] != st["n_img"] or not (st["lo"] < st["sigma"] <= st["hi"]): return out
    d = st["delta"].to(cos.device, cos.dtype); cd, sd = torch.cos(d), torch.sin(d)
    return (cos * cd - sin * sd, sin * cd + cos * sd)
hooks = [tf.register_forward_pre_hook(on_tf, with_kwargs=True), tf.pos_embed.register_forward_hook(on_pos)]

out_dir = f"results/shift_{MODEL}"; os.makedirs(out_dir, exist_ok=True)
meta_path = f"{out_dir}/meta.json"; meta = json.load(open(meta_path)) if os.path.exists(meta_path) else []
done = {m["path"] for m in meta}
try:
    for i, label in SUBJECTS.items():
        for seed in SEEDS:
            for name, shift, (lo, hi), band in CONDS:
                path = f"{out_dir}/{i:02d}_s{seed}_{name.replace(' ', '_').replace('+', 'p')}.png"
                if path in done: continue                                   # resumable
                st.update(delta=None if name == "none" else channel_delta(shift, band), lo=lo, hi=hi)
                run(prompts[i], RES, RES, STEPS, seed).save(path)
                meta.append(dict(prompt=i, label=label, seed=seed, cond=name, path=path))
                json.dump(meta, open(meta_path, "w"), indent=1)
            print(f"prompt {i} ({label}) seed {seed} done", flush=True)
finally:
    for h in hooks: h.remove()