# roll_grid.py  -  does the seed's noise hold the subject back?   (FLUX.2)
# 2 x 2 grid: shift on/off  x  roll on/off
#
#   python roll_grid.py --delta 32
#   python measure_shift.py flux2_roll        # subject and scene displacement vs "none"
#
# shift: image positions +delta on h and w (as in shift_experiment.py). Text-anchor prediction: subject moves -delta.
# roll:  the starting noise moved by -delta tokens on h and w, once, before the first step. FLUX samples
#        deterministically, so the starting noise is the only noise there is. Rolled Gaussian noise is still
#        Gaussian noise: a normal sample, with its pattern moved (edges wrap around).
# Both push the subject the same way. If "shift+roll" moves it the full -delta while "shift" moves it about
# a third, the noise was holding it back. "roll" alone shows how much the layout follows the seed.
# Run from the exploration_rope folder.

import argparse, json, os
import torch
from models import load
from prompts import PROMPTS

ap = argparse.ArgumentParser()
ap.add_argument("--delta", type=int, default=32)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--steps", type=int, default=50)
a = ap.parse_args()

RES = 1024
GRID = RES // 16                                  # 64 x 64 tokens
SUBJECTS = {0: "fox", 4: "bowl", 5: "lighthouse", 6: "bicycle", 9: "dog", 17: "child", 19: "tree", 20: "toy dragon"}
pipe, tf, run = load("flux2", torch.bfloat16)

# ---- shift: same hook as sweep_shift.py --mode image
state = {"shift": 0}
def shift_positions(module, args):
    ids = args[0]
    if state["shift"] == 0 or ids.shape[-2] != GRID * GRID:   # nothing to do, or the text call
        return None
    x = ids.clone()
    x[:, 1:3] += state["shift"]                               # image tokens, h and w
    return (x,) + tuple(args[1:])
tf.pos_embed.register_forward_pre_hook(shift_positions)

# ---- roll: the noise the pipeline would draw for this seed, on the token grid [1, C, 64, 64]
def start_noise(seed):
    g = torch.Generator("cuda").manual_seed(seed)
    return torch.randn((1, tf.config.in_channels, GRID, GRID), generator=g, device="cuda", dtype=torch.bfloat16)

d = a.delta
CONDS = [("none", 0, False), (f"shift{d}", d, False), (f"roll{d}", 0, True), (f"shift{d}+roll{d}", d, True)]

out = "results/shift_flux2_roll"
os.makedirs(out, exist_ok=True)
meta_path = f"{out}/meta.json"
meta = json.load(open(meta_path)) if os.path.exists(meta_path) else []
done = {m["path"] for m in meta}                  # resumable

for i, label in SUBJECTS.items():
    for seed in a.seeds:
        z = start_noise(seed)
        for cond, shift, roll in CONDS:
            path = f"{out}/{i:02d}_s{seed}_{cond.replace('+', '_')}.png"
            if path in done:
                continue
            state["shift"] = shift
            zz = torch.roll(z, shifts=(-d, -d), dims=(2, 3)) if roll else z
            image = pipe(prompt=PROMPTS[i], height=RES, width=RES, guidance_scale=4.0,
                         num_inference_steps=a.steps, latents=zz).images[0]
            image.save(path)
            meta.append(dict(prompt=i, label=label, seed=seed, cond=cond, path=path))
            json.dump(meta, open(meta_path, "w"), indent=1)
        print(f"prompt {i} ({label}) seed {seed} done", flush=True)