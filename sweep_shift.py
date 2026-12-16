# sweep_shift.py  -  move the RoPE positions by a range of distances and see where things change
#
#   python sweep_shift.py --model flux2 --mode null
#       Every token (text and image) moves by delta, on every axis. RoPE only sees position
#       differences, so nothing should change at any delta, until float32 can no longer hold
#       the positions: FLUX.2's pos_embed turns ids into float32, which is exact only up to 2**24.
#       Prints a table and writes results/sweep_null_<model>.csv.
#
#   python sweep_shift.py --model flux2 --mode image
#       Only the image tokens move, on h and w (as in shift_experiment.py). The text stays at
#       h = w = 0, so only the image-text offsets change. Images are saved in shift_experiment.py's
#       format, plus one contact sheet per prompt and seed, so
#           python measure_shift.py flux2_sweep
#       measures how far the subject moves at each delta, with no edits to measure_shift.py.
#
# delta is in tokens (one token = 16x16 pixels). Run from the exploration_rope folder.

import argparse, csv, json, os
import numpy as np
import torch
from PIL import Image, ImageDraw
from models import load, E0_CAPTION
from prompts import PROMPTS

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["flux2", "flux3"], default="flux2")
ap.add_argument("--mode", choices=["null", "image"], required=True)
ap.add_argument("--deltas", type=int, nargs="+", default=None, help="shift distances in tokens")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--steps", type=int, default=50)
a = ap.parse_args()

NULL = a.mode == "null"
deltas = a.deltas or ([1, 17, 1024, 2**20, 2**23, 2**24, 2**25] if NULL else [4, 8, 16, 32, 48, 64, 96, 128])
res = 512 if NULL else 1024
dtype = torch.float32 if NULL else torch.bfloat16   # null: fp32 keeps rounding out of the way; image: as in shift_experiment.py
STEP = 1.0 if a.model == "flux2" else 0.5           # FLUX.3 spaces image positions 0.5 apart
n_img = (res // 16) ** 2                            # one image token per 16x16 pixels

pipe, tf, run = load(a.model, dtype)


# ---- the intervention: one pre-hook on pos_embed, the only place positions enter the model.
#      pos_embed runs twice per forward pass: once with the text ids, once with the image ids.
shift = {"tokens": 0}

def shift_positions(module, args):
    ids, d = args[0], shift["tokens"] * STEP
    if d == 0:
        return None
    x = ids.double()
    if NULL:
        x = x + d                                   # every token, every axis
    elif ids.shape[-2] == n_img:
        x[..., 1:3] += d                            # image tokens, h and w axes only
    else:
        return None                                 # the text call: text stays at h = w = 0
    x = x.to(ids.dtype) if ids.is_floating_point() else x.round().long()
    return (x,) + tuple(args[1:])

tf.pos_embed.register_forward_pre_hook(shift_positions)


if NULL:
    # inputs of the transformer's first call, to compare one denoiser call exactly (E0 check (4))
    saved = {}
    def grab(module, args, kwargs):
        if not saved:
            c = lambda v: v.clone() if torch.is_tensor(v) else v
            saved["args"] = tuple(c(v) for v in args)
            saved["kwargs"] = {k: c(v) for k, v in kwargs.items()}
    h = tf.register_forward_pre_hook(grab, with_kwargs=True)
    run(E0_CAPTION, res, res, 1, 0)
    h.remove()

    def one_call(tokens):
        shift["tokens"] = tokens
        with torch.no_grad():
            return tf(*saved["args"], **saved["kwargs"])[0]

    def whole_image(tokens):
        shift["tokens"] = tokens
        return np.asarray(run(E0_CAPTION, res, res, a.steps, a.seeds[0]), dtype=np.float32)

    out0, img0 = one_call(0), whole_image(0)
    rows = []
    print(f"{'delta':>10} {'one call: rel change':>22} {'image: max px diff':>20} {'mean px diff':>14}")
    for t in deltas:
        rel = ((one_call(t) - out0).abs().max() / out0.abs().max()).item()
        diff = np.abs(whole_image(t) - img0)
        rows.append([t, rel, float(diff.max()), float(diff.mean())])
        print(f"{t:>10} {rel:>22.2e} {diff.max():>20.1f} {diff.mean():>14.3f}", flush=True)
    os.makedirs("results", exist_ok=True)
    with open(f"results/sweep_null_{a.model}.csv", "w", newline="") as f:
        csv.writer(f).writerows([["delta_tokens", "rel_change_one_call", "max_px_diff", "mean_px_diff"]] + rows)

else:
    SUBJECTS = {0: "fox", 4: "bowl", 5: "lighthouse", 6: "bicycle", 9: "dog", 17: "child", 19: "tree", 20: "toy dragon"}
    prompts = {i: PROMPTS[i] for i in SUBJECTS}
    if a.model == "flux3":                          # FLUX.3 expects the cached full captions
        caps = json.load(open("results/captions_flux3.json"))
        prompts = {i: caps[PROMPTS[i]] for i in SUBJECTS}

    out = f"results/shift_{a.model}_sweep"
    os.makedirs(out, exist_ok=True)
    meta_path = f"{out}/meta.json"
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else []
    done = {m["path"] for m in meta}                # resumable: finished images are skipped

    T = 192                                         # thumbnail size on the contact sheets
    for i, label in SUBJECTS.items():
        for seed in a.seeds:
            thumbs = []
            for t in [0] + deltas:
                cond = "none" if t == 0 else f"hw+{t}"
                path = f"{out}/{i:02d}_s{seed}_{'none' if t == 0 else f'hwp{t}'}.png"
                if path not in done:
                    shift["tokens"] = t
                    run(prompts[i], res, res, a.steps, seed).save(path)
                    meta.append(dict(prompt=i, label=label, seed=seed, cond=cond, path=path))
                    json.dump(meta, open(meta_path, "w"), indent=1)
                thumbs.append((cond, Image.open(path).convert("RGB").resize((T, T))))
            sheet = Image.new("RGB", (T * len(thumbs), T + 20), "white")
            dr = ImageDraw.Draw(sheet)
            for j, (cond, im) in enumerate(thumbs):
                sheet.paste(im, (j * T, 20))
                dr.text((j * T + 4, 4), cond, fill="black")
            sheet.save(f"{out}/sheet_{i:02d}_s{seed}.png")
            print(f"prompt {i} ({label}) seed {seed} done", flush=True)