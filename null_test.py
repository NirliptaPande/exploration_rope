# null_test.py  -  is RoPE in FLUX purely relative?  (E0 check (4), on its own)
#
#   python null_test.py --model flux2                # shift EVERY token's position by 17: should change nothing
#   python null_test.py --model flux2 --image-only   # shift only the image tokens: NOT a null test
#
# RoPE rotates q and k by the angle omega * position. An attention logit only sees the
# difference of the two angles, so adding the same delta to every token's position
# should leave the model's output unchanged.
#
# In FLUX, positions enter the model in exactly one place:
#     cos, sin = transformer.pos_embed(ids)     # ids: [tokens, 4] integer positions
# pos_embed runs twice per forward pass: once with the text ids, once with the image ids.
# So one pre-hook that hands pos_embed `ids + delta` shifts every position in the model.
#
# Run from the exploration_rope folder (it uses load() from models.py).

import argparse
import numpy as np
import torch
from models import load, E0_CAPTION

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["flux2", "flux3"], default="flux2")
ap.add_argument("--delta", type=int, default=17)
ap.add_argument("--image-only", action="store_true")
ap.add_argument("--res", type=int, default=512)
ap.add_argument("--steps", type=int, default=50)
ap.add_argument("--bf16", action="store_true", help="default is fp32, as in run_e0.py")
a = ap.parse_args()

pipe, tf, run = load(a.model, torch.bfloat16 if a.bf16 else torch.float32)
n_img = (a.res // 16) ** 2                         # one image token per 16x16 pixels


# ---- the experiment: this hook is all of it
def shift_positions(module, args):
    ids = args[0]
    if a.image_only and ids.shape[-2] != n_img:    # this is the text call: leave the text where it is
        return None
    return (ids + a.delta,) + tuple(args[1:])      # all four axes (shift_experiment.py moves only h and w)


# ---- 1. one denoiser call at step 0, exactly what E0 check (4) does
saved = {}
def grab_inputs(module, args, kwargs):             # keep the transformer's inputs from its first call
    if not saved:
        clone = lambda v: v.clone() if torch.is_tensor(v) else v
        saved["args"] = tuple(clone(v) for v in args)
        saved["kwargs"] = {k: clone(v) for k, v in kwargs.items()}

h = tf.register_forward_pre_hook(grab_inputs, with_kwargs=True)
run(E0_CAPTION, a.res, a.res, 1, 0)
h.remove()

with torch.no_grad():
    out0 = tf(*saved["args"], **saved["kwargs"])[0]
    h = tf.pos_embed.register_forward_pre_hook(shift_positions)
    out1 = tf(*saved["args"], **saved["kwargs"])[0]
    h.remove()
rel = ((out1 - out0).abs().max() / out0.abs().max()).item()
print(f"one denoiser call:  relative output change {rel:.2e}")

# ---- 2. a whole generation, with the shift on at every step
img0 = np.asarray(run(E0_CAPTION, a.res, a.res, a.steps, 0), dtype=np.float32)
h = tf.pos_embed.register_forward_pre_hook(shift_positions)
img1 = np.asarray(run(E0_CAPTION, a.res, a.res, a.steps, 0), dtype=np.float32)
h.remove()
d = np.abs(img1 - img0)
print(f"whole image:        pixel difference (0-255) max {d.max():.1f}, mean {d.mean():.3f}")

tag = "image_only" if a.image_only else "all"
np.save(f"results/null_{a.model}_{tag}_d{a.delta}.npy", np.stack([img0, img1]))