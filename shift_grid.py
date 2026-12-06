# usage: python shift_grid.py      (FLUX.2; writes slides/shift_*.png)
import torch
from PIL import Image, ImageDraw
from models import load
pipe, tf, run = load("flux2", torch.bfloat16)
st = {"n_img": None, "sigma": 1.0, "shift": 0, "lo": 0.0, "hi": 1.01}
def on_tf(mod, args, kwargs):
    st["n_img"] = kwargs["hidden_states"].shape[1]
    t = float(kwargs["timestep"].flatten()[0]); st["sigma"] = t / 1000 if t > 1.5 else t
def on_pos(mod, args):                                              # image ids only: (t, h, w, l) -> move h and w
    ids = args[0]
    if st["shift"] and ids.shape[-2] == st["n_img"] and st["lo"] < st["sigma"] <= st["hi"]:
        ids = ids.clone(); ids[..., 1:3] += st["shift"]; return (ids,) + tuple(args[1:])
hooks = [tf.register_forward_pre_hook(on_tf, with_kwargs=True), tf.pos_embed.register_forward_pre_hook(on_pos)]
prompts = ["a red fox standing in a snowy field", "a single red apple on a white table",
           "a lighthouse on a small rocky island at sunset"]
conds = [("no shift", 0, 0.0, 1.01), ("shift 32, all steps", 32, 0.0, 1.01),
         ("shift 32, sigma>0.95 only", 32, 0.95, 1.01), ("shift 32, sigma<=0.95 only", 32, 0.0, 0.95)]
T = 256
try:
    for pi, p in enumerate(prompts):
        grid = Image.new("RGB", (T * len(conds), 30 + T * 4), "white"); d = ImageDraw.Draw(grid)
        for j, (label, c, lo, hi) in enumerate(conds):
            d.text((j * T + 5, 8), label, fill="black")
            for i, seed in enumerate(range(4)):
                st.update(shift=c, lo=lo, hi=hi)
                im = run(p, 1024, 1024, 50, seed).resize((T, T)); g = ImageDraw.Draw(im)
                g.line([(T // 2 - 10, T // 2), (T // 2 + 10, T // 2)], fill="cyan", width=2)
                g.line([(T // 2, T // 2 - 10), (T // 2, T // 2 + 10)], fill="cyan", width=2)
                grid.paste(im, (j * T, 30 + i * T))
        grid.save(f"slides/shift_{pi}.png"); print("saved", f"slides/shift_{pi}.png")
finally:
    for h in hooks: h.remove()