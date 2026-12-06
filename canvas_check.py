# canvas_check.py   usage: python canvas_check.py flux2
import json, sys, numpy as np
from collections import defaultdict
from PIL import Image
from transformers import pipeline
MODEL = sys.argv[1]; TOK, S = 16, 64
meta = json.load(open(f"results/shift_{MODEL}/meta.json"))
det = pipeline("zero-shot-object-detection", model="google/owlv2-base-patch16-ensemble", device=0)
boxes = {}
def box(m):                                   # (cx, cy, w, h) of the top detection, in pixels
    if m["path"] not in boxes:
        out = det(Image.open(m["path"]).convert("RGB"), candidate_labels=[m["label"]])
        b = max(out, key=lambda o: o["score"])["box"] if out else None
        boxes[m["path"]] = None if b is None else np.array([(b["xmin"] + b["xmax"]) / 2, (b["ymin"] + b["ymax"]) / 2,
                                                            b["xmax"] - b["xmin"], b["ymax"] - b["ymin"]], float)
    return boxes[m["path"]]
SHIFT = {"hw+16": (16, 16), "hw+32": (32, 32), "hw+32 early": (32, 32), "hw+32 late": (32, 32), "h+32": (32, 0),
         "hw+32 fast": (32, 32), "hw+32 image-scale": (32, 32), "hw+32 slow": (32, 32)}       # (h shift, w shift)
ref = {(m["prompt"], m["seed"]): m for m in meta if m["cond"] == "none"}
res = defaultdict(list)
for m in meta:
    r = ref.get((m["prompt"], m["seed"]))
    if m["cond"] == "none" or r is None: continue
    b0, b1 = box(r), box(m)
    if b0 is not None and b1 is not None:
        res[m["cond"]].append([(b1[0] - b0[0]) / TOK, (b1[1] - b0[1]) / TOK, b1[2] / b0[2], b1[3] / b0[3]])
print("canvas hypothesis: shift +c -> move -c/2, scale (64+c)/64   (late-only conditions should show ~0 / ~1)")
print(f"{'condition':20s}  n   dx    dy   | pred dx pred dy | width x height x | pred w x pred h x")
for c, v in res.items():
    v = np.array(v); h, w = SHIFT.get(c, (0, 0))
    print(f"{c:20s} {len(v):3d} {v[:, 0].mean():+5.1f} {v[:, 1].mean():+5.1f} | {-w / 2:+6.1f} {-h / 2:+6.1f}  | "
          f"{np.median(v[:, 2]):6.2f} {np.median(v[:, 3]):7.2f}  | {(S + w) / S:6.2f} {(S + h) / S:7.2f}")