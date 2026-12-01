# which_branch.py
import sys, torch
from rope_probe import RopeProbe
from models import load

model = sys.argv[1]                                  # flux2 | flux3
pipe, tf, run = load(model, torch.bfloat16)
for p in ["a red fox standing in the snow", "a city street at night with neon signs and wet pavement"]:
    probe = RopeProbe(tf, type(tf).__module__).install()
    try: run(p, 512, 512, 1, 0)
    finally: probe.remove()
    print(p, "->", [(r[1], r[5]) for r in probe.call_log])   # (call index, |encoder|); the changing one is the prompt