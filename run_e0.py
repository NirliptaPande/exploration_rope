import argparse, os, torch
from rope_probe import run_e0
from models import load, force_native_attention, E0_CAPTION

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["flux2", "flux3"], required=True)
ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
ap.add_argument("--res", type=int, default=512)
a = ap.parse_args()

pipe, tf, run = load(a.model, torch.float32 if a.dtype == "fp32" else torch.bfloat16)
force_native_attention(tf)
module_path = type(tf).__module__
print("transformer:", type(tf).__name__, "| module:", module_path)
res = run_e0(tf, module_path, lambda: run(E0_CAPTION, a.res, a.res, 2, 0))
os.makedirs("results", exist_ok=True)
if res is not None:
    torch.save(res, f"results/e0_{a.model}.pt"); print(f"saved results/e0_{a.model}.pt")