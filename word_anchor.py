# word_anchor.py  -  does moving ONE word's position move that object?   (FLUX.2)
#
#   python word_anchor.py                     # move the subject word to (h, w) = (48, 48)
#   python word_anchor.py --target 16 48
#   python word_anchor.py --early             # move the word only while sigma > 0.95, as in "hw+32 early"
#   python measure_shift.py flux2_word        # subject displacement vs "none"
#
# Every text token normally sits at h = w = 0. Here the subject word's tokens get h, w = target, in the
# prompt pass only (the empty-prompt pass of classifier-free guidance is left alone).
# Control: the same number of padding tokens moved to the same place.
# If the text position is an anchor, "word@..." should move the subject toward the target and "pad@..." should not.
# Run from the exploration_rope folder.

import argparse, json, os
import torch
from models import load
from prompts import PROMPTS

ap = argparse.ArgumentParser()
ap.add_argument("--target", type=int, nargs=2, default=[48, 48], metavar=("H", "W"))
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--steps", type=int, default=50)
ap.add_argument("--early", action="store_true", help="move the word only while sigma > 0.95")
a = ap.parse_args()

RES = 1024
N_IMG = (RES // 16) ** 2
SUBJECTS = {0: "fox", 4: "bowl", 5: "lighthouse", 6: "bicycle", 9: "dog", 17: "child", 19: "tree", 20: "toy dragon"}
WORD = {**SUBJECTS, 9: "puppy"}                   # prompt 9 says "golden retriever puppy", not "dog"
pipe, tf, run = load("flux2", torch.bfloat16)
tok = pipe.tokenizer


def token_positions(prompt, word):
    """Where `word` and the padding sit in the 512-token text sequence, tokenized exactly as the pipeline does."""
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    enc = tok(text, padding="max_length", truncation=True, max_length=512)
    ids, mask = enc["input_ids"], enc["attention_mask"]
    w = tok(" " + word, add_special_tokens=False)["input_ids"]
    starts = [s for s in range(len(ids) - len(w) + 1) if ids[s:s + len(w)] == w]
    assert starts, f"'{word}' not found in the tokens of: {prompt}"
    pads = [k for k, m in enumerate(mask) if m == 0][: len(w)]
    return list(range(starts[0], starts[0] + len(w))), pads


# ---- which pass is running: the prompt pass comes first in every step, then the empty-prompt pass
state = {"move": None, "cond_ptr": None, "is_cond": False, "sigma": 1.0}
def which_pass(module, args, kwargs):
    p = kwargs["encoder_hidden_states"].data_ptr()
    if state["cond_ptr"] is None:
        state["cond_ptr"] = p
    state["is_cond"] = p == state["cond_ptr"]
    t = float(kwargs["timestep"].flatten()[0])
    state["sigma"] = t / 1000 if t > 1.5 else t     # as in shift_experiment.py

# ---- the intervention: give the chosen text tokens h, w = target
def move_tokens(module, args):
    ids = args[0]
    if state["move"] is None or not state["is_cond"] or ids.shape[-2] == N_IMG:   # image call or empty-prompt pass
        return None
    if a.early and state["sigma"] <= 0.95:                                        # --early: first steps only
        return None
    x = ids.clone()
    x[state["move"], 1] = a.target[0]
    x[state["move"], 2] = a.target[1]
    return (x,) + tuple(args[1:])

tf.register_forward_pre_hook(which_pass, with_kwargs=True)
tf.pos_embed.register_forward_pre_hook(move_tokens)

out = "results/shift_flux2_word"
os.makedirs(out, exist_ok=True)
meta_path = f"{out}/meta.json"
meta = json.load(open(meta_path)) if os.path.exists(meta_path) else []
done = {m["path"] for m in meta}                  # resumable

h, w = a.target
when = " early" if a.early else ""
for i, label in SUBJECTS.items():
    word_idx, pad_idx = token_positions(PROMPTS[i], WORD[i])
    for seed in a.seeds:
        for cond, move in (("none", None), (f"word@{h},{w}{when}", word_idx), (f"pad@{h},{w}{when}", pad_idx)):
            path = f"{out}/{i:02d}_s{seed}_{cond.replace('@', '_').replace(',', '-').replace(' ', '_')}.png"
            if path in done:
                continue
            state.update(move=move, cond_ptr=None)
            run(PROMPTS[i], RES, RES, a.steps, seed).save(path)
            meta.append(dict(prompt=i, label=label, seed=seed, cond=cond, path=path))
            json.dump(meta, open(meta_path, "w"), indent=1)
        print(f"prompt {i} ({label}) seed {seed} done", flush=True)