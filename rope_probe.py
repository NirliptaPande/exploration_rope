# rope_probe.py  -  E0 (sanity) and E1/E2 (capture) for FLUX-family transformers in diffusers.
# Untested sketch. E0 checks every assumption below before E1/E2 results are trusted.
import importlib, inspect, math, re
from collections import Counter
import torch
import torch.nn.functional as F

# ------------------------------------------------------------------ rotary helpers
def pairs_and_angles(freqs, unbind_dim, D):
    """Channel pairs (a, b) and per-token angles theta [S, P], following diffusers' apply_rotary_emb."""
    if isinstance(freqs, (tuple, list)):                          # real form: (cos, sin), each [S, D]
        cos, sin = freqs[0].reshape(-1, D).double(), freqs[1].reshape(-1, D).double()
        if unbind_dim == -1: a = torch.arange(0, D, 2); b = a + 1      # interleaved (2j, 2j+1)
        else:                a = torch.arange(D // 2); b = a + D // 2  # half-split (j, j+D/2)
        theta = torch.atan2(sin[:, a.to(sin.device)], cos[:, a.to(cos.device)])
    else:                                                         # complex form [S, D/2]
        a = torch.arange(0, D, 2); b = a + 1
        theta = torch.angle(freqs.reshape(-1, D // 2)).double()
    return a, b, theta.cpu()

def to_complex(x, a, b):
    x = x.double() if x.dtype == torch.float64 else x.float()
    return torch.complex(x[..., a.to(x.device)], x[..., b.to(x.device)])

@torch.no_grad()
def pair_table(rope_module, ids_example, D, unbind_dim):
    """Replay the model's own rope module on unit offsets: which axis each pair uses, and its omega."""
    n = ids_example.shape[-1]
    ids = torch.eye(n, dtype=ids_example.dtype, device=ids_example.device)
    ids = ids.reshape(*([1] * (ids_example.dim() - 2)), n, n)
    a, b, th = pairs_and_angles(rope_module(ids), unbind_dim, D)   # th [n_axes, P]
    assert ((th.abs() > 1e-9).sum(0) <= 1).all(), "a pair rotates on more than one axis"
    omega = th.abs().max(0).values
    axis = torch.where(omega > 1e-9, th.abs().argmax(0), torch.full_like(omega, -1, dtype=torch.long))
    return a, b, axis.tolist(), omega.tolist()

def decode_positions(theta, axis, omega):
    """Positions [S, n_axes] from the angles actually used, resolving 2π wraps from slow to fast pairs."""
    pos = torch.zeros(theta.shape[0], max(axis) + 1, dtype=torch.float64)
    for ax in range(pos.shape[1]):
        ps = sorted((p for p in range(len(axis)) if axis[p] == ax), key=lambda p: omega[p])
        if not ps: continue
        est = theta[:, ps[0]] / omega[ps[0]]
        for p in ps[1:]:
            k = torch.round((est * omega[p] - theta[:, p]) / (2 * math.pi))
            est = (theta[:, p] + 2 * math.pi * k) / omega[p]
        pos[:, ax] = est
    return pos

def segments(S, n_txt, n_img):
    if n_txt is not None and n_img is not None and S == n_txt + n_img:
        return {"txt": slice(0, n_txt), "img": slice(n_txt, S)}    # FLUX.1/.2 order: [text | image]
    if n_img is not None and S == n_img: return {"img": slice(0, S)}
    if n_txt is not None and S == n_txt: return {"txt": slice(0, S)}
    return {"unknown": slice(0, S)}

def _step(v):
    u = torch.unique((v * 1000).round() / 1000)
    return (u[1:] - u[:-1]).min() if len(u) > 1 else torch.tensor(1.0, dtype=v.dtype)

wrap = lambda d: torch.remainder(d + math.pi, 2 * math.pi) - math.pi

# ------------------------------------------------------------------ the probe
class RopeProbe:
    """Wraps the module-level apply_rotary_emb. Calls arrive as (query, key) pairs; handlers get both."""
    def __init__(self, transformer, module_path, fn_name="apply_rotary_emb", batch_index=0):
        self.tf, self.fn_name, self.batch_index = transformer, fn_name, batch_index
        self.mod = importlib.import_module(module_path)
        if not hasattr(self.mod, fn_name):
            raise AttributeError(f"{module_path} has no {fn_name}; candidates: "
                                 f"{[n for n in dir(self.mod) if re.search('rot|rope', n, re.I)]}")
        self.orig = getattr(self.mod, fn_name); self.sig = inspect.signature(self.orig)
        self.handlers, self.hooks, self.call_log = [], [], []
        self.capture_inputs, self.saved_inputs = False, None
        self.new_sample()

    def new_sample(self):
        self.step, self.call, self._last_t, self._q = -1, 0, None, None
        self.block = self.sigma = self.n_txt = self.n_img = None

    def install(self):
        setattr(self.mod, self.fn_name, self._wrapped)
        for name, m in self.tf.named_modules():                    # a "block" = parent of an Attention module
            if any("Attention" in type(c).__name__ for c in m.children()):
                self.hooks.append(m.register_forward_pre_hook(lambda mod, args, n=name: setattr(self, "block", n)))
        self.hooks.append(self.tf.register_forward_pre_hook(self._on_tf, with_kwargs=True))
        return self

    def remove(self):
        setattr(self.mod, self.fn_name, self.orig)
        for h in self.hooks: h.remove()
        self.hooks = []

    def _on_tf(self, mod, args, kwargs):
        get = lambda k, i: kwargs.get(k, args[i] if len(args) > i else None)
        t = get("timestep", 2); t = float(t.flatten()[0]) if torch.is_tensor(t) else float(t)
        if t != self._last_t: self.step, self.call, self._last_t = self.step + 1, 0, t
        else: self.call += 1
        self.sigma = t / 1000.0 if t > 1.5 else t
        hs, ehs = get("hidden_states", 0), get("encoder_hidden_states", 1)
        self.n_img = hs.shape[1] if torch.is_tensor(hs) else None
        self.n_txt = ehs.shape[1] if torch.is_tensor(ehs) else None
        self.call_log.append((self.step, self.call, round(self.sigma, 4),
                              tuple(hs.shape) if torch.is_tensor(hs) else None,
                              tuple(ehs.shape) if torch.is_tensor(ehs) else None,
                              round(float(ehs.float().norm()), 2) if torch.is_tensor(ehs) else None))
        if self.capture_inputs and self.saved_inputs is None:
            cl = lambda v: v.detach().clone() if torch.is_tensor(v) else v
            self.saved_inputs = (tuple(cl(a) for a in args), {k: cl(v) for k, v in kwargs.items()})

    def _wrapped(self, *args, **kwargs):
        out = self.orig(*args, **kwargs)
        ba = self.sig.bind(*args, **kwargs); ba.apply_defaults(); A = ba.arguments
        x, freqs = A["x"], A["freqs_cis"]
        sd, ub = A.get("sequence_dim", 2), A.get("use_real_unbind_dim", -1)
        bshd = (lambda t: t) if sd == 1 else (lambda t: t.transpose(1, 2))     # -> [B, S, H, D]
        if self._q is None:
            self._q = (bshd(x), bshd(out))
        else:
            (q_pre, q_post), self._q = self._q, None
            for h in self.handlers: h(self, q_pre, q_post, bshd(x), bshd(out), freqs, ub)
        return out

# ------------------------------------------------------------------ E0
class Inventory:
    def __init__(self): self.rows, self.saved = [], None
    def __call__(self, p, q_pre, q_post, k_pre, k_post, freqs, unbind):
        seg = segments(q_pre.shape[1], p.n_txt, p.n_img)
        self.rows.append(dict(step=p.step, call=p.call, block=p.block, q=tuple(q_pre.shape),
                              k=tuple(k_pre.shape), unbind=unbind, seg=tuple(seg)))
        if self.saved is None and p.step == 0 and p.call == 0 and set(seg) == {"txt", "img"}:
            cp = lambda t: t[p.batch_index].detach().double().cpu()
            fr = (tuple(f.detach().double().cpu() for f in freqs) if isinstance(freqs, (tuple, list))
                  else freqs.detach().cpu())
            self.saved = dict(block=p.block, q_pre=cp(q_pre), q_post=cp(q_post), k_pre=cp(k_pre),
                              k_post=cp(k_post), freqs=fr, unbind=unbind, n_txt=p.n_txt)

def hook_rope_modules(tf):
    found, hooks = {}, []
    for name, m in tf.named_modules():
        if re.search(r"posembed|rotary|rope", type(m).__name__, re.I):
            def pre(mod, args, name=name):
                if args and torch.is_tensor(args[0]): found.setdefault(name, (mod, args[0].detach().clone()))
            hooks.append(m.register_forward_pre_hook(pre))
    return found, hooks

@torch.no_grad()
def run_e0(transformer, module_path, run_pipe, shift=17):
    probe, inv = RopeProbe(transformer, module_path), Inventory()
    probe.handlers.append(inv); probe.capture_inputs = True
    rope_found, rope_hooks = hook_rope_modules(transformer)
    sdpa_log, orig_sdpa = [], F.scaled_dot_product_attention
    def sdpa(q, k, v, *args, **kw):
        m = kw.get("attn_mask", args[0] if args else None)
        if len(sdpa_log) < 500: sdpa_log.append((probe.block, None if m is None else tuple(m.shape), kw.get("scale")))
        s = inv.saved
        if s is not None and "sdpa_q" not in s and probe.block == s["block"]:
            s["sdpa_q"] = q[probe.batch_index].transpose(0, 1).detach().double().cpu()   # [S, H, D]
        return orig_sdpa(q, k, v, *args, **kw)
    probe.install(); F.scaled_dot_product_attention = sdpa
    try: run_pipe()
    finally:
        probe.remove(); F.scaled_dot_product_attention = orig_sdpa
        for h in rope_hooks: h.remove()

    print("== transformer calls (step, call, sigma, hidden, encoder, |encoder|) ==")
    for r in probe.call_log[:6]: print("  ", r)
    print("== rope modules ==", {k: (type(m).__name__, tuple(a.shape), str(a.dtype)) for k, (m, a) in rope_found.items()})
    first = [r for r in inv.rows if r["step"] == 0 and r["call"] == 0]
    print(f"== rope q/k pairs at step 0, call 0: {len(first)} over {len({r['block'] for r in first})} blocks ==")
    print("   (S, segments, unbind):", Counter((r["q"][1], r["seg"], r["unbind"]) for r in first))
    print("   q and k shapes always equal:", all(r["q"] == r["k"] for r in inv.rows))
    print("== SDPA ==", f"{len(sdpa_log)} calls" if sdpa_log else "none seen (switch to the native attention backend)",
          "| masks:", {r[1] for r in sdpa_log}, "| scales:", {r[2] for r in sdpa_log})
    if inv.saved is None or not rope_found:
        print("!! no joint text+image call or no rope module found - paste this output"); return None

    s = inv.saved; D = s["q_pre"].shape[-1]
    rope_mod, rope_arg = next(iter(rope_found.values()))
    a, b, axis, omega = pair_table(rope_mod, rope_arg, D, s["unbind"])
    print("== pair table ==")
    for ax in sorted(set(axis)):
        ws = [omega[p] for p in range(len(axis)) if axis[p] == ax]
        print(f"   axis {ax}: {len(ws)} pairs, omega {max(ws):.4g} .. {min(ws):.4g}" if ax >= 0 else f"   never rotates: {len(ws)} pairs")

    if "sdpa_q" in s:
        e = lambda x: ((s["sdpa_q"] - x).abs().max() / x.abs().max()).item()
        print(f"== (0) SDPA query vs post-rope q: {e(s['q_post']):.2e}  (vs post-rope k: {e(s['k_post']):.2e})")
    _, _, th = pairs_and_angles(s["freqs"], s["unbind"], D)
    zq_pre, zq_post = to_complex(s["q_pre"], a, b), to_complex(s["q_post"], a, b)        # [S, H, P]
    errs = {sg: ((zq_pre * torch.exp(1j * sg * th)[:, None] - zq_post).abs().max() / zq_post.abs().max()).item()
            for sg in (1, -1)}
    sign = min(errs, key=errs.get)
    print(f"== (1) rotation convention: err sign+ {errs[1]:.2e}, sign- {errs[-1]:.2e} -> {sign:+d}")

    pos = decode_positions(th, axis, omega)
    th_re = torch.stack([omega[p] * pos[:, axis[p]] if axis[p] >= 0 else torch.zeros(len(pos), dtype=torch.float64)
                         for p in range(len(axis))], 1)
    print(f"== (2) angles rebuilt from decoded positions: max err {wrap(th - th_re).abs().max().item():.2e}")
    nt = s["n_txt"]
    for g, P in (("text", pos[:nt]), ("image", pos[nt:])):
        for ax in range(pos.shape[1]):
            u = torch.unique((P[:, ax] * 1000).round() / 1000)
            st = (u[1:] - u[:-1]).min().item() if len(u) > 1 else 0.0
            print(f"   {g:5s} axis {ax}: {len(u):5d} values in [{u.min().item():.3f}, {u.max().item():.3f}], step {st:.3f}")

    h, Q = 0, 64
    zq, zk = zq_pre[:Q, h], to_complex(s["k_pre"], a, b)[:, h]                          # [Q, P], [S, P]
    L_pairs = (zq[:, None] * zk.conj()[None] * torch.exp(1j * sign * (th_re[:Q, None] - th_re[None]))).real.sum(-1)
    L_true = s["q_post"][:Q, h] @ s["k_post"][:, h].T
    print(f"== (3) per-pair