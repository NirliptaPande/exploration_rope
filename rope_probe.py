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
    def sdpa(*args, **kw):
        # torch signature: (query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False)
        q = kw["query"] if "query" in kw else args[0]
        m = kw["attn_mask"] if "attn_mask" in kw else (args[3] if len(args) > 3 else None)
        sc = kw["scale"] if "scale" in kw else (args[6] if len(args) > 6 else None)
        if len(sdpa_log) < 500: sdpa_log.append((probe.block, None if m is None else tuple(m.shape), sc))
        s = inv.saved
        if s is not None and "sdpa_q" not in s and probe.block == s["block"]:
            s["sdpa_q"] = q[probe.batch_index].transpose(0, 1).detach().double().cpu()   # [B,H,S,D] -> [S,H,D]
        return orig_sdpa(*args, **kw)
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
    print(f"== (3) per-pair logit reconstruction: rel err {((L_pairs - L_true).abs().max() / L_true.abs().max()).item():.2e}")

    args, kwargs = probe.saved_inputs
    out0 = transformer(*args, **kwargs)[0]
    fired = [0]
    def pre(mod, a_): fired[0] += 1; return (a_[0] + shift,) + tuple(a_[1:])
    hks = [m.register_forward_pre_hook(pre) for m, _ in rope_found.values()]
    try: out1 = transformer(*args, **kwargs)[0]
    finally:
        for hk in hks: hk.remove()
    print(f"== (4) shift all ids by {shift}: rel output change "
          f"{((out1 - out0).abs().max() / out0.abs().max()).item():.2e} (hook fired {fired[0]}x)")
    return dict(pair_table=(a, b, axis, omega), sign=sign, positions=pos)

# ------------------------------------------------------------------ E1 + E2
class E12Collector:
    """E2: per-pair q/k norms and coherence (pre-rope), per token segment.
       E1: mean logit parts and attention vs image offset, for sampled image queries."""
    def __init__(self, pair_table, log_steps, call_index=0, n_queries=256, central=0.5, max_r=96, scale=None, seed=0, sigma_targets=None):
        a, b, self.axis, self.omega = pair_table
        self.a, self.b = torch.as_tensor(a), torch.as_tensor(b)
        self.log_steps, self.call_index = set(log_steps), call_index
        self.nq, self.central, self.max_r, self.scale = n_queries, central, max_r, scale
        self.gen = torch.Generator().manual_seed(seed)
        self.e1, self.e2, self._pos, self._qidx = {}, {}, {}, {}
        self.sigma_targets = sorted(sigma_targets, reverse=True) if sigma_targets else None
        self._last_step, self._next, self._log = None, 0, False

    def _want(self, p):
        if p.call != self.call_index: return False
        if self.sigma_targets is None: return p.step in self.log_steps
        if p.step != self._last_step:                         # decide once per denoising step
            if p.step == 0: self._next = 0                    # new sample
            self._last_step, hit = p.step, False
            while self._next < len(self.sigma_targets) and p.sigma <= self.sigma_targets[self._next] + 1e-6:
                self._next += 1; hit = True
            self._log = hit
        return self._log
    
    @torch.no_grad()
    def __call__(self, p, q_pre, q_post, k_pre, k_post, freqs, unbind):
        if not self._want(p): return
        q_pre, q_post, k_pre, k_post = (t[p.batch_index].float() for t in (q_pre, q_post, k_pre, k_post))
        S, H, D = q_pre.shape
        seg, key = segments(S, p.n_txt, p.n_img), (round(p.sigma, 3), p.block)
        for g, sl in seg.items():                                                    # ---- E2
            for tag, x in (("q", q_pre), ("k", k_pre)):
                z = to_complex(x[sl], self.a, self.b)                                # [n, H, P]
                acc = self.e2.setdefault((*key, g, tag), [0, 0, 0])
                acc[0] = acc[0] + z.abs().sum(0).cpu(); acc[1] = acc[1] + z.sum(0).cpu(); acc[2] += z.shape[0]
        if "img" in seg:                                                             # ---- E1
            if S not in self._pos:
                self._pos[S] = decode_positions(pairs_and_angles(freqs, unbind, D)[2], self.axis, self.omega)
            self._e1(key, q_pre, q_post, k_pre, k_post, seg, self._pos[S])

    def _queries(self, grid):
        k = (len(grid), int(grid.max()))
        if k not in self._qidx:
            n = grid.max(0).values + 1
            lo = ((1 - self.central) / 2 * n).floor().long(); hi = n - lo
            ok = ((grid >= lo) & (grid < hi)).all(1).nonzero().squeeze(1)
            self._qidx[k] = ok[torch.randperm(len(ok), generator=self.gen)[: self.nq]]
        return self._qidx[k]

    def _e1(self, key, q_pre, q_post, k_pre, k_post, seg, pos):
        img, dev = seg["img"], q_post.device
        P = pos[img]
        var = [ax for ax in range(P.shape[1]) if P[:, ax].std() > 1e-6]              # axes varying over the image
        assert len(var) == 2, f"expected 2 varying axes over image tokens, got {var}"
        grid = torch.stack([((P[:, ax] - P[:, ax].min()) / _step(P[:, ax])).round().long() for ax in var], 1)
        rot = [i for i, ax in enumerate(self.axis) if ax in var]
        sta = [i for i, ax in enumerate(self.axis) if ax not in var]                 # static between image tokens
        ch = lambda ps: torch.cat([self.a[ps], self.b[ps]]).to(dev)
        qi_local = self._queries(grid); qi = qi_local.to(dev) + img.start
        sc = self.scale or q_post.shape[-1] ** -0.5
        def logits(x, y, c=None):
            xq, yk = x[qi].transpose(0, 1), y.transpose(0, 1)                         # [H, Q, D], [H, S, D]
            if c is not None: xq, yk = xq[..., c], yk[..., c]
            return torch.einsum("hqd,hkd->hqk", xq, yk) * sc
        L = logits(q_post, k_post); A = L.softmax(-1)
        X = {"attn": A[..., img], "logit": L[..., img],
             "rot": logits(q_post, k_post, ch(rot))[..., img],
             "rot_norope": logits(q_pre, k_pre, ch(rot))[..., img],
             "static": logits(q_post, k_post, ch(sta))[..., img]}
        gq = grid[qi_local]
        dh, dw = gq[:, None, 0] - grid[None, :, 0], gq[:, None, 1] - grid[None, :, 1]   # [Q, N]
        M = int(grid.max()) + 1
        r = (dh.float() ** 2 + dw.float() ** 2).sqrt().round().long().clamp(max=self.max_r)
        bins = {"radial": (r, torch.ones_like(r, dtype=torch.bool), self.max_r + 1),
                "d_axis0": (dh + M, dw == 0, 2 * M + 1), "d_axis1": (dw + M, dh == 0, 2 * M + 1)}
        for bname, (idx, ok, nb) in bins.items():
            ix, okd = idx[ok].to(dev), ok.to(dev)
            c = self.e1.setdefault((*key, bname, "count"), [0, 0]); c[0] = c[0] + torch.bincount(ix, minlength=nb).cpu()
            for qn, x in X.items():
                s = torch.zeros(x.shape[0], nb, device=dev).index_add_(1, ix, x[:, okd])
                acc = self.e1.setdefault((*key, bname, qn), [0, 0]); acc[0] = acc[0] + s.cpu()
        if "txt" in seg:
            acc = self.e1.setdefault((*key, "text_mass"), [0, 0])
            acc[0] = acc[0] + A[..., seg["txt"]].sum(-1).mean(-1).cpu(); acc[1] += 1

    def summary(self):
        out = {"axis": self.axis, "omega": self.omega, "e1": {}, "e2": {}}
        for k, (sa, sz, n) in self.e2.items():
            out["e2"][k] = {"mean_norm": sa / n, "coherence": sz.abs() / sa.clamp(min=1e-12)}
        for k, (s, n) in self.e1.items():
            if k[-1] == "count": continue
            out["e1"][k] = s / n if k[-1] == "text_mass" else s / self.e1[(*k[:-1], "count")][0].clamp(min=1)
        return out