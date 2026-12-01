import numpy as np
rng = np.random.default_rng(0)
N, T = 64, 4000
omega = 2000.0 ** (-np.arange(16) / 16)

def mean_profile(q, k, w):
    out = np.zeros(N)
    for d in range(N):
        out[d] = (q[:, d:] * np.conj(k[:, :N-d]) * np.exp(1j * w * d)).real.mean()
    return out

cg = lambda: (rng.standard_normal((T, N)) + 1j * rng.standard_normal((T, N))) / np.sqrt(2)
print("zero-mean:", max(np.abs(mean_profile(cg(), cg(), w)).max() for w in omega))
w = omega[0]; q = 1 + 0.3 * cg(); k = np.exp(1j * w) + 0.3 * cg()
print("aligned, argmax offset:", mean_profile(q, k, w).argmax())            # expect 1
kern = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)
x = np.array([np.convolve(r, kern, mode="same") for r in cg()])
p = mean_profile(x, x, 0.0); print("content decay, w=0:", np.round(p[[0, 2, 4, 8, 16]] / p[0], 2))
th = np.linspace(0, 2 * np.pi, 20000, endpoint=False)
for A in (0.5, 2.0, 10.0):
    I = [np.mean(np.exp(A * np.cos(th)) * np.cos(n * th)) for n in range(4)]
    print(f"A={A}: 2w/w={I[2]/I[1]:.2f} 3w/w={I[3]/I[1]:.2f}")