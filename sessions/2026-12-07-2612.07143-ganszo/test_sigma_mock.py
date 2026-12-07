#!/usr/bin/env python3
"""CPU mock unit check of GaNsZO sigma/EMA/update math (numpy replica of the
driver's torch-autodiff formula; VM has no torch).

Checks:
1. sigma_hat via paper recipe (g_h, phi=g_h.delta_o, u=Hess(g) delta_o)
   equals analytic GN quadratic form delta_o^T W^T(diag p - p p^T) W delta_o / B
   for binary CE head, and is >= 0.
2. EMA: sigma <- 0.1 sigma + 0.9 sigma_hat, sigma_0=1.
3. Update: theta <- theta - (eta/sigma) * ((l_+-l)/mu) * z, and MeZO is
   the sigma=1 special case.
4. Finite-difference check: sigma_hat approx second directional derivative
   of g along delta_o (GN term is exact for g since g's Hessian is the
   whole story for the head-only composite).
"""
import numpy as np

rng = np.random.default_rng(20261207)
B, H = 16, 64
W = rng.normal(0, 0.3, size=(2, H))
h = rng.normal(0, 1, size=(B, H))
y = rng.integers(0, 2, size=B)
delta_o = rng.normal(0, 1, size=(B, H))


def ce_loss(hh):
    logits = hh @ W.T
    logits = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    return -np.log(p[np.arange(B), y]).mean(), p


# paper recipe, analytic gradients (what autodiff through g computes)
loss, p = ce_loss(h)
onehot = np.eye(2)[y]
g_h = (p - onehot) @ W / B                       # dg/dh  [B,H]
# u = d/dh [g_h . delta_o] = Hess(g) delta_o, per-example block /B
Wd = delta_o @ W.T                               # [B,2]
u = ((p * Wd) - p * (p * Wd).sum(axis=1, keepdims=True)) @ W / B
sigma_hat = float((delta_o * u).sum())

# analytic GN quadratic form
sigma_analytic = 0.0
for i in range(B):
    S = np.diag(p[i]) - np.outer(p[i], p[i])
    sigma_analytic += float(Wd[i] @ S @ Wd[i]) / B
assert abs(sigma_hat - sigma_analytic) < 1e-10, (sigma_hat, sigma_analytic)
assert sigma_hat >= 0, sigma_hat

# finite-difference second derivative of g along delta_o
eps = 1e-4
lp, _ = ce_loss(h + eps * delta_o)
lm, _ = ce_loss(h - eps * delta_o)
fd = (lp - 2 * loss + lm) / eps**2
assert abs(fd - sigma_hat) / sigma_hat < 1e-3, (fd, sigma_hat)

# EMA + update math
sigma = 1.0
for s_hat in [10.0, 20.0, 5.0]:
    sigma = 0.1 * sigma + 0.9 * s_hat
assert abs(sigma - (0.1 * (0.1 * (0.1 * 1 + 9) + 18) + 4.5)) < 1e-12

theta = rng.normal(0, 0.01, size=1000)
z = rng.normal(0, 1, size=1000)
mu, eta, l, l_plus = 1e-2, 1e-2, 0.69, 0.65
upd = theta - (eta / sigma) * ((l_plus - l) / mu) * z
assert np.allclose(upd - theta, -(eta / sigma) * (-4.0) * z)
mezo = theta - eta * ((l_plus - l) / mu) * z   # sigma=1 special case
assert np.allclose(mezo - theta, (upd - theta) * sigma)

print(f"MOCK_OK sigma_hat={sigma_hat:.6f} analytic={sigma_analytic:.6f} "
      f"fd={fd:.6f} sigma_ema={sigma:.4f}")
