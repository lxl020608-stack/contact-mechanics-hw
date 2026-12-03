# -*- coding: utf-8 -*-
"""Проверка МГЭ против аналитики: таблица сходимости + графики."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mkb import bem, analytic
from mkb.profiles import Cylinder, FlatPunch, TwoCylinders

mu, nu, R, P = 80e9, 0.3, 0.05, 1e6

# ----------------------------------------------------------------------
print("=" * 78)
print("ТЕСТ 1: цилиндр – полуплоскость (L = 5.13 a, чтобы не было выравнивания сетки)")
a_ref, p0_ref = analytic.hertz_cylinder(P, R, mu, nu)
print("аналитика (3.2.17): a = %.6e м, p0 = %.6e Па" % (a_ref, p0_ref))
print("%5s %13s %8s %6s %13s %8s %7s %5s" %
      ("N", "a_МГЭ", "δa,%", "n_c", "p0_МГЭ", "δp0,%", "L2,%", "it"))
prof = Cylinder(R)
rows = []
for N in (50, 100, 200, 400, 800):
    L = 5.13 * a_ref
    r = bem.solve_contact(prof, P, mu, nu, L=L, N=N)
    l2, _ = analytic.compare_pressure(
        r.x, r.p, analytic.p_hertz(r.x, a_ref, p0_ref))
    rows.append((N, r, l2))
    print("%5d %13.6e %8.2f %6d %13.6e %8.2f %7.2f %5d" %
          (N, r.a, 100 * (r.a - a_ref) / a_ref, r.n_contact,
           r.p0, 100 * (r.p0 - p0_ref) / p0_ref, 100 * l2, r.n_iter))

# ----------------------------------------------------------------------
print("=" * 78)
print("ТЕСТ 2: два цилиндра R1=0.05, R2=0.05; μ2=90 ГПа, ν2=0.28")
d = analytic.two_bodies(P, 0.05, 0.05, mu, nu, 90e9, 0.28)
mu_eq = 1.0 / d["gamma"]                 # c = (1-0)/(π μ_eq) = γ/π  — как в (3.3.6)
r2 = bem.solve_contact(TwoCylinders(0.05, 0.05), P, mu_eq, 0.0,
                       L=5.13 * d["a"], N=400)
print("  аналитика (3.3.12): a = %.6e м, p0 = %.6e Па" % (d["a"], d["p0"]))
print("  МГЭ:                 a = %.6e м, p0 = %.6e Па  (δa = %+.2f %%)"
      % (r2.a, r2.p0, 100 * (r2.a - d["a"]) / d["a"]))

# ----------------------------------------------------------------------
print("=" * 78)
print("ТЕСТ 3: плоский штамп b = 5e-4 м — сравнение с (3.1.21)")
b = 5e-4
r3 = bem.solve_contact(FlatPunch(b), P, mu, nu, L=3.0 * b, N=400)
m = np.abs(r3.x) < 0.95 * b
ref = analytic.p_flat(r3.x, b, P)
print("  МГЭ:      a = %.4e м (задано b = %.4e), p(0) = %.4e Па"
      % (r3.a, b, r3.p[np.argmin(np.abs(r3.x))]))
print("  (3.1.21): p(0) = P/(πb) = %.4e Па" % (P / (np.pi * b)))
print("  средняя относительная ошибка давления: %.1f %%"
      % (100 * np.mean(np.abs(r3.p[m] - ref[m])) / ref[m].max()))
print("  (у края давление сингулярно: 1/√(b²-x²), постоянные элементы его сглаживают)")

# ----------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

N = 400
r = bem.solve_contact(prof, P, mu, nu, L=5.13 * a_ref, N=N)
ax[0].plot(r.x * 1e3, r.p / 1e9, "o", ms=2.5, label="МГЭ, N=%d" % N)
ax[0].plot(r.x * 1e3, analytic.p_hertz(r.x, a_ref, p0_ref) / 1e9, "k--",
           lw=1.2, label="Hertz (3.2.14)")
ax[0].set_xlabel("$x$, мм"); ax[0].set_ylabel("$p$, ГПа")
ax[0].set_title("Цилиндр – полуплоскость"); ax[0].legend(fontsize=8)
ax[0].grid(True)

Ns = np.array([r[0] for r in rows], dtype=float)
da = np.array([abs(r[1].a - a_ref) / a_ref for r in rows])
dp = np.array([abs(r[1].p0 - p0_ref) / p0_ref for r in rows])
ax[1].loglog(Ns, da, "s-", label="$|\\delta a|/a$")
ax[1].loglog(Ns, dp, "o-", label="$|\\delta p_0|/p_0$")
ax[1].set_xlabel("$N$"); ax[1].set_ylabel("относительная ошибка")
ax[1].set_title("Сходимость МГЭ"); ax[1].grid(True, which="both")
ax[1].legend(fontsize=8)

ax[2].plot(r3.x * 1e3, r3.p / 1e9, "o", ms=2.5, label="МГЭ")
ax[2].plot(r3.x * 1e3, ref / 1e9, "k--", lw=1.2, label="(3.1.21)")
ax[2].set_xlim(-1.2 * b * 1e3, 1.2 * b * 1e3); ax[2].set_ylim(0, 1.6)
ax[2].set_xlabel("$x$, мм"); ax[2].set_ylabel("$p$, ГПа")
ax[2].set_title("Плоский штамп"); ax[2].legend(fontsize=8); ax[2].grid(True)

fig.tight_layout()
fig.savefig("bem_validation.png", dpi=150)
print("рисунок: bem_validation.png")
