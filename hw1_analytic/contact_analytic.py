# -*- coding: utf-8 -*-
"""
МКВ — ДЗ 12.11.2026, исправленная версия.
Пособие: Земсков А.В., Тарлаковский Д.В., Федотенков Г.В. «Основы МКВ», 2021.

  (3.1.20) — давление при заданной области контакта [-a, a];
  (3.1.25) — разложение профиля в ряд Маклорена;
  (3.2.10), (3.2.12) — неизвестная область контакта (одно тело);
  (3.3.7),  (3.3.8)  — контакт двух деформируемых тел.

Соглашение: f(0) = 0; для цилиндра f(x) = -x^2/(2R)  =>  f'(t) = -t/R.
mu_star = 2*mu/(1-nu) — комбинация, входящая в (3.1.20)/(3.2.10).
"""
import numpy as np
from math import comb, gamma as Gamma
import sympy as sp
from scipy import integrate
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Требуемая в ДЗ формулировка (п.1):
ANALYTIC_FAIL = ("Не возможно вычислить интеграл аналитически! Попробуйте другой способ "
                 "(разложение в ряд Тейлора или численное вычисление интеграла)")


# ============ п.1 ДЗ: попытка аналитического интегрирования (3.1.20) ============
def try_analytic(f_sym, a, x=None):
    """Пытается взять интеграл из (3.1.20) в замкнутом виде (sympy).
    Возвращает выражение или None; при неудаче печатает требуемое сообщение."""
    x = x if x is not None else sp.Symbol("x", real=True)
    t = sp.Symbol("t", real=True)
    try:
        I = sp.integrate(sp.diff(f_sym, x) * sp.sqrt(a ** 2 - t ** 2) / (t - x),
                         (t, -a, a))
        if I.has(sp.Integral):                      # sympy вернул «невычисленный» интеграл
            raise RuntimeError("не берётся в замкнутом виде")
        return sp.simplify(I)
    except Exception as err:
        print(ANALYTIC_FAIL)
        print("  (причина: %s)" % err)
        return None

# ============================== параметры ==============================
mu, nu = 80e9, 0.3
mu_star = 2.0 * mu / (1.0 - nu)          # mu* = 2mu/(1-nu)
R, P = 0.05, 1e6                          # м, Н/м (плоская задача!)

mu2, nu2 = 90e9, 0.28
gamma12 = (1.0 - nu) / mu + (1.0 - nu2) / mu2        # (3.3.5)


# ===================== (3.1.25)+(3.1.20): аналитика =====================
def _c_m(m):
    """sqrt(1-u) = 1 - sum_{m>=1} c_m u^m,  c_m = C(2m,m)/(4^m (2m-1))."""
    return comb(2 * m, m) / (4 ** m * (2 * m - 1))


def _B_j(j):
    """B_j = ∫_0^{pi/2} sin^{2j}(th) cos^2(th) dth."""
    return 0.5 * Gamma(j + 0.5) * Gamma(1.5) / Gamma(j + 2.0)


def _M(m, x, a):
    """M_m = ∫_0^a t^{2m} sqrt(a^2-t^2)/(t^2-x^2) dt,  M_0 = -pi/2 (см. (3.1.19))."""
    val = -np.pi / 2 * x ** (2 * m)                 # вклад M_0
    for j in range(m):                             # P_j = a^{2j+2} B_j
        val += x ** (2 * (m - 1 - j)) * a ** (2 * j + 2) * _B_j(j)
    return val


def A_coef(m, R_=R):
    """f(x) = -sum_m A_m x^{2m} для f = sqrt(R^2-x^2) - R."""
    return _c_m(m) / R_ ** (2 * m - 1)


def taylor_fprime(n, R_=R):
    """f'(t) для частичной суммы (3.1.25), удерживающей n членов x^2..x^{2n}."""
    def fp(t):
        return -sum(2 * m * A_coef(m, R_) * t ** (2 * m - 1) for m in range(1, n + 1))
    return fp


def p_series(x, a, n_terms, P_=P, R_=R):
    """p(x) по (3.1.20), профиль — частичная сумма (3.1.25) из n_terms членов."""
    s = 0.0
    for m in range(1, n_terms + 1):
        s += (2 * m) * A_coef(m, R_) * _M(m, x, a)
    return (P_ + mu_star * s) / (np.pi * np.sqrt(a * a - x * x))


def p_numeric(x, a, fprime, P_=P):
    """То же (3.1.20), но интеграл I1 берётся численно (scipy.quad).
    Простой полюс t=x выделяется симметрично: вклад окрестности в гл. значение = 0."""
    X = abs(x)                                   # ядро чётно по t: (3.1.20) содержит ∫_0^a
    g = lambda t: t * fprime(t) * np.sqrt(a * a - t * t) / (t * t - X * X)
    if X < 1e-12 * a:
        val, _ = integrate.quad(g, 0.0, a, limit=400)
    else:
        eps = 1e-7 * a
        v1, _ = integrate.quad(g, 0.0, X - eps, limit=400)
        v2, _ = integrate.quad(g, X + eps, a, limit=400)
        val = v1 + v2
    return (P_ - mu_star * val) / (np.pi * np.sqrt(a * a - x * x))


# ================= (3.2.12)+(3.2.10) / (3.3.8)+(3.3.7) =================
def _eq_a(a, fp, P_, coef2):
    """(3.2.12): P = -coef2 ∫_0^a t f'(t)/sqrt(a^2-t^2) dt;  t=a sin(th) => ∫_0^{pi/2} a sin(th) f'(a sin th) dth."""
    g = lambda th: a * np.sin(th) * fp(a * np.sin(th))
    val, _ = integrate.quad(g, 0.0, np.pi / 2, limit=200)
    return -coef2 * val - P_


def solve_a(fp, coef2, P_=P, a_ref=R):
    return brentq(_eq_a, 1e-12 * a_ref, 200.0 * a_ref, args=(fp, P_, coef2),
                  xtol=1e-20, rtol=1e-15, maxiter=300)


def p_free(x, a, fp, coef2):
    """(3.2.10)/(3.3.7):  p = -(coef2/pi) sqrt(a^2-x^2) ∫_0^a t f'/((t^2-x^2) sqrt(a^2-t^2)) dt.
    t = a sin(th), x = a sin(phi)  =>  интеграл = (1/a^2) PV ∫_0^{pi/2} W(th)/(th-phi) dth."""
    phi = float(np.clip(np.arcsin(np.clip(x / a, -1.0, 1.0)), 1e-9, np.pi / 2 - 1e-9))

    def W(th):
        s = np.sin(th)
        ratio = 1.0 / np.cos(phi) if abs(th - phi) < 1e-10 else (th - phi) / (s - np.sin(phi))
        return a * s * fp(a * s) * ratio / (s + np.sin(phi))

    val, _ = integrate.quad(W, 0.0, np.pi / 2, weight="cauchy", wvar=phi, limit=400)
    return -(coef2 / np.pi) * np.sqrt(a * a - x * x) * val / a ** 2


# ============================== Задание 1 ==============================
def task1(a=0.002, P_=P, R_=R, n_list=(1, 2, 3)):
    print("=" * 68)
    print("ЗАДАНИЕ 1: заданная область контакта, a = %.4g м" % a)

    # --- п.1 ДЗ: сначала пробуем взять интеграл (3.1.20) аналитически ---
    f_sym = sp.sqrt(R_ ** 2 - sp.Symbol("x", real=True) ** 2) - R_
    I_an = try_analytic(f_sym, a)
    if I_an is not None:
        print("  аналитически получен интеграл I1(x) = %s" % I_an)

    x = np.linspace(-a, a, 1201)
    x = x[np.abs(x) < a * (1 - 1e-9)]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for n in n_list:
        p = np.array([p_series(xi, a, n, P_, R_) for xi in x])
        # ∫p dx = (1/pi)∫_{-pi/2}^{pi/2}[P + mu* sum...] dpsi  (замена x = a sin psi убирает 1/sqrt)
        f = lambda psi: p_series(a * np.sin(psi), a, n, P_, R_) * a * np.cos(psi)
        tot, _ = integrate.quad(f, -np.pi / 2 + 1e-12, np.pi / 2 - 1e-12, limit=800)
        print("  членов (3.1.25): %d   p(0) = %.4e Па   ∫p dx = %.6e (P = %.1e)"
              % (n, p[len(p) // 2], tot, P_))
        ax.plot(x * 1e3, p, label="%d член(ов): x^2..x^%d" % (n, 2 * n))
        if p.min() < 0:
            print("  ! при a = %.3g м часть p(x) < 0: заданная область не соответствует P" % a)

    # численная проверка (3.1.20): тот же параболический профиль, интеграл через scipy.quad
    fp_parab = lambda t: -t / R_
    xs = np.array([-0.75, -0.4, 0.0, 0.4, 0.75]) * a
    pn = np.array([p_numeric(xi, a, fp_parab, P_) for xi in xs])
    pa = np.array([p_series(xi, a, 1, P_, R_) for xi in xs])
    print("  контроль: quad vs (3.1.26), max|Δp|/max|p| = %.1e" % (np.max(np.abs(pn - pa)) / np.max(np.abs(pa))))

    ax.set_xlabel("$x$, мм"); ax.set_ylabel("$p$, Па")
    ax.set_title("Задание 1: (3.1.20) и сходимость по числу членов (3.1.25)")
    ax.grid(True); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("task1.png", dpi=150)
    return p


# ============================== Задание 2 ==============================
def task2(P_=P, R_=R):
    print("=" * 68)
    print("ЗАДАНИЕ 2: неизвестная область контакта, (3.2.12) -> (3.2.10)")
    fp = lambda t: -t / R_
    coef2 = 2.0 * mu / (1.0 - nu)
    a = solve_a(fp, coef2, P_, R_)
    a_ex = np.sqrt(2.0 * P_ * (1.0 - nu) * R_ / (np.pi * mu))          # (3.2.17)
    x = np.linspace(-a, a, 601)
    p = np.array([p_free(xi, a, fp, coef2) for xi in x])
    tot, _ = integrate.quad(lambda xi: p_free(xi, a, fp, coef2), -a, a, limit=400)
    print("  a     = %.6e м   [(3.2.17) %.6e м]" % (a, a_ex))
    print("  p(0)  = %.4e Па  [2P/(πa) = %.4e Па]" % (p[len(p) // 2], 2 * P_ / (np.pi * a)))
    print("  p(±a) = %.2e Па  [0]" % p[0])
    print("  ∫p dx = %.6e     [%.1e]" % (tot, P_))
    plt.figure(figsize=(7.5, 4.8))
    plt.plot(x * 1e3, p, label="(3.2.10)")
    plt.xlabel("$x$, мм"); plt.ylabel("$p$, Па")
    plt.title("Задание 2: a = %.4e м" % a)
    plt.grid(True); plt.legend(); plt.tight_layout(); plt.savefig("task2.png", dpi=150)

    # --- п.2 ДЗ: «далее то же, что и в п.1» — сходимость по числу членов (3.1.25) ---
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(x * 1e3, p, "k--", lw=1.0, label="точный профиль")
    for n in (1, 2, 3):
        fpn = taylor_fprime(n, R_)
        pn = np.array([p_free(xi, a, fpn, coef2) for xi in x])
        ax.plot(x * 1e3, pn, label="%d член(ов) (3.1.25)" % n)
    ax.set_xlabel("$x$, мм"); ax.set_ylabel("$p$, Па")
    ax.set_title("Задание 2: сходимость по числу членов ряда")
    ax.grid(True); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig("task2_series.png", dpi=150)
    return a


# ============================== Задание 3 ==============================
def task3(R1_=0.05, R2_=0.05, P_=P, tag=""):
    print("=" * 68)
    print("ЗАДАНИЕ 3: два тела, R1 = %.4g м, R2 = %s м %s"
          % (R1_, "inf" if np.isinf(R2_) else "%.4g" % R2_, tag))
    R12_ = R1_ if np.isinf(R2_) else 1.0 / (1.0 / R1_ + 1.0 / R2_)      # (3.3.10)
    fp = lambda t: -t / R12_
    coef2 = 2.0 / gamma12                                               # 2/gamma, (3.3.7)
    a = solve_a(fp, coef2, P_, R12_)
    a_ex = np.sqrt(2.0 * gamma12 * R12_ * P_ / np.pi)                   # (3.3.12)
    x = np.linspace(-a, a, 601)
    p = np.array([p_free(xi, a, fp, coef2) for xi in x])
    print("  R12 = %.4g м;  a = %.6e м  [(3.3.12) %.6e м]" % (R12_, a, a_ex))
    print("  p(0) = %.4e Па;  p(±a) = %.2e Па" % (p[len(p) // 2], p[0]))

    # «на выходе строится распределение контактного давления» (п.3 ДЗ)
    plt.figure(figsize=(7.5, 4.8))
    plt.plot(x * 1e3, p)
    plt.xlabel("$x$, мм"); plt.ylabel("$p$, Па")
    plt.title("Задание 3: R1 = %.4g м, R2 = %s м, a = %.3e м"
              % (R1_, "inf" if np.isinf(R2_) else "%.4g" % R2_, a))
    plt.grid(True); plt.tight_layout()
    plt.savefig("task3_R%g_%s.png" % (R1_, "inf" if np.isinf(R2_) else "%g" % R2_), dpi=150)
    return a, p


if __name__ == "__main__":
    task1()
    task2()
    task3(0.05, 0.05, tag="(одинаковые цилиндры)")
    task3(0.04, 0.07, tag="(разные радиусы)")
    task3(0.05, np.inf, tag="(цилиндр + плоский штамп)")
