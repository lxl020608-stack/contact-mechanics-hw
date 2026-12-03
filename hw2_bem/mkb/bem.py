# -*- coding: utf-8 -*-
"""
Метод граничных элементов для плоских контактных задач (плоская деформация).

Постановка — по пособию (2.1.34)/(2.1.35):
    w(x) = -c ∫ p(ξ) ln|x-ξ| dξ + w0,      c = (1-ν)/(π μ)
Условия контакта (Синьорини):
    w(x) + h = f(x),  p(x) ≥ 0   внутри области контакта,
    w(x) + h > f(x),  p(x) = 0   вне её,
    ∫ p dx = P.

Дискретизация: N постоянных элементов на отрезке [-L, L], коллокация
в серединах элементов. Матрица влияния вычисляется аналитически:
    ∫_{a}^{b} ln|x-ξ| dξ = F(b-x) - F(a-x),   F(s) = s(ln|s| - 1).
Неизвестные: давления p_j и осадка h; решение — активным множеством.
"""
import numpy as np


# ----------------------------------------------------------------------
def _F(s):
    """Первообразная ln|s|."""
    return s * (np.log(np.abs(s) + 1e-300) - 1.0)


def influence_matrix(xc, edges, nu, mu):
    """K[i, j] = c ∫_{elem j} ln|x_i - ξ| dξ  (c = (1-ν)/(πμ))."""
    c = (1.0 - nu) / (np.pi * mu)
    a, b = edges[:-1], edges[1:]
    X = xc[:, None]
    return c * (_F(b[None, :] - X) - _F(a[None, :] - X))


def make_mesh(L, N, grading=1.0):
    """Сетка на [-L, L]. grading>1 сгущает элементы к центру."""
    if grading == 1.0:
        return np.linspace(-L, L, N + 1)
    # отображение равномерной сетки: x = L * sign(u)|u|^grading,  u ∈ [-1,1]
    u = np.linspace(-1.0, 1.0, N + 1)
    return L * np.sign(u) * np.abs(u) ** grading


# ----------------------------------------------------------------------
class ContactResult(object):
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __repr__(self):
        return ("ContactResult(a=%.4e м, p0=%.4e Па, P=%.4e Н/м, "
                "итераций=%d, невязка=%.2e)" %
                (self.a, self.p0, self.P, self.n_iter, self.residual))


# ----------------------------------------------------------------------
def solve_contact(profile, P, mu, nu, L, N=200, grading=1.0,
                  tol=1e-10, max_iter=400, verbose=False):
    """
    profile : объект с методом f(x) — зазор (профиль штампа), м; f(0)=0
    P       : сила на единицу длины, Н/м
    mu, nu  : параметры упругого полупространства
    L, N    : половина длины расчётного отрезка и число элементов
    """
    edges = make_mesh(L, N, grading)
    xc = 0.5 * (edges[:-1] + edges[1:])
    width = np.diff(edges)
    f = profile.f(xc)
    K = influence_matrix(xc, edges, nu, mu)

    active = np.ones(N, dtype=bool)
    p = np.zeros(N)
    alpha = 0.0
    n_iter = 0
    seen = set()
    for n_iter in range(1, max_iter + 1):
        idx = np.flatnonzero(active)
        n = idx.size
        # u3(x) = (K p)(x),  K<0  (поверхность опускается)
        # условие контакта:  (K p) + h = f  ->  K p + h*1 = f
        A = np.zeros((n + 1, n + 1))
        A[:n, :n] = K[np.ix_(idx, idx)]
        A[:n, n] = 1.0
        A[n, :n] = width[idx]                 # ∫p dx = P
        rhs = np.concatenate([f[idx], [P]])
        sol = np.linalg.solve(A, rhs)
        p_new = np.zeros(N)
        p_new[idx] = sol[:n]
        alpha = sol[n]

        w = K[:, idx] @ sol[:n] + alpha       # перемещение поверхности
        gap = f - w                           # >0 зазор, <0 проникание
        p_scale = max(p_new.max(), P / max(L, 1e-30))
        gap_scale = max(np.ptp(f), np.abs(alpha), 1e-30)

        neg = p_new < -tol * p_scale          # 1) снять все «растянутые» элементы
        pen = (~active) & (gap < -tol * gap_scale)   # 2) вернуть все проникающие
        p = p_new
        key = active.tobytes()
        if not neg.any() and not pen.any():
            break
        if key in seen:                        # защита от зацикливания
            break
        seen.add(key)
        active[neg] = False
        active[pen] = True

    w = K @ p + alpha
    gap = f - w
    res = abs((width * p).sum() - P) / P
    in_contact = p > tol * max(p.max(), 1e-30)
    if in_contact.any():
        # граница контакта — линейная интерполяция давления до нуля
        k = np.flatnonzero(in_contact)[-1]
        if k + 1 < N:
            frac = p[k] / (p[k] - p[k + 1])
        else:
            frac = 1.0
        a = xc[k] + frac * width[k]
    else:
        a = 0.0
    p0 = p.max()
    # давление в центре (для сингулярных краёв, например плоского штампа)
    k0 = int(np.argmin(np.abs(xc)))
    p_center = p[k0]
    if verbose:
        print("  итераций: %d, элементов в контакте: %d, невязка по силе: %.2e"
              % (n_iter, in_contact.sum(), res))
    return ContactResult(x=xc, p=p, edges=edges, alpha=alpha, gap=gap,
                         a=a, p0=p0, p_center=p_center, P=P, n_iter=n_iter,
                         residual=res, n_contact=int(in_contact.sum()),
                         mu=mu, nu=nu)


def two_body(mu1, nu1, mu2, nu2):
    """Эквивалентная податливость двух тел: возвращает (mu_eq, nu_eq) так,
    чтобы c_eq = (1-ν)/(πμ) совпадало с (1-ν₁)/(πμ₁)+(1-ν₂)/(πμ₂)."""
    c_eq = (1.0 - nu1) / mu1 + (1.0 - nu2) / mu2
    return 1.0 / (np.pi * c_eq), 0.0      # c_eq = ((1-0)/(π μ_eq))
