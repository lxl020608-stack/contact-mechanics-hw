# -*- coding: utf-8 -*-
"""Аналитические решения — эталон для проверки МГЭ.
(3.2.14), (3.2.17) — цилиндр/полуплоскость; (3.3.11), (3.3.12) — два тела;
(3.1.21) — плоский штамп при заданной полуширине b.
"""
import numpy as np


def hertz_cylinder(P, R, mu, nu):
    """(3.2.17) a и p(0)=2P/(πa)."""
    a = np.sqrt(2.0 * P * (1.0 - nu) * R / (np.pi * mu))
    return a, 2.0 * P / (np.pi * a)


def p_hertz(x, a, p0):
    """(3.2.14): полуэллипс."""
    x = np.asarray(x, dtype=float)
    return p0 * np.sqrt(np.clip(1.0 - (x / a) ** 2, 0.0, None))


def two_bodies(P, R1, R2, mu1, nu1, mu2, nu2):
    """(3.3.5), (3.3.12), (3.3.11)."""
    gamma = (1.0 - nu1) / mu1 + (1.0 - nu2) / mu2
    R12 = R1 if np.isinf(R2) else 1.0 / (1.0 / R1 + 1.0 / R2)
    a = np.sqrt(2.0 * gamma * R12 * P / np.pi)
    p0 = 2.0 * P / (np.pi * a)
    return dict(a=a, p0=p0, gamma=gamma, R12=R12)


def p_flat(x, b, P):
    """(3.1.21): p = P/(π sqrt(b²-x²))."""
    x = np.asarray(x, dtype=float)
    return P / (np.pi * np.sqrt(np.clip(b * b - x * x, 1e-300, None)))


def compare_pressure(x, p_bem, p_ref):
    """Относительная ошибка по L2 и по максимуму (в зоне, где p_ref > 0.02 max)."""
    m = p_ref > 0.02 * p_ref.max()
    l2 = np.linalg.norm(p_bem[m] - p_ref[m]) / np.linalg.norm(p_ref[m])
    linf = np.max(np.abs(p_bem[m] - p_ref[m])) / p_ref.max()
    return l2, linf
