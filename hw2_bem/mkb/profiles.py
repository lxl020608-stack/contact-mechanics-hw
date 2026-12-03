# -*- coding: utf-8 -*-
"""Профили подошвы штампа f(x) (зазор, м), f(0) = 0, внедрение вниз."""
import numpy as np


class Profile(object):
    name = "profile"

    def f(self, x):
        raise NotImplementedError

    def __repr__(self):
        return "%s(%s)" % (type(self).__name__, self.name)


class Cylinder(Profile):
    """Круговой цилиндр, параболическое приближение f = x²/(2R)."""

    def __init__(self, R):
        self.R = float(R)
        self.name = "R=%.4g м" % R

    def f(self, x):
        return x ** 2 / (2.0 * self.R)


class CylinderQuartic(Profile):
    """Цилиндр + член четвёртого порядка: f = x²/(2R) + q x⁴."""

    def __init__(self, R, q=0.0):
        self.R, self.q = float(R), float(q)
        self.name = "R=%.4g м, q=%.3g 1/м³" % (R, q)

    def f(self, x):
        return x ** 2 / (2.0 * self.R) + self.q * x ** 4


class FlatPunch(Profile):
    """Прямоугольный штамп полуширины b: f = 0 при |x| ≤ b, вне — жёсткая стенка."""

    def __init__(self, b, wall=1.0):
        self.b = float(b)
        self.wall = float(wall)          # «бесконечная» высота за кромкой
        self.name = "b=%.4g м" % b

    def f(self, x):
        return np.where(np.abs(x) <= self.b, 0.0, self.wall)


class TwoCylinders(Profile):
    """Два цилиндра: эквивалентный профиль f = x²/(2R12), 1/R12 = 1/R1 + 1/R2."""

    def __init__(self, R1, R2):
        self.R1, self.R2 = float(R1), float(R2)
        self.R12 = np.inf if np.isinf(R2) else 1.0 / (1.0 / R1 + 1.0 / R2)
        self.name = "R1=%.4g, R2=%s м" % (R1, "∞" if np.isinf(R2) else "%.4g" % R2)

    def f(self, x):
        if np.isinf(self.R12):
            return np.zeros_like(np.asarray(x, dtype=float))
        return x ** 2 / (2.0 * self.R12)


def build(kind, **kw):
    """Фабрика профилей для GUI/CLI."""
    kind = kind.lower()
    if kind in ("cylinder", "цилиндр"):
        return Cylinder(kw.get("R", 0.05))
    if kind in ("quartic", "цилиндр+x4"):
        return CylinderQuartic(kw.get("R", 0.05), kw.get("q", 0.0))
    if kind in ("flat", "плоский"):
        return FlatPunch(kw.get("b", 5e-4))
    if kind in ("two", "два"):
        return TwoCylinders(kw.get("R1", 0.05), kw.get("R2", 0.05))
    raise ValueError("неизвестный тип профиля: %s" % kind)
