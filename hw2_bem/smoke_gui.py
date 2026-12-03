# -*- coding: utf-8 -*-
"""Безоконная проверка GUI-логики: 4 задачи через gui.compute() + наличие tkinter."""
import importlib
import numpy as np

from mkb import gui

base = dict(P=1e6, mu=80e9, nu=0.3, R=0.05, R1=0.05, R2=0.05,
            mu2=90e9, nu2=0.28, b=5e-4, q=0.0, N=200)

cases = ["Цилиндр – полуплоскость", "Два цилиндра", "Цилиндр + x^4",
         "Плоский штамп"]
for c in cases:
    out = gui.compute(c, **base)
    r = out["res"]
    print("%-24s a=%.4e (эталон %.4e)  p(0)=%.4e (%.4e)  it=%d  res=%.1e"
          % (c, r.a, out["a_ref"], r.p_center, out["p0_ref"],
             r.n_iter, r.residual))
    assert np.isfinite(r.p).all(), "NaN в давлении"
    assert r.residual < 1e-6, "не выполнено равновесие"
    assert (r.p >= -1e-9 * r.p.max()).all(), "есть отрицательное давление"
    assert (r.gap >= -1e-9 * max(np.ptp(r.gap), 1e-30)).all(), "есть проникание"

try:
    import tkinter  # noqa: F401
    print("tkinter: доступен, версия", tkinter.TkVersion)
except Exception as err:            # pragma: no cover
    print("tkinter: НЕДОСТУПЕН ->", err)

try:
    importlib.import_module("mkb.gui")
    print("импорт mkb.gui: ок")
except Exception as err:            # pragma: no cover
    print("импорт mkb.gui: ошибка ->", err)

print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
