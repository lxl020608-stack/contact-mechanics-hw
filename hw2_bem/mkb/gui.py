# -*- coding: utf-8 -*-
"""Графический интерфейс комплекса (tkinter).

Запуск:  python -m mkb.gui
Импорт модуля безопасен и без дисплея: tkinter/matplotlib подключаются
только внутри main().
"""
import numpy as np

from . import bem, analytic
from .profiles import Cylinder, CylinderQuartic, FlatPunch, TwoCylinders


# ----------------------------------------------------------------------
def compute(case, **kw):
    """Единая точка входа: МГЭ + аналитика. Возвращает словарь."""
    mu, nu, P, N = kw["mu"], kw["nu"], kw["P"], int(kw["N"])

    if case == "Цилиндр – полуплоскость":
        prof = Cylinder(kw["R"])
        a_ref, p0_ref = analytic.hertz_cylinder(P, kw["R"], mu, nu)
        p_ref = lambda x: analytic.p_hertz(x, a_ref, p0_ref)
        label = "(3.2.14) / (3.2.17)"

    elif case == "Два цилиндра":
        R1, R2 = kw["R1"], kw["R2"]
        prof = TwoCylinders(R1, R2)
        d = analytic.two_bodies(P, R1, R2, mu, nu, kw["mu2"], kw["nu2"])
        a_ref, p0_ref = d["a"], d["p0"]
        p_ref = lambda x: analytic.p_hertz(x, a_ref, p0_ref)
        # c = (1-ν1)/μ1 + (1-ν2)/μ2 = γ; в ядре одиночного тела c = (1-ν)/(πμ),
        # поэтому (1-0)/(π μ_eq) = γ/π  =>  μ_eq = 1/γ  (а не 1/(πγ))
        mu, nu = 1.0 / d["gamma"], 0.0
        label = "(3.3.11) / (3.3.12)"

    elif case == "Цилиндр + x^4":
        prof = CylinderQuartic(kw["R"], kw["q"])
        a_ref, p0_ref = analytic.hertz_cylinder(P, kw["R"], mu, nu)
        p_ref = lambda x: analytic.p_hertz(x, a_ref, p0_ref)
        label = "Hertz (эталон при q=0)"

    else:                                    # плоский штамп
        prof = FlatPunch(kw["b"])
        a_ref, p0_ref = kw["b"], P / (np.pi * kw["b"])
        p_ref = lambda x: analytic.p_flat(x, kw["b"], P)
        label = "(3.1.21)"

    L = kw.get("L", 4.0 * a_ref if a_ref > 0 else 1e-3)
    res = bem.solve_contact(prof, P, mu, nu, L=L, N=N,
                            grading=kw.get("grading", 1.0))
    return dict(res=res, a_ref=a_ref, p0_ref=p0_ref, p_ref=p_ref,
                label=label, case=case, L=L, N=N, prof=prof)


# ----------------------------------------------------------------------
def main():
    import tkinter as tk
    from tkinter import ttk, messagebox
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    cases = ["Цилиндр – полуплоскость", "Два цилиндра", "Цилиндр + x^4",
             "Плоский штамп"]

    root = tk.Tk()
    root.title("МКВ: плоские контактные задачи — МГЭ + аналитика")
    root.geometry("1180x720")

    panel = ttk.Frame(root, padding=8)
    panel.pack(side=tk.LEFT, fill=tk.Y)

    ttk.Label(panel, text="Задача:").grid(row=0, column=0, sticky="w")
    case_var = tk.StringVar(value=cases[0])
    ttk.Combobox(panel, textvariable=case_var, values=cases,
                 state="readonly", width=26).grid(row=0, column=1,
                                                  columnspan=2, pady=4)

    entries = {}

    def add_row(r, key, text, value):
        ttk.Label(panel, text=text).grid(row=r, column=0, sticky="w", pady=2)
        var = tk.StringVar(value=str(value))
        ttk.Entry(panel, textvariable=var, width=14).grid(row=r, column=1, pady=2)
        entries[key] = var

    add_row(1, "P", "Сила P, Н/м:", "1e6")
    add_row(2, "mu", "μ₁, Па:", "80e9")
    add_row(3, "nu", "ν₁:", "0.3")
    add_row(4, "R", "R, м:", "0.05")
    add_row(5, "R1", "R₁, м:", "0.05")
    add_row(6, "R2", "R₂, м:", "0.05")
    add_row(7, "mu2", "μ₂, Па:", "90e9")
    add_row(8, "nu2", "ν₂:", "0.28")
    add_row(9, "b", "b (полуширина), м:", "5e-4")
    add_row(10, "q", "q (x⁴), 1/м³:", "0")
    add_row(11, "N", "Элементов N:", "200")
    add_row(12, "L", "L (полуотрезок), м:", "авто")

    ttk.Separator(panel).grid(row=13, column=0, columnspan=2, sticky="ew", pady=8)

    fig = Figure(figsize=(7.2, 6.4), dpi=100)
    ax1 = fig.add_subplot(211)
    ax2 = fig.add_subplot(212)
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    state = {"last": None}

    def parse():
        kw = {}
        for key, var in entries.items():
            s = var.get().strip().replace(",", ".")
            if key == "L" and s.lower() in ("", "авто", "auto"):
                continue
            kw[key] = float(s)
        return kw

    def run():
        try:
            kw = parse()
            out = compute(case_var.get(), **kw)
        except Exception as err:
            messagebox.showerror("Ошибка", str(err))
            return
        res = out["res"]
        state["last"] = out

        x = res.x
        ax1.cla(); ax2.cla()
        ax1.plot(x * 1e3, res.p / 1e9, "o", ms=2.5, label="МГЭ (N=%d)" % out["N"])
        ax1.plot(x * 1e3, out["p_ref"](x) / 1e9, "k--", lw=1.2,
                 label="аналитика %s" % out["label"])
        ax1.set_xlabel("$x$, мм"); ax1.set_ylabel("$p$, ГПа")
        ax1.set_title(out["case"]); ax1.grid(True); ax1.legend(fontsize=8)

        ax2.plot(x * 1e3, res.gap * 1e6)
        ax2.axhline(0.0, color="k", lw=0.8)
        ax2.set_xlabel("$x$, мм"); ax2.set_ylabel("мкм")
        ax2.set_title("Зазор f - w - h (условия Синьорини)"); ax2.grid(True)
        canvas.draw()

        d_a = 100 * (res.a - out["a_ref"]) / out["a_ref"] if out["a_ref"] else 0.0
        d_p = 100 * (res.p_center - out["p0_ref"]) / out["p0_ref"] if out["p0_ref"] else 0.0
        log.delete("1.0", tk.END)
        log.insert(tk.END,
                   "задача: %s\n"
                   "a(МГЭ)  = %.4e м   a(анал.) = %.4e м   d = %+.2f %%\n"
                   "p(0) МГЭ= %.4e Па  p(0) анал.= %.4e Па  d = %+.2f %%\n"
                   "элементов в контакте: %d из %d\n"
                   "итераций активного множества: %d\n"
                   "невязка |int p dx - P|/P = %.2e\n"
                   "L = %.3e м, ширина элемента = %.3e м"
                   % (out["case"], res.a, out["a_ref"], d_a,
                      res.p_center, out["p0_ref"], d_p,
                      res.n_contact, out["N"], res.n_iter, res.residual,
                      out["L"], out["L"] / out["N"]))

    def save():
        if state["last"] is None:
            return
        fig.savefig("gui_result.png", dpi=150)
        log.insert(tk.END, "\nсохранено: gui_result.png")

    ttk.Button(panel, text="Рассчитать", command=run).grid(
        row=14, column=0, columnspan=2, sticky="ew", pady=4)
    ttk.Button(panel, text="Сохранить график", command=save).grid(
        row=15, column=0, columnspan=2, sticky="ew")

    log = tk.Text(panel, width=46, height=12, font=("Consolas", 9))
    log.grid(row=16, column=0, columnspan=3, pady=6, sticky="nsew")

    root.mainloop()


if __name__ == "__main__":
    main()
