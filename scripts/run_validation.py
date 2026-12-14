"""Обязательные проверки прямой модели Б2 и графики проверки."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

from vacflow.config import BASE
from vacflow.model import (conductances, eigenvalues, exact_solution, mean_free_path_bounds,
                           rk4, simulate, system_matrix)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3})


def simpson(y, h):
    n = len(y) - 1
    assert n % 2 == 0
    return h / 3.0 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())


def main() -> None:
    cfg = BASE
    out: dict = {}
    p0 = np.array([cfg.p1_0, cfg.p2_0])
    out["constants"] = {
        "vbar": cfg.vbar(), "C_star": cfg.C_star, "t_star": cfg.t_star, "p_star": cfg.p_star,
    }

    # 1. Матрица и собственные значения базового случая
    B = system_matrix(cfg.A_star, cfg.A_star)
    l1, l2 = eigenvalues(B)
    out["base_matrix"] = B.tolist()
    out["base_eigen"] = {"lambda_slow": float(l1), "lambda_fast": float(l2),
                         "tau_slow": float(-1 / l1), "tau_fast": float(-1 / l2)}

    # 2. Сильвестр против expm на 50 контрольных сценариях
    rng = np.random.default_rng(1)
    A = rng.uniform(cfg.A_min, cfg.A_max, size=(50, 2))
    Bs = system_matrix(A[:, 0], A[:, 1])
    t = cfg.times
    ex = exact_solution(Bs, p0, t)
    ref = np.array([[expm(Bk * tk) @ p0 for tk in t] for Bk in Bs])
    rk = simulate(np.log(A / cfg.A_star), method="rk4", substeps=10)
    out["control_50"] = {
        "sylvester_vs_expm_max": float(np.abs(ex - ref).max()),
        "rk4_h2_vs_expm_max": float(np.abs(rk - ref).max()),
        "min_pressure_rk4": float(rk.min()),
    }

    # 3. Порядок сходимости RK4 (базовый и самый быстрый сценарии)
    conv = {}
    for name, (a12, ao) in {"base": (1e-8, 1e-8), "fastest": (3e-8, 3e-8)}.items():
        Bk = system_matrix(a12, ao)
        exact_end = expm(Bk * cfg.t_end) @ p0
        hs, errs = [], []
        for n in [25, 50, 100, 200, 400, 800, 1600, 3200]:
            _, path = rk4(Bk, p0, cfg.t_end, n)
            hs.append(cfg.t_end / n)
            errs.append(float(np.abs(path[-1] - exact_end).max()))
        hs, errs = np.array(hs), np.array(errs)
        good = errs > 1e-13
        slope = np.polyfit(np.log(hs[good][-5:]), np.log(errs[good][-5:]), 1)[0] if good.sum() >= 3 else np.nan
        conv[name] = {"h": hs.tolist(), "err": errs.tolist(), "order": float(slope),
                      "h_lambda_fast": float(-eigenvalues(Bk)[1] * hs[0])}
    out["rk4_convergence"] = conv

    # 4. Баланс частиц d/dt(V1 p1 + V2 p2) = -Co p2
    n_fine = 8000
    _, path = rk4(B, p0, cfg.t_end, n_fine)
    h = cfg.t_end / n_fine
    _, Co = conductances(cfg.A_star, cfg.A_star)
    total = cfg.V1 * path[:, 0] + cfg.V2 * path[:, 1]
    outflow = Co * simpson(path[:, 1], h)
    out["balance"] = {
        "total_change": float(total[-1] - total[0]),
        "minus_outflow": float(-outflow),
        "rel_error": float(abs(total[-1] - total[0] + outflow) / abs(outflow)),
    }

    # 5. Предельные случаи (проверочные, не точки датасета)
    C12, _ = conductances(cfg.A_star, 0.0)
    B0 = system_matrix(cfg.A_star, 0.0)
    _, path0 = rk4(B0, p0, cfg.t_end, 2000)
    tt = np.linspace(0, cfg.t_end, 2001)
    diff_exact = (p0[0] - p0[1]) * np.exp(-C12 * (1 / cfg.V1 + 1 / cfg.V2) * tt)
    tot0 = cfg.V1 * path0[:, 0] + cfg.V2 * path0[:, 1]
    _, Co1 = conductances(0.0, cfg.A_star)
    Bc = system_matrix(0.0, cfg.A_star)
    _, pathc = rk4(Bc, p0, cfg.t_end, 2000)
    p2_exact = p0[1] * np.exp(-Co1 * tt / cfg.V2)
    out["limits"] = {
        "Co0_diff_err": float(np.abs(path0[:, 0] - path0[:, 1] - diff_exact).max()),
        "Co0_total_drift": float(np.abs(tot0 - tot0[0]).max() / tot0[0]),
        "C12_0_p1_drift": float(np.abs(pathc[:, 0] - p0[0]).max()),
        "C12_0_p2_err": float(np.abs(pathc[:, 1] - p2_exact).max()),
        "Co0_rate": float(C12 * (1 / cfg.V1 + 1 / cfg.V2)),
    }

    # 6. Применимость эффузионного приближения
    out["knudsen"] = mean_free_path_bounds(cfg)
    (RESULTS / "validation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- графики
    rng = np.random.default_rng(7)
    clean = simulate(np.zeros(2))
    noisy = clean + cfg.sigma_rel * rng.standard_normal(clean.shape)
    tt_fine = np.linspace(0, cfg.t_end, 2001)
    fine = simulate(np.zeros(2), times=tt_fine)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(tt_fine, fine[:, 0], color="#0f766e", label="$p_1/p^*$")
    ax[0].plot(tt_fine, fine[:, 1], color="#d97706", label="$p_2/p^*$")
    ax[0].plot(cfg.times, noisy[:, 0], ".", ms=2.5, color="#0f766e", alpha=0.6)
    ax[0].plot(cfg.times, noisy[:, 1], ".", ms=2.5, color="#d97706", alpha=0.6)
    ax[0].set(xlabel="t, с", ylabel="p / p*", title="Базовый опыт: $A_{12}=A_o=10^{-8}$ м²")
    ax[0].legend()
    for name, a12, ao, ls in [("база", 1e-8, 1e-8, "-"), ("$A_{12}$=3e-8", 3e-8, 1e-8, "--"),
                              ("$A_o$=3e-8", 1e-8, 3e-8, ":")]:
        f = simulate(np.log([a12 / 1e-8, ao / 1e-8]), times=tt_fine)
        ax[1].plot(tt_fine, f[:, 0], ls, color="#0f766e")
        ax[1].plot(tt_fine, f[:, 1], ls, color="#d97706", label=name)
    ax[1].set(xlabel="t, с", title="Влияние каждой площади (бирюзовый p₁, оранжевый p₂)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "base_pressures.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.6))
    for name, style in [("base", "o-"), ("fastest", "s--")]:
        c = conv[name]
        ax.loglog(c["h"], c["err"], style, label=f"{name}: порядок {c['order']:.2f}")
    h_ref = np.array(conv["base"]["h"])
    ax.loglog(h_ref, conv["base"]["err"][3] * (h_ref / h_ref[3]) ** 4, "k:", label="$h^4$")
    ax.set(xlabel="шаг h, с", ylabel="макс. ошибка p(4000 с)/p*", title="Сходимость RK4 к exp(Bt)p₀")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "rk4_convergence.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.plot(tt, path0[:, 0], color="#0f766e", label="$C_o=0$: p₁")
    ax.plot(tt, path0[:, 1], color="#d97706", label="$C_o=0$: p₂")
    ax.plot(tt, pathc[:, 0], "--", color="#0f766e", label="$C_{12}=0$: p₁")
    ax.plot(tt, pathc[:, 1], "--", color="#d97706", label="$C_{12}=0$: p₂")
    ax.plot(tt[::100], p2_exact[::100], "k.", label="точное $p_2(0)e^{-C_o t/V_2}$")
    ax.set(xlabel="t, с", ylabel="p / p*", title="Предельные случаи")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "limits.png")
    plt.close(fig)

    print(json.dumps(out, indent=1, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"done in {time.time() - t0:.1f} s")
