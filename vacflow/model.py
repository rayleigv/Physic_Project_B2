"""Прямая модель: баланс частиц в двух сосудах с тонкими отверстиями.

В безразмерных переменных P = p / p*, s = t / t*:

    dP/ds = B P,   B = [[-c12, c12], [c12 v, -(c12 + co) v]],   v = V1 / V2,

где c12 = C12 / C* = (A12/A*) * (vbar/vbar0), co аналогично. В размерной форме
V1 p1' = -C12 (p1 - p2),  V2 p2' = C12 (p1 - p2) - Co p2.

Реализовано:
* матрица системы (размерная) для любого набора площадей и температуры;
* собственный RK4 с постоянным шагом (векторизован по сценариям);
* точное решение через формулу Сильвестра для матрицы 2x2
  exp(Bt) = [e^{l1 t}(B - l2 I) - e^{l2 t}(B - l1 I)] / (l1 - l2),
  которая допускает комплексные параметры (производные комплексным шагом).
"""

from __future__ import annotations

import numpy as np

from .config import BASE, VacuumConfig


def conductances(A12, Ao, cfg: VacuumConfig = BASE, T: float | None = None):
    """C = A vbar / 4 (м^3/с). A могут быть массивами и комплексными."""

    vbar = cfg.vbar(T)
    return np.asarray(A12) * vbar / 4.0, np.asarray(Ao) * vbar / 4.0


def system_matrix(A12, Ao, cfg: VacuumConfig = BASE, T: float | None = None) -> np.ndarray:
    """Матрица B размерности (..., 2, 2) системы p' = B p, 1/с."""

    C12, Co = conductances(A12, Ao, cfg, T)
    C12 = np.asarray(C12)
    Co = np.asarray(Co)
    B = np.empty(C12.shape + (2, 2), dtype=np.result_type(C12, Co, float))
    B[..., 0, 0] = -C12 / cfg.V1
    B[..., 0, 1] = C12 / cfg.V1
    B[..., 1, 0] = C12 / cfg.V2
    B[..., 1, 1] = -(C12 + Co) / cfg.V2
    return B


def eigenvalues(B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Собственные значения 2x2: l1 (медленная мода) > l2 (быстрая мода)."""

    a, b, c, d = B[..., 0, 0], B[..., 0, 1], B[..., 1, 0], B[..., 1, 1]
    tr = a + d
    disc = np.sqrt((a - d) ** 2 + 4.0 * b * c + 0j) if np.iscomplexobj(B) else np.sqrt((a - d) ** 2 + 4.0 * b * c)
    return 0.5 * (tr + disc), 0.5 * (tr - disc)


def exact_solution(B: np.ndarray, p0: np.ndarray, times: np.ndarray) -> np.ndarray:
    """p(t) = exp(Bt) p0 по формуле Сильвестра.

    B: (..., 2, 2), p0: (..., 2) или (2,), times: (n_t,). Возвращает (..., n_t, 2).
    """

    l1, l2 = eigenvalues(B)
    p0 = np.broadcast_to(np.asarray(p0), B.shape[:-1])
    Bp = np.einsum("...ij,...j->...i", B, p0)
    e1 = np.exp(l1[..., None] * times)  # (..., n_t)
    e2 = np.exp(l2[..., None] * times)
    # exp(Bt)p0 = [e1 (B p0 - l2 p0) - e2 (B p0 - l1 p0)] / (l1 - l2)
    u = Bp - l2[..., None] * p0
    w = Bp - l1[..., None] * p0
    denom = (l1 - l2)[..., None, None]
    return (e1[..., :, None] * u[..., None, :] - e2[..., :, None] * w[..., None, :]) / denom


def rk4(B: np.ndarray, p0: np.ndarray, t_end: float, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Классический RK4 с постоянным шагом для p' = B p.

    Возвращает (t, p) с p формы (..., n_steps + 1, 2).
    """

    h = t_end / n_steps
    p = np.array(np.broadcast_to(np.asarray(p0, dtype=float), B.shape[:-1]))
    out = np.empty(B.shape[:-2] + (n_steps + 1, 2))
    out[..., 0, :] = p

    def f(y):
        return np.einsum("...ij,...j->...i", B, y)

    for k in range(n_steps):
        k1 = f(p)
        k2 = f(p + 0.5 * h * k1)
        k3 = f(p + 0.5 * h * k2)
        k4 = f(p + h * k3)
        p = p + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        out[..., k + 1, :] = p
    return np.linspace(0.0, t_end, n_steps + 1), out


def rk4_on_grid(B, p0, times: np.ndarray, substeps: int = 10) -> np.ndarray:
    """RK4 на равномерной сетке наблюдений с substeps шагами между отсчётами."""

    n_intervals = len(times) - 1
    _, path = rk4(B, p0, float(times[-1]), n_intervals * substeps)
    return path[..., ::substeps, :]


def simulate(theta: np.ndarray, cfg: VacuumConfig = BASE, *, p0=None, times=None,
             T: float | None = None, method: str = "exact", substeps: int = 10) -> np.ndarray:
    """Безразмерные давления P = p/p* для theta = ln(A/A*) формы (..., 2).

    Возвращает (..., n_t, 2). method: "exact" (Сильвестр) или "rk4".
    """

    theta = np.asarray(theta)
    A12 = cfg.A_star * np.exp(theta[..., 0])
    Ao = cfg.A_star * np.exp(theta[..., 1])
    B = system_matrix(A12, Ao, cfg, T)
    p0 = np.array([cfg.p1_0, cfg.p2_0]) if p0 is None else np.asarray(p0, dtype=float)
    times = cfg.times if times is None else np.asarray(times)
    if method == "exact":
        out = exact_solution(B, p0, times)
    elif method == "rk4":
        out = rk4_on_grid(B, p0, times, substeps)
    else:
        raise ValueError("method must be exact or rk4")
    return out


def mean_free_path_bounds(cfg: VacuumConfig = BASE) -> dict:
    """Нижняя оценка длины свободного пробега и число Кнудсена отверстий.

    Из N1 + N2 <= N1(0) + N2(0) концентрация в каждом сосуде не превышает
    (N1(0) + N2(0)) / V_i.
    """

    n1_0 = cfg.n_star * cfg.p1_0
    n2_0 = cfg.n_star * cfg.p2_0
    N_total = n1_0 * cfg.V1 + n2_0 * cfg.V2
    n_max = {"V1": N_total / cfg.V1, "V2": N_total / cfg.V2}
    sigma = np.sqrt(2.0) * np.pi * cfg.d_eff**2
    lam_min = {k: 1.0 / (sigma * v) for k, v in n_max.items()}
    lam_initial = {"V1": 1.0 / (sigma * n1_0), "V2": 1.0 / (sigma * n2_0)}
    D_max = np.sqrt(4.0 * cfg.A_max / np.pi)
    D_min = np.sqrt(4.0 * cfg.A_min / np.pi)
    lam_worst = min(lam_min.values())
    return {
        "N_total": N_total,
        "n_max_V1": n_max["V1"],
        "n_max_V2": n_max["V2"],
        "lambda_min_V1": lam_min["V1"],
        "lambda_min_V2": lam_min["V2"],
        "lambda_initial_V1": lam_initial["V1"],
        "lambda_initial_V2": lam_initial["V2"],
        "D_min": D_min,
        "D_max": D_max,
        "Kn_min": lam_worst / D_max,
    }
