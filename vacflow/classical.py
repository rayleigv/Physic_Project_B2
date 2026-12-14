"""Классическая идентификация (A12, Ao): подгонка точной линейной модели.

Параметры theta = ln(A/A*) ищутся на замкнутом прямоугольнике
[ln 0.3, ln 3]^2 (границы включены). Остатки делятся на известное
стандартное отклонение шума. Минимизация — собственный метод
Левенберга — Марквардта с проекцией на прямоугольник и несколькими
стартами. Якобиан считается комплексным шагом (точно до округления).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import BASE, VacuumConfig
from .model import simulate

CHANNELS = {"both": (0, 1), "p1": (0,), "p2": (1,)}


@dataclass
class FitResult:
    theta: np.ndarray
    cost: float  # 0.5 * sum r^2
    n_iter: int
    covariance: np.ndarray
    minima: list = field(default_factory=list)  # различимые локальные минимумы (theta, cost)
    n_evals: int = 0


class Problem:
    """Невязка для одного опыта."""

    def __init__(self, data: np.ndarray, *, cfg: VacuumConfig = BASE, channels: str = "both",
                 sigma: float | None = None, times=None, p0=None, T: float | None = None,
                 n_points: int | None = None):
        self.cfg = cfg
        self.ch = list(CHANNELS[channels])
        self.times = cfg.times if times is None else np.asarray(times)
        if n_points is not None:
            self.times = self.times[:n_points]
            data = np.asarray(data)[:n_points]
        self.data = np.asarray(data)[:, self.ch]
        # при нулевом шуме используется заранее заданный масштаб 1e-3 p*
        self.scale = cfg.sigma_rel if not sigma else sigma
        self.p0 = p0
        self.T = T
        self.n_evals = 0

    def model(self, theta):
        self.n_evals += 1
        out = simulate(theta, self.cfg, p0=self.p0, times=self.times, T=self.T)
        return out[..., self.ch]

    def residual(self, theta) -> np.ndarray:
        return ((self.model(theta) - self.data) / self.scale).reshape(-1)

    def residual_and_jacobian(self, theta, h: float = 1e-20):
        theta = np.asarray(theta, dtype=float)
        stack = np.empty((3, 2), dtype=complex)
        stack[:] = theta
        stack[1, 0] += 1j * h
        stack[2, 1] += 1j * h
        values = self.model(stack)  # (3, n_t, n_ch)
        r = ((values[0].real - self.data) / self.scale).reshape(-1)
        J = np.stack([(values[1].imag / h).reshape(-1), (values[2].imag / h).reshape(-1)], axis=1)
        return r, J / self.scale


def levenberg_marquardt(problem: Problem, theta0, *, lo: float, hi: float,
                        max_iter: int = 100, tol: float = 1e-10):
    theta = np.clip(np.asarray(theta0, dtype=float), lo, hi)
    r, J = problem.residual_and_jacobian(theta)
    cost = 0.5 * float(r @ r)
    mu = 1e-3
    it = 0
    for it in range(1, max_iter + 1):
        g = J.T @ r
        H = J.T @ J
        improved = False
        for _ in range(30):
            A = H + mu * np.diag(np.diag(H) + 1e-12)
            step = -np.linalg.solve(A, g)
            candidate = np.clip(theta + step, lo, hi)
            r_new = problem.residual(candidate)
            cost_new = 0.5 * float(r_new @ r_new)
            if cost_new < cost:
                actual_step = candidate - theta
                theta = candidate
                old_cost = cost
                cost = cost_new
                r, J = problem.residual_and_jacobian(theta)
                mu = max(mu / 3.0, 1e-12)
                improved = True
                break
            mu *= 4.0
        if not improved:
            break
        if np.max(np.abs(actual_step)) < tol or (old_cost - cost) < 1e-14 * max(old_cost, 1.0):
            break
    return theta, cost, it, J


def fit(problem: Problem, *, starts=None, cfg: VacuumConfig = BASE) -> FitResult:
    lo, hi = cfg.theta_bounds
    if starts is None:
        mid = 0.5 * (lo + hi)
        q1, q3 = lo + 0.25 * (hi - lo), lo + 0.75 * (hi - lo)
        starts = [(mid, mid), (q1, q1), (q1, q3), (q3, q1), (q3, q3)]
    results = []
    for s in starts:
        theta, cost, it, J = levenberg_marquardt(problem, s, lo=lo, hi=hi)
        results.append((theta, cost, it, J))
    results.sort(key=lambda item: item[1])
    best = results[0]
    minima = []
    for theta, cost, _, _ in results:
        if all(np.max(np.abs(theta - m[0])) > 1e-3 for m in minima):
            minima.append((theta.copy(), cost))
    H = best[3].T @ best[3]
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.inf)
    return FitResult(best[0], best[1], best[2], cov, minima, problem.n_evals)


def fisher_information(theta, *, cfg: VacuumConfig = BASE, channels: str = "both",
                       n_points: int | None = None, times=None, p0=None) -> np.ndarray:
    """J^T J для остатков, нормированных на sigma (информация Фишера)."""

    dummy = np.zeros((cfg.n_samples if times is None else len(times), 2))
    problem = Problem(dummy, cfg=cfg, channels=channels, n_points=n_points, times=times, p0=p0)
    _, J = problem.residual_and_jacobian(theta)
    return J.T @ J
