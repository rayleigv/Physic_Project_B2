"""Общие параметры проекта Б2 (два отверстия в вакуумной системе)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KB = 1.380649e-23  # постоянная Больцмана, Дж/К


@dataclass(frozen=True)
class VacuumConfig:
    """Учебный сценарий из задания Б2 (все величины в СИ)."""

    V1: float = 1e-3  # м^3
    V2: float = 5e-4  # м^3
    T: float = 300.0  # К
    m: float = 6.6e-26  # кг
    d_eff: float = 3.5e-10  # эффективный диаметр молекулы, м

    n_star: float = 1e20  # p* = n* kB T
    p1_0: float = 1.0  # p1(0) / p*
    p2_0: float = 0.1  # p2(0) / p*

    A_star: float = 1e-8  # м^2
    A_min: float = 0.3e-8
    A_max: float = 3.0e-8

    t_end: float = 4000.0  # с
    n_samples: int = 201
    sigma_rel: float = 1e-3  # шум в долях p*

    seed: int = 20261214

    @property
    def p_star(self) -> float:
        return self.n_star * KB * self.T

    def vbar(self, T: float | None = None) -> float:
        T = self.T if T is None else T
        return float(np.sqrt(8.0 * KB * T / (np.pi * self.m)))

    @property
    def C_star(self) -> float:
        """C* = A* vbar / 4, м^3/с."""
        return self.A_star * self.vbar() / 4.0

    @property
    def t_star(self) -> float:
        """t* = V1 / C*, с."""
        return self.V1 / self.C_star

    @property
    def times(self) -> np.ndarray:
        return np.linspace(0.0, self.t_end, self.n_samples)

    @property
    def theta_bounds(self) -> tuple[float, float]:
        """Границы для theta = ln(A / A*)."""
        return float(np.log(self.A_min / self.A_star)), float(np.log(self.A_max / self.A_star))


BASE = VacuumConfig()
