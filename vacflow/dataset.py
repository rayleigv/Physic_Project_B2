"""Синтетические данные: целые физические опыты, разбиение до шумовых копий."""

from __future__ import annotations

import numpy as np

from .config import BASE, VacuumConfig
from .model import simulate


def sample_areas(n: int, rng: np.random.Generator, cfg: VacuumConfig = BASE) -> np.ndarray:
    """A12, Ao независимо равномерны на [0.3e-8, 3e-8] м^2. Возвращает theta = ln(A/A*)."""

    A = rng.uniform(cfg.A_min, cfg.A_max, size=(n, 2))
    return np.log(A / cfg.A_star)


def clean_records(theta: np.ndarray, cfg: VacuumConfig = BASE, *, p0=None, T=None,
                  substeps: int = 10) -> np.ndarray:
    """Бесшумные записи генератора (собственный RK4, шаг 2 с). Форма (n, 201, 2)."""

    return simulate(theta, cfg, p0=p0, T=T, method="rk4", substeps=substeps)


def add_noise(clean: np.ndarray, copies: int, rng: np.random.Generator,
              sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Шумовые копии каждого опыта; возвращает (записи, индекс исходного опыта).

    Значения ниже нуля не обрезаются.
    """

    n = clean.shape[0]
    group = np.repeat(np.arange(n), copies)
    noisy = clean[group] + sigma * rng.standard_normal((n * copies,) + clean.shape[1:])
    return noisy, group


def split_indices(n: int, rng: np.random.Generator, fractions=(0.70, 0.15, 0.15)):
    order = rng.permutation(n)
    n_train = int(round(fractions[0] * n))
    n_val = int(round(fractions[1] * n))
    return order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]


def features(records: np.ndarray, channels: str = "both", n_points: int | None = None) -> np.ndarray:
    """Плоский вектор признаков из записей давления (в долях p*)."""

    ch = {"both": [0, 1], "p1": [0], "p2": [1]}[channels]
    x = records if n_points is None else records[:, :n_points]
    return x[:, :, ch].reshape(len(x), -1)
