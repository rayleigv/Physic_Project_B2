"""Генерация датасета Б2: 1000 опытов (70/15/15) + дополнительный train для исследования размера.

Разбиение по целым опытам фиксируется до добавления шумовых копий.
Отдельно сохраняются тестовые записи для переноса на новую зарядку и для
ошибки модели (истинная температура 315 К).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from vacflow.config import BASE
from vacflow.dataset import add_noise, clean_records, sample_areas, split_indices

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "data"
DATA.mkdir(parents=True, exist_ok=True)

TRAIN_COPIES, VAL_COPIES, TEST_COPIES = 10, 3, 5
NEW_P0 = (0.3, 1.0)  # новая начальная зарядка для проверки переноса
T_MISMATCH = 315.0
EXTRA_TRAIN = 2100  # до 2800 опытов в train для исследования размера данных


def main() -> None:
    cfg = BASE
    rng = np.random.default_rng(cfg.seed)
    timings = {}

    t0 = time.perf_counter()
    theta = sample_areas(1000, rng)
    clean = clean_records(theta)
    timings["generate_1000_s"] = time.perf_counter() - t0
    train, val, test = split_indices(1000, rng)

    sigma = cfg.sigma_rel
    payload = {"theta": theta, "clean": clean, "train": train, "val": val, "test": test}
    for name, idx, copies in [("train", train, TRAIN_COPIES), ("val", val, VAL_COPIES),
                              ("test", test, TEST_COPIES)]:
        noisy, group = add_noise(clean[idx], copies, rng, sigma)
        payload[f"{name}_x"] = noisy
        payload[f"{name}_group"] = idx[group]

    # дополнительные независимые опыты только для train (исследование размера)
    theta_extra = sample_areas(EXTRA_TRAIN, rng)
    clean_extra = clean_records(theta_extra)
    noisy_extra, g_extra = add_noise(clean_extra, TRAIN_COPIES, rng, sigma)
    payload.update({"extra_theta": theta_extra, "extra_x": noisy_extra, "extra_group": g_extra})

    # перенос на новую начальную зарядку: те же тестовые площади, новые p(0)
    clean_new = clean_records(theta[test], p0=np.array(NEW_P0))
    payload["transfer_clean"] = clean_new
    payload["transfer_x"] = clean_new + sigma * rng.standard_normal(clean_new.shape)

    # ошибка модели: истинная температура обоих сосудов 315 К, оценщики считают 300 К
    clean_hot = clean_records(theta[test], T=T_MISMATCH)
    payload["hot_clean"] = clean_hot
    payload["hot_x"] = clean_hot + sigma * rng.standard_normal(clean_hot.shape)

    np.savez_compressed(DATA / "dataset.npz", **payload)
    meta = {
        "n_scenarios": 1000, "split": [len(train), len(val), len(test)],
        "copies": [TRAIN_COPIES, VAL_COPIES, TEST_COPIES], "extra_train": EXTRA_TRAIN,
        "sigma_rel": sigma, "new_p0": NEW_P0, "T_mismatch": T_MISMATCH, "timings": timings,
    }
    (ROOT / "results" / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
