"""Классическая подгонка на тестовой выборке, карты невязки, чувствительность."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from vacflow.classical import Problem, fisher_information, fit
from vacflow.config import BASE
from vacflow.model import simulate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PRED = RESULTS / "predictions"
PRED.mkdir(parents=True, exist_ok=True)

CONFIGS = {  # имя -> (каналы, число отсчётов)
    "both_full": ("both", None),
    "p1_full": ("p1", None),
    "p2_full": ("p2", None),
    "both_short": ("both", 51),  # запись [0, 1000] с
}
NEW_P0 = np.array([0.3, 1.0])


def run_fits(records, channels, n_points, **kw):
    thetas, stds, costs, n_min, times, evals = [], [], [], [], [], []
    for rec in records:
        t0 = time.perf_counter()
        problem = Problem(rec, channels=channels, n_points=n_points, **kw)
        res = fit(problem)
        times.append(time.perf_counter() - t0)
        thetas.append(res.theta)
        stds.append(np.sqrt(np.diag(res.covariance)))
        costs.append(res.cost)
        n_min.append(len(res.minima))
        evals.append(res.n_evals)
    return {k: np.asarray(v) for k, v in dict(theta=thetas, std=stds, cost=costs, n_minima=n_min,
                                                 time=times, evals=evals).items()}


def main() -> None:
    cfg = BASE
    d = np.load(RESULTS / "data" / "dataset.npz")
    theta_all = d["theta"]
    test_x, test_g = d["test_x"], d["test_group"]
    truth = theta_all[test_g]
    summary: dict = {}

    for name, (ch, npts) in CONFIGS.items():
        r = run_fits(test_x, ch, npts)
        np.savez(PRED / f"classical_{name}.npz", truth=truth, group=test_g, **r)
        err = r["theta"] - truth
        n_res = (2 if ch == "both" else 1) * (npts or cfg.n_samples)
        summary[name] = {
            "mae_theta": np.abs(err).mean(0).tolist(),
            "rmse_theta": np.sqrt((err**2).mean(0)).tolist(),
            "bias_theta": err.mean(0).tolist(),
            "mean_crb_std": r["std"].mean(0).tolist(),
            "z_rms": np.sqrt(((err / r["std"]) ** 2).mean(0)).tolist(),
            "chi2_per_dof_mean": float((2 * r["cost"] / (n_res - 2)).mean()),
            "frac_multiple_minima": float((r["n_minima"] > 1).mean()),
            "frac_on_bound": float(np.mean(np.any(np.isclose(r["theta"], cfg.theta_bounds[0]) |
                                                  np.isclose(r["theta"], cfg.theta_bounds[1]), axis=1))),
            "time_per_fit_ms": float(1e3 * r["time"].mean()),
            "evals_per_fit": float(r["evals"].mean()),
        }
        print(name, summary[name], flush=True)

    # восстановленные давления (по оценке) против бесшумной истины
    est = np.load(PRED / "classical_both_full.npz")["theta"]
    rec = simulate(est)
    summary["both_full"]["pressure_rms_vs_clean"] = float(np.sqrt(((rec - d["clean"][test_g]) ** 2).mean()))

    # перенос на новую зарядку: оценка по базовому опыту (первая шумовая копия)
    first = np.array([np.where(test_g == g)[0][0] for g in d["test"]])
    th_base = est[first]
    pred_new = simulate(th_base, p0=NEW_P0)
    true_new = d["transfer_clean"]
    resid_new = (pred_new - d["transfer_x"]) / cfg.sigma_rel
    summary["transfer"] = {
        "rms_vs_clean_over_sigma": float(np.sqrt(((pred_new - true_new) ** 2).mean()) / cfg.sigma_rel),
        "chi2_per_point_vs_noisy": float((resid_new**2).mean()),
        "max_abs_vs_clean_over_sigma": float(np.abs(pred_new - true_new).max() / cfg.sigma_rel),
    }
    np.savez(PRED / "classical_transfer.npz", theta=th_base, pred=pred_new)

    # ошибка модели: истинные 315 К, подгонка с фиксированными 300 К
    r_hot = run_fits(d["hot_x"], "both", None)
    err_hot = r_hot["theta"] - theta_all[d["test"]]
    summary["mismatch_T315"] = {
        "bias_theta": err_hot.mean(0).tolist(),
        "std_theta": err_hot.std(0).tolist(),
        "expected_bias": float(0.5 * np.log(315.0 / 300.0)),
        "chi2_per_dof_mean": float((2 * r_hot["cost"] / (2 * cfg.n_samples - 2)).mean()),
    }
    np.savez(PRED / "classical_hot.npz", theta=r_hot["theta"])

    # проверка собственного LM библиотечным least_squares на 20 записях
    from scipy.optimize import least_squares
    diffs = []
    for rec_ in test_x[:20]:
        p = Problem(rec_)
        own = fit(p).theta
        lib = least_squares(p.residual, own * 0, bounds=cfg.theta_bounds, xtol=1e-12, ftol=1e-12).x
        diffs.append(np.abs(own - lib).max())
    summary["lm_vs_scipy_max_diff"] = float(max(diffs))

    # карты невязки для базового опыта (одна шумовая реализация)
    rng = np.random.default_rng(11)
    base_true = np.array([0.0, 0.0])
    clean = simulate(base_true)
    noisy = clean + cfg.sigma_rel * rng.standard_normal(clean.shape)
    lo, hi = cfg.theta_bounds
    grid = np.linspace(lo, hi, 161)
    G1, G2 = np.meshgrid(grid, grid, indexing="ij")
    thetas = np.stack([G1, G2], axis=-1)
    sims = simulate(thetas)  # (161, 161, 201, 2)
    maps = {}
    for name, (ch, npts) in CONFIGS.items():
        idx = {"both": [0, 1], "p1": [0], "p2": [1]}[ch]
        n = npts or cfg.n_samples
        res = (sims[:, :, :n, idx] - noisy[None, None, :n, idx]) / cfg.sigma_rel
        maps[name] = 0.5 * (res**2).sum(axis=(-1, -2))
    np.savez(PRED / "residual_maps.npz", grid=grid, **maps)

    # чувствительность dP/dtheta во времени (комплексный шаг) и CRB от длины записи
    hstep = 1e-20
    stack = np.zeros((2, 2), dtype=complex)
    stack[0, 0] += 1j * hstep
    stack[1, 1] += 1j * hstep
    sens = simulate(stack, times=np.linspace(0, cfg.t_end, 801)).imag / hstep  # (2, 801, 2)
    crb = {}
    for ch in ["both", "p1", "p2"]:
        rows = []
        for n in range(6, cfg.n_samples + 1, 5):
            F = fisher_information(base_true, channels=ch, n_points=n)
            cov = np.linalg.inv(F)
            rows.append([cfg.times[n - 1], *np.sqrt(np.diag(cov)), float(np.linalg.cond(F)),
                         float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]))])
        crb[ch] = np.array(rows)
    np.savez(PRED / "sensitivity.npz", t=np.linspace(0, cfg.t_end, 801), sens=sens, **{f"crb_{k}": v for k, v in crb.items()})
    summary["crb_base_full"] = {ch: {"std": crb[ch][-1, 1:3].tolist(), "cond": crb[ch][-1, 3],
                                     "corr": crb[ch][-1, 4]} for ch in crb}
    summary["crb_base_short"] = {ch: {"std": crb[ch][9, 1:3].tolist(), "t_end": crb[ch][9, 0]} for ch in crb}

    (RESULTS / "classical.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["transfer", "mismatch_T315", "lm_vs_scipy_max_diff",
                                                "crb_base_full", "crb_base_short"]}, indent=1))


if __name__ == "__main__":
    main()
