"""Обучение MLP (собственная реализация на NumPy) для всех конфигураций Б2.

Вход: те же отсчёты давлений (в долях p*), что и у классического метода.
Выход: ln(A12/A*), ln(Ao/A*). Нормировка входов и целей — только по train.
Для каждой конфигурации 3 запуска (seed 0, 1, 2).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from vacflow.dataset import features
from vacflow.mlp import fit_mlp, predict_mlp, save_mlp
from vacflow.model import simulate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PRED = RESULTS / "predictions"
MODELS = RESULTS / "models"
PRED.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

CONFIGS = {"both_full": ("both", None), "p1_full": ("p1", None), "p2_full": ("p2", None),
           "both_short": ("both", 51)}
SIZES = [175, 350, 700, 1400, 2800]
HYPER = dict(hidden_sizes=(128, 128), epochs=300, lr=1e-3, patience=40, batch_size=128)
NEW_P0 = np.array([0.3, 1.0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    d = np.load(RESULTS / "data" / "dataset.npz")
    theta = d["theta"]
    y_val = theta[d["val_group"]]
    test_g = d["test_group"]
    y_test = theta[test_g]
    first = np.array([np.where(test_g == g)[0][0] for g in d["test"]])
    summary: dict = {"hyper": {k: list(v) if isinstance(v, tuple) else v for k, v in HYPER.items()}}

    def run(name, X_tr, y_tr, ch, npts, seed, save_extra=False):
        X_val = features(d["val_x"], ch, npts)
        t0 = time.perf_counter()
        result = fit_mlp(X_tr, y_tr, X_val, y_val, seed=seed, **HYPER)
        t_train = time.perf_counter() - t0
        X_te = features(d["test_x"], ch, npts)
        t0 = time.perf_counter()
        pred = predict_mlp(result, X_te)
        t_pred = (time.perf_counter() - t0) / len(X_te)
        err = pred - y_test
        rec = {"seed": seed, "mae": np.abs(err).mean(0).tolist(), "rmse": np.sqrt((err**2).mean(0)).tolist(),
               "bias": err.mean(0).tolist(), "best_epoch": result.best_epoch,
               "epochs_run": len(result.history), "train_s": t_train, "predict_ms": 1e3 * t_pred,
               "val_curve": [h["validation_mse"] for h in result.history]}
        extra = {}
        if save_extra:
            # восстановленные давления, перенос и ошибка модели
            rec_p = simulate(pred)
            rec["pressure_rms_vs_clean"] = float(np.sqrt(((rec_p - d["clean"][test_g]) ** 2).mean()))
            pn = simulate(pred[first], p0=NEW_P0)
            rec["transfer_rms_vs_clean_over_sigma"] = float(np.sqrt(((pn - d["transfer_clean"]) ** 2).mean()) / 1e-3)
            rec["transfer_chi2_per_point"] = float((((pn - d["transfer_x"]) / 1e-3) ** 2).mean())
            ph = predict_mlp(result, features(d["hot_x"], ch, npts))
            eh = ph - theta[d["test"]]
            rec["mismatch_bias"] = eh.mean(0).tolist()
            rec["mismatch_std"] = eh.std(0).tolist()
            extra = {"hot": ph}
            save_mlp(result, str(MODELS / f"mlp_{name}_seed{seed}.npz"))
        np.savez(PRED / f"mlp_{name}_seed{seed}.npz", pred=pred, truth=y_test, group=test_g, **extra)
        print(name, seed, {k: rec[k] for k in ["mae", "best_epoch", "train_s"]}, flush=True)
        return rec

    for name, (ch, npts) in CONFIGS.items():
        X_tr = features(d["train_x"], ch, npts)
        y_tr = theta[d["train_group"]]
        summary[name] = [run(name, X_tr, y_tr, ch, npts, s, save_extra=(name == "both_full")) for s in args.seeds]

    # размер датасета: подмножества целых опытов, тест и validation те же
    train_groups = np.unique(d["train_group"])
    x_all = np.concatenate([d["train_x"], d["extra_x"]])
    y_all = np.concatenate([theta[d["train_group"]], d["extra_theta"][d["extra_group"]]])
    gid = np.concatenate([d["train_group"], 10_000 + d["extra_group"]])
    order = np.concatenate([train_groups, 10_000 + np.arange(len(d["extra_theta"]))])
    summary["size_study"] = {}
    for n in SIZES:
        if n == 700:
            summary["size_study"][n] = summary["both_full"]
            continue
        keep = np.isin(gid, order[:n])
        X_tr = features(x_all[keep])
        summary["size_study"][n] = [run(f"size{n}", X_tr, y_all[keep], "both", None, s) for s in args.seeds]

    (RESULTS / "mlp.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
