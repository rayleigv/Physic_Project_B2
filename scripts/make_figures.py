"""Сводные графики Б2 по сохранённым результатам."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vacflow.config import BASE
from vacflow.model import simulate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PRED = RESULTS / "predictions"
FIG = RESULTS / "figures"
plt.rcParams.update({"font.size": 10, "figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3})
TEAL, ORANGE, NAVY, GRAY = "#0f766e", "#d97706", "#102a43", "#64748b"
CONF_LABEL = {"both_full": "p₁+p₂, 4000 с", "p1_full": "только p₁", "p2_full": "только p₂",
              "both_short": "p₁+p₂, 1000 с"}


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def residual_maps():
    m = np.load(PRED / "residual_maps.npz")
    g = m["grid"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, key in zip(axes, ["both_full", "p1_full", "p2_full", "both_short"]):
        S = m[key]
        dchi = 2 * (S - S.min())
        cs = ax.contourf(g, g, np.log10(dchi.T + 1), levels=20, cmap="viridis")
        ax.contour(g, g, dchi.T, levels=[2.30, 11.8], colors=["w", "w"], linewidths=[1.2, 0.8],
                   linestyles=["-", "--"])
        i, j = np.unravel_index(np.argmin(S), S.shape)
        ax.plot(0, 0, "r+", ms=10, mew=2)
        ax.plot(g[i], g[j], "wx", ms=6)
        ax.set(title=CONF_LABEL[key], xlabel="ln(A₁₂/A*)")
    axes[0].set_ylabel("ln(Aₒ/A*)")
    fig.colorbar(cs, ax=axes, label="log₁₀(Δχ² + 1)", shrink=0.9)
    fig.savefig(FIG / "residual_maps.png", bbox_inches="tight")
    plt.close(fig)

    # увеличенный фрагмент около минимума (эллипсы 1σ и 3σ)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    from vacflow.classical import fisher_information
    for ax, ch in zip(axes, ["both", "p1", "p2"]):
        F = fisher_information(np.zeros(2), channels=ch)
        cov = np.linalg.inv(F)
        w, V = np.linalg.eigh(cov)
        ang = np.linspace(0, 2 * np.pi, 200)
        for k, ls in [(np.sqrt(2.30), "-"), (np.sqrt(11.8), "--")]:
            pts = (V @ (np.sqrt(w)[:, None] * np.vstack([np.cos(ang), np.sin(ang)]))) * k
            ax.plot(1e3 * pts[0], 1e3 * pts[1], ls, color=TEAL)
        ax.axhline(0, color=GRAY, lw=0.5)
        ax.axvline(0, color=GRAY, lw=0.5)
        ax.set(title=f"{CONF_LABEL[ch + '_full']}: области 68% и 99.7%", xlabel="Δln A₁₂ ·10³",
               ylabel="Δln Aₒ ·10³")
        ax.set_aspect("equal", "datalim")
    fig.tight_layout()
    fig.savefig(FIG / "confidence_ellipses.png")
    plt.close(fig)


def sensitivity():
    s = np.load(PRED / "sensitivity.npz")
    t, sens = s["t"], s["sens"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax[0].plot(t, sens[0, :, 0], color=TEAL, label="∂p₁/∂ln A₁₂")
    ax[0].plot(t, sens[0, :, 1], color=ORANGE, label="∂p₂/∂ln A₁₂")
    ax[0].plot(t, sens[1, :, 0], "--", color=TEAL, label="∂p₁/∂ln Aₒ")
    ax[0].plot(t, sens[1, :, 1], "--", color=ORANGE, label="∂p₂/∂ln Aₒ")
    ax[0].set(xlabel="t, с", ylabel="чувствительность, доли p*", title="Чувствительность (база)")
    ax[0].legend(fontsize=8)
    for ch, color in [("both", NAVY), ("p1", TEAL), ("p2", ORANGE)]:
        c = s[f"crb_{ch}"]
        ax[1].semilogy(c[:, 0], c[:, 1], "-", color=color, label=f"{CONF_LABEL[ch + '_full']}: A₁₂")
        ax[1].semilogy(c[:, 0], c[:, 2], "--", color=color, label=f"{CONF_LABEL[ch + '_full']}: Aₒ")
    ax[1].set(xlabel="длина записи, с", ylabel="σ(ln A) (граница Крамера — Рао)",
              title="Точность от длины записи и датчиков", ylim=(2e-4, 1))
    ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "sensitivity.png")
    plt.close(fig)


def comparison(cl, ml):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    keys = ["both_full", "p1_full", "p2_full", "both_short"]
    x = np.arange(len(keys))
    for k, ax in enumerate(axes):
        c = [cl[key]["mae_theta"][k] for key in keys]
        mvals = np.array([[r["mae"][k] for r in ml[key]] for key in keys])
        ax.bar(x - 0.2, c, 0.4, color=TEAL, label="подгонка модели (LM)")
        ax.bar(x + 0.2, mvals.mean(1), 0.4, yerr=mvals.std(1), color=ORANGE, capsize=3, label="MLP (3 seed)")
        ax.set_yscale("log")
        ax.set_xticks(x, [CONF_LABEL[key] for key in keys], fontsize=8)
        ax.set_title(["MAE ln A₁₂", "MAE ln Aₒ"][k])
    axes[0].set_ylabel("средняя абс. ошибка ln A (≈ отн. ошибка A)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "method_comparison.png")
    plt.close(fig)


def error_maps():
    c = np.load(PRED / "classical_both_full.npz")
    m = np.load(PRED / "mlp_both_full_seed0.npz")
    truth = c["truth"]
    A = np.exp(truth) * 1e-8 * 1e8  # в единицах 1e-8 м^2
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, pred, title in [(axes[0], c["theta"], "Подгонка модели"), (axes[1], m["pred"], "MLP (seed 0)")]:
        err = np.linalg.norm(pred - truth, axis=1)
        sc = ax.scatter(A[:, 0], A[:, 1], c=np.log10(err), cmap="magma_r", s=9, vmin=-4.5, vmax=-1.5)
        ax.set(xlabel="A₁₂, 10⁻⁸ м²", ylabel="Aₒ, 10⁻⁸ м²", title=f"{title}: |Δθ|")
    fig.colorbar(sc, ax=axes, label="log₁₀ |Δ ln A|")
    fig.savefig(FIG / "error_maps.png", bbox_inches="tight")
    plt.close(fig)

    # ошибка от отношения проводимостей
    ratio = truth[:, 0] - truth[:, 1]
    bins = np.linspace(ratio.min(), ratio.max(), 8)
    centers = 0.5 * (bins[1:] + bins[:-1])
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for pred, color, lab in [(c["theta"], TEAL, "LM"), (m["pred"], ORANGE, "MLP")]:
        for k, ls in [(0, "-o"), (1, "--s")]:
            e = np.abs(pred[:, k] - truth[:, k])
            vals = [e[(ratio >= lo) & (ratio < hi)].mean() for lo, hi in zip(bins[:-1], bins[1:])]
            ax.semilogy(centers, vals, ls, color=color, ms=4, label=f"{lab}: {'A₁₂' if k == 0 else 'Aₒ'}")
    ax.set(xlabel="ln(A₁₂/Aₒ)", ylabel="MAE ln A", title="Ошибка от отношения площадей")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "error_vs_ratio.png")
    plt.close(fig)

    # сравнение предсказание–истина
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for k, ax in enumerate(axes):
        ax.plot(truth[:, k], m["pred"][:, k] - truth[:, k], ".", color=ORANGE, ms=2, label="MLP")
        ax.plot(truth[:, k], c["theta"][:, k] - truth[:, k], ".", color=TEAL, ms=2, label="LM")
        ax.set(xlabel=f"истинное ln({'A₁₂' if k == 0 else 'Aₒ'}/A*)", ylabel="ошибка")
        ax.legend(fontsize=8, markerscale=4)
    fig.tight_layout()
    fig.savefig(FIG / "residual_vs_truth.png")
    plt.close(fig)


def size_study(cl, ml):
    sizes = sorted(int(k) for k in ml["size_study"])
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for k, (color, lab) in enumerate([(TEAL, "A₁₂"), (ORANGE, "Aₒ")]):
        vals = np.array([[r["mae"][k] for r in ml["size_study"][str(n)]] for n in sizes])
        ax.errorbar(sizes, vals.mean(1), yerr=vals.std(1), fmt="o-", color=color, capsize=3, label=f"MLP {lab}")
        ax.axhline(cl["both_full"]["mae_theta"][k], color=color, ls=":", label=f"LM {lab}")
    ax.set(xscale="log", yscale="log", xlabel="число опытов в train", ylabel="MAE ln A",
           title="Размер обучающей выборки")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "size_study.png")
    plt.close(fig)


def mismatch(cl):
    d = np.load(RESULTS / "data" / "dataset.npz")
    truth = d["theta"][d["test"]]
    hot_c = np.load(PRED / "classical_hot.npz")["theta"] - truth
    hot_m = np.load(PRED / "mlp_both_full_seed0.npz")["hot"] - truth
    exp_bias = 0.5 * np.log(315 / 300)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for k, ax in enumerate(axes):
        bins = np.linspace(-0.01, 0.04, 40)
        ax.hist(hot_c[:, k], bins, color=TEAL, alpha=0.7, label="LM")
        ax.hist(hot_m[:, k], bins, color=ORANGE, alpha=0.5, label="MLP")
        ax.axvline(exp_bias, color="k", ls="--", label="½ln(315/300)")
        ax.axvline(0, color=GRAY, lw=0.8)
        ax.set(xlabel=f"ошибка ln {'A₁₂' if k == 0 else 'Aₒ'}", title="Истинно 315 К, модель 300 К")
    axes[0].legend(fontsize=8)
    axes[0].set_ylabel("число опытов")
    fig.tight_layout()
    fig.savefig(FIG / "mismatch_T.png")
    plt.close(fig)


def transfer():
    d = np.load(RESULTS / "data" / "dataset.npz")
    tc = np.load(PRED / "classical_transfer.npz")
    k = 3
    t = BASE.times
    fine_t = np.linspace(0, BASE.t_end, 801)
    pred = simulate(tc["theta"][k], p0=np.array([0.3, 1.0]), times=fine_t)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(t, d["transfer_x"][k, :, 0], ".", ms=3, color=TEAL, alpha=0.6, label="новый опыт p₁")
    ax.plot(t, d["transfer_x"][k, :, 1], ".", ms=3, color=ORANGE, alpha=0.6, label="новый опыт p₂")
    ax.plot(fine_t, pred[:, 0], color=TEAL, label="прогноз по базовому опыту")
    ax.plot(fine_t, pred[:, 1], color=ORANGE)
    ax.set(xlabel="t, с", ylabel="p / p*", title="Перенос: p₁(0)=0.3p*, p₂(0)=p*")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "transfer.png")
    plt.close(fig)


def learning_curves(ml):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for r, ls in zip(ml["both_full"], ["-", "--", ":"]):
        ax.semilogy(r["val_curve"], ls, color=ORANGE, label=f"seed {r['seed']}")
    ax.set(xlabel="эпоха", ylabel="MSE на validation (норм.)", title="Обучение MLP (p₁+p₂, 4000 с)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "learning_curves.png")
    plt.close(fig)


def cost(cl, ml, meta):
    gen = meta["timings"]["generate_1000_s"]
    tr = np.mean([r["train_s"] for r in ml["both_full"]])
    pr = np.mean([r["predict_ms"] for r in ml["both_full"]]) / 1e3
    fit_s = cl["both_full"]["time_per_fit_ms"] / 1e3
    n = np.logspace(0, 6, 100)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.loglog(n, n * fit_s, color=TEAL, label=f"LM: {1e3 * fit_s:.1f} мс/опыт")
    ax.loglog(n, gen + tr + n * pr, color=ORANGE, label=f"MLP: генерация {gen:.2f} с + обучение {tr:.0f} с\n+ {1e3 * pr:.3f} мс/опыт")
    ax.set(xlabel="число обрабатываемых опытов", ylabel="полное время, с", title="Стоимость методов")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "cost.png")
    plt.close(fig)
    return {"gen_s": gen, "train_s": tr, "predict_s": pr, "fit_s": fit_s,
            "breakeven_n": (gen + tr) / (fit_s - pr)}


def main():
    cl, ml, meta = load("classical.json"), load("mlp.json"), load("dataset_meta.json")
    residual_maps()
    sensitivity()
    comparison(cl, ml)
    error_maps()
    size_study(cl, ml)
    mismatch(cl)
    transfer()
    learning_curves(ml)
    c = cost(cl, ml, meta)
    (RESULTS / "cost.json").write_text(json.dumps(c, indent=2), encoding="utf-8")
    print(c)


if __name__ == "__main__":
    main()
