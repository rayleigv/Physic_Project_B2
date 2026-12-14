"""Презентация защиты Б2 (11 слайдов) по сохранённым результатам."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
OUTPUT = ROOT / "presentation" / "B2_presentation.pptx"

NAVY = RGBColor(16, 42, 67)
TEAL = RGBColor(15, 118, 110)
ORANGE = RGBColor(217, 119, 6)
LIGHT = RGBColor(241, 245, 249)
GRAY = RGBColor(51, 65, 85)
WHITE = RGBColor(255, 255, 255)


def rj(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def text(slide, lines, left, top, width, height, size=15, color=GRAY, bold_first=False):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        bullet = line.startswith("• ")
        run = p.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.name = "Calibri"
        run.font.color.rgb = color
        run.font.bold = bold_first and i == 0
        p.space_after = Pt(6 if bullet else 4)
    return box


def header(prs, title, subtitle=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    text(s, [title], 0.45, 0.18, 12.4, 0.6, size=26, color=WHITE)
    if subtitle:
        text(s, [subtitle], 0.45, 1.05, 12.4, 0.4, size=14, color=TEAL)
    return s


def pic(slide, name, left, top, width=None, height=None):
    path = FIG / name
    if width and height:
        w, h = Image.open(path).size
        if w / h > width / height:
            height = None
        else:
            width = None
    kw = {}
    if width:
        kw["width"] = Inches(width)
    if height:
        kw["height"] = Inches(height)
    return slide.shapes.add_picture(str(path), Inches(left), Inches(top), **kw)


def card(slide, left, top, width, height, title, value, color=TEAL):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = color
    text(slide, [value], left + 0.15, top + 0.1, width - 0.3, 0.5, size=22, color=color)
    text(slide, [title], left + 0.15, top + 0.65, width - 0.3, height - 0.7, size=11, color=GRAY)


def main():
    val, cl, ml, cost = rj("validation.json"), rj("classical.json"), rj("mlp.json"), rj("cost.json")
    bf = cl["both_full"]
    mlp = np.array([r["mae"] for r in ml["both_full"]])
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    # 1 титул
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    text(s, ["Проект Б2 · МКТ для инженеров · ИТМО"], 0.8, 1.4, 11, 0.5, size=18, color=RGBColor(153, 246, 228))
    text(s, ["Проводимости двух отверстий", "по давлениям в вакуумной системе"], 0.8, 2.1, 11.5, 2, size=40, color=WHITE)
    text(s, ["Численные методы и машинное обучение"], 0.8, 4.2, 11, 0.5, size=20, color=WHITE)
    text(s, ["Авторы: Арианто Афифах Зулфа, Фам Куанг Зыонг   ·   Группа P3231   ·   Декабрь 2026"], 0.8, 6.3, 11, 0.5, size=14, color=WHITE)

    # 2 модель
    s = header(prs, "Физическая модель", "Эффузия через тонкие отверстия → линейный баланс частиц")
    text(s, [
        "• Два жёстких сосуда V₁ = 1 л, V₂ = 0.5 л, T = 300 К, аргон",
        "• Отверстие ≪ длины свободного пробега: молекулы пролетают поодиночке",
        "• Поток через отверстие nv̄A/4 → проводимость C = Av̄/4",
        "V₁ṗ₁ = −C₁₂(p₁ − p₂)",
        "V₂ṗ₂ = C₁₂(p₁ − p₂) − Cₒp₂",
        "• ṗ = Bp, оба собственных значения < 0",
        f"• Быстрая мода τ ≈ {val['base_eigen']['tau_fast']:.0f} с — выравнивание",
        f"• Медленная мода τ ≈ {val['base_eigen']['tau_slow']:.0f} с — откачка",
        "• Найти A₁₂, Aₒ ∈ [0.3, 3]·10⁻⁸ м² по 201 отсчёту p₁, p₂, шум 0.001p*",
    ], 0.5, 1.6, 5.4, 5.6, size=15)
    pic(s, "base_pressures.png", 6.0, 1.7, width=7.1)
    k = val["knudsen"]
    text(s, [f"Проверка эффузии: λ ≥ {1e3 * k['lambda_min_V2']:.1f} мм, D ≤ {1e6 * k['D_max']:.0f} мкм → Kn ≥ {k['Kn_min']:.0f}"],
         6.1, 4.6, 7, 0.5, size=14, color=TEAL)
    text(s, ["Перегородка должна быть тоньше ~10 мкм (иначе капилляр)."], 6.1, 5.0, 7, 0.5, size=13)

    # 3 проверки
    s = header(prs, "Проверка численной модели", "Собственный RK4 против точного exp(Bt)p₀")
    pic(s, "rk4_convergence.png", 0.4, 1.6, width=4.6)
    pic(s, "limits.png", 5.0, 1.6, width=4.6)
    v50 = val["control_50"]
    text(s, [
        f"• Порядок RK4: {val['rk4_convergence']['base']['order']:.2f}",
        f"• Сильвестр vs expm: {v50['sylvester_vs_expm_max']:.0e}",
        f"• RK4 h = 2 с: {v50['rk4_h2_vs_expm_max']:.0e} ≪ шум 10⁻³",
        f"• Баланс частиц: {val['balance']['rel_error']:.0e}",
        "• Пределы C₁₂ = 0 и Cₒ = 0 совпадают с точными экспонентами",
        "• Давления > 0 (матрица Метцлера)",
    ], 9.8, 1.7, 3.3, 5, size=14)

    # 4 методы
    s = header(prs, "Два метода обращения", "Одинаковые наблюдения: 2 × 201 отсчёт давлений")
    text(s, ["Классический: подгонка точной модели", "• θ = ln(A/A*) на [ln 0.3, ln 3]², границы включены",
             "• χ² с остатками / σ, собственный Левенберг — Марквардт", "• 5 стартов, якобиан комплексным шагом",
             "• ковариация (JᵀJ)⁻¹ = граница Крамера — Рао",
             f"• совпадает с scipy least_squares до {cl['lm_vs_scipy_max_diff']:.0e}"], 0.5, 1.6, 6, 3.5, size=15, bold_first=True)
    text(s, ["Нейросеть: MLP на NumPy (код проекта 1)", "• вход 402 давления, выход ln(A₁₂/A*), ln(Aₒ/A*)",
             "• (128, 128) ReLU, Adam 10⁻³, ранняя остановка", "• 1000 опытов, 70/15/15 по целым опытам",
             "• шумовые копии: 10 / 3 / 5 после разбиения", "• нормировка только по train, 3 seed"],
         6.9, 1.6, 6, 3.5, size=15, bold_first=True)
    pic(s, "learning_curves.png", 4.2, 4.6, height=2.75)

    # 5 главный результат
    s = header(prs, "Главный результат: подгонка достигает предела", "Тест: 150 опытов × 5 шумовых копий")
    card(s, 0.5, 1.6, 3.0, 1.5, "LM: средняя ошибка A₁₂ / Aₒ", f"{100 * bf['mae_theta'][0]:.3f}% / {100 * bf['mae_theta'][1]:.3f}%")
    card(s, 0.5, 3.3, 3.0, 1.5, "MLP: средняя ошибка (3 seed)", f"{100 * mlp.mean(0)[0]:.2f}% / {100 * mlp.mean(0)[1]:.2f}%", ORANGE)
    card(s, 0.5, 5.0, 3.0, 1.5, "LM: z_rms (ошибка / σ_CRB) и χ²/dof",
         f"{bf['z_rms'][0]:.2f} · {bf['chi2_per_dof_mean']:.2f}", NAVY)
    pic(s, "method_comparison.png", 3.8, 1.6, width=9.2)
    text(s, ["Ошибка MLP в 4–6 раз больше, у краёв диапазона сеть стягивает оценки к середине."],
         3.9, 5.1, 9, 0.6, size=15)
    text(s, ["Для линейной модели с 2 параметрами и известным шумом подгонка оптимальна — победа классики тоже результат."],
         3.9, 5.7, 9, 0.8, size=15, color=TEAL)

    # 6 датчики
    c = cl["crb_base_full"]
    s = header(prs, "Что дают один или два датчика", "Не «неидентифицируемо», а хуже обусловлено")
    pic(s, "confidence_ellipses.png", 0.4, 1.5, width=7.8)
    pic(s, "sensitivity.png", 0.4, 4.3, width=7.8)
    text(s, [
        f"• p₁ + p₂: корреляция {c['both']['corr']:.2f}, cond {c['both']['cond']:.1f}",
        f"• только p₁: корреляция {c['p1']['corr']:.2f}, cond {c['p1']['cond']:.0f}",
        "  ↑A₁₂ и ↓Aₒ почти не меняют p₁ → вытянутая долина",
        f"• только p₂: Aₒ точно, A₁₂ хуже (cond {c['p2']['cond']:.1f})",
        "• Минимум единственный во всех случаях",
        "• A₁₂ видна в первые ~500 с (быстрая мода)",
        "• Aₒ — на поздних временах (откачка)",
        "• Короткая запись 0–1000 с ухудшает Aₒ в ~2.5 раза",
    ], 8.5, 1.6, 4.5, 5.5, size=14)

    # 7 отношение и размер
    s = header(prs, "Отношение проводимостей и размер выборки")
    pic(s, "error_vs_ratio.png", 0.4, 1.3, width=6.2)
    pic(s, "size_study.png", 6.8, 1.3, width=6.2)
    text(s, ["Широкое соединение → давления быстро выравниваются → меньше информации об A₁₂, больше об Aₒ.",
             "MLP: ошибка падает с данными, но выходит на плато ≈1.5·10⁻³ — втрое выше предела Крамера — Рао."],
         0.5, 5.6, 12.3, 1.4, size=15)

    # 8 перенос и стоимость
    tr = cl["transfer"]
    s = header(prs, "Перенос на новый опыт и стоимость")
    pic(s, "transfer.png", 0.4, 1.3, width=6.2)
    pic(s, "cost.png", 6.8, 1.3, width=6.2)
    text(s, [f"Площади из базового опыта предсказывают новый опыт (p₁(0)=0.3p*, p₂(0)=p*): "
             f"отклонение от истины {tr['rms_vs_clean_over_sigma']:.2f}σ (LM) и "
             f"{np.mean([r['transfer_rms_vs_clean_over_sigma'] for r in ml['both_full']]):.2f}σ (MLP).",
             f"LM {1e3 * cost['fit_s']:.1f} мс/опыт; MLP {1e3 * cost['predict_s']:.3f} мс/опыт + {cost['train_s']:.0f} с обучения "
             f"→ окупается после ≈{cost['breakeven_n']:.0f} опытов."], 0.5, 5.6, 12.3, 1.4, size=15)

    # 9 ошибка модели
    mm = cl["mismatch_T315"]
    s = header(prs, "Ошибка модели: истинно 315 К, считаем 300 К")
    pic(s, "mismatch_T.png", 0.4, 1.3, width=8.2)
    text(s, ["• C = Av̄/4, v̄ ∝ √T", "• 315 К с площадью A ≡ 300 К с площадью A·√(315/300)",
             f"• Ожидаемо: Δln A = ½ln(315/300) = {mm['expected_bias']:.4f}",
             f"• LM: {mm['bias_theta'][0]:.4f} / {mm['bias_theta'][1]:.4f}",
             f"• χ²/dof = {mm['chi2_per_dof_mean']:.2f} — по остаткам не видно!",
             "• Это систематика, а не шум датчика: нужна независимая T"], 8.8, 1.5, 4.3, 5, size=15)

    # 10 выводы
    s = header(prs, "Выводы")
    text(s, [
        "• Баланс частиц через тонкие отверстия → ṗ = Bp: быстрая мода выравнивает давления, медленная откачивает систему.",
        "• Собственный RK4 4-го порядка совпадает с exp(Bt)p₀; баланс и предельные случаи выполнены, Kn ≥ 45.",
        "• Подгонка точной модели достигает границы Крамера — Рао: площади с ошибкой ~0.05 %, минимум единственный.",
        "• MLP в 4–6 раз менее точен, но в ~1000 раз быстрее на один опыт; окупается после ~3000 опытов.",
        "• Один датчик сохраняет идентифицируемость; только p₁ даёт сильную корреляцию (−0.93) площадей.",
        "• Неверная температура переходит в смещение площадей ½ln(T_ист/T_мод) и не видна в остатках.",
    ], 0.6, 1.4, 12.2, 5.8, size=19)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    cp = prs.core_properties
    cp.author = cp.last_modified_by = "Арианто Афифах Зулфа, Фам Куанг Зыонг"
    cp.title = "Проводимости двух отверстий по давлениям в вакуумной системе"
    cp.comments = ""
    prs.save(OUTPUT)
    print("saved", OUTPUT, len(prs.slides), "slides")


if __name__ == "__main__":
    main()
