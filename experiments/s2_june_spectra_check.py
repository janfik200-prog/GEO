"""Видит ли июньская съёмка ту же породу, что летняя: сверка спектральных индексов.

Зачем. Июнь открывает грунт в пропуске звена «мобилизация» в 6 раз чаще лета
(`experiments/s2_season_exposure.py`: 30 % ячеек против 5 %). Но низкий NDVI
в июне может давать не порода, а прошлогодняя сухая ветошь, мох или влажный
грунт после схода снега. У сухой растительности сильное поглощение целлюлозы
около 2.1 мкм (канал b12), поэтому глинистый индекс b11/b12 у ветоши
завышается так же, как у аргиллизита. Если так, июньские спектры
изменённых пород брать нельзя.

Что сравнивается. Медианные композиты Sentinel-2 L2A 100 м (2019–2025, маска
SCL): июнь и июль–август. Индексы — те же, что в проекте
(`s2_composite.RATIOS`): окисное железо b04/b02, закисное b11/b8a, глинистые
b11/b12, окисное b04/b8a.
* «Открыто в оба сезона» — пиксели с NDVI < 0.3 и в июне, и летом.
* «Открыто только в июне» — NDVI < 0.3 в июне и ≥ 0.3 летом (то, что июнь
  добавляет).

Записано до расчёта:
1. Индекс переносим, если на пикселях, открытых в оба сезона, ранговая
   корреляция июнь–лето ρ ≥ 0.6 (июнь видит тот же рисунок пород).
2. Признак ветоши: на пикселях «только в июне» медиана июньского индекса
   выходит за межквартильный размах того же индекса на пикселях «в оба
   сезона». Для глинистого индекса это главный довод против.
Июньские спектры берутся в модель только по индексам, прошедшим п. 1 без
признака п. 2.

Выход: `data/processed/s2_june_spectra_check.csv`, композиты
`data/processed/s2_june_composite.npz` (для следующего шага), рисунок
`outputs/прочее/s2_june_spectra_check.png`.

Запуск из корня: ``python -X utf8 -u -m experiments.s2_june_spectra_check``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, integro_grid, mapstyle, outputs, s2_composite  # noqa: E402

THR = 0.3
PER_TILE = 10
RHO_MIN = 0.6
NPZ = ROOT / "data/processed/s2_june_composite.npz"


def composite(meta, months):
    config.S2_MONTHS = months
    scenes = s2_composite.search_scenes(meta, max_per_tile=PER_TILE)
    print(f"  месяцы {months}: сцен {len(scenes)}", flush=True)
    comp, _ = s2_composite.median_composite(scenes, meta, progress=None)
    return {k: np.asarray(v, dtype="float32") for k, v in comp.items()}


def ratios(c):
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {k: c[a] / c[b] for k, (a, b) in s2_composite.RATIOS.items()}
        out["ndvi"] = (c["b8a"] - c["b04"]) / (c["b8a"] + c["b04"])
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    meta = integro_grid.read_pgrid(config.GOLD_TARGET_PGRID)
    if NPZ.exists():
        z = np.load(NPZ)
        jun = {k[4:]: z[k] for k in z.files if k.startswith("jun_")}
        sum_ = {k[4:]: z[k] for k in z.files if k.startswith("sum_")}
        print("композиты из кэша", flush=True)
    else:
        jun = composite(meta, (6,))
        sum_ = composite(meta, (7, 8))
        np.savez_compressed(NPZ, **{f"jun_{k}": v for k, v in jun.items()},
                            **{f"sum_{k}": v for k, v in sum_.items()})
    rj, rs = ratios(jun), ratios(sum_)
    both = (rj["ndvi"] < THR) & (rs["ndvi"] < THR)
    only_j = (rj["ndvi"] < THR) & (rs["ndvi"] >= THR)
    print(f"пикселей открыто в оба сезона {both.sum()}, только в июне {only_j.sum()}", flush=True)

    rows = []
    for k in s2_composite.RATIOS:
        ok = both & np.isfinite(rj[k]) & np.isfinite(rs[k])
        rho = spearmanr(rj[k][ok], rs[k][ok]).statistic
        q1, med_b, q3 = np.nanpercentile(rj[k][ok], [25, 50, 75])
        oj = only_j & np.isfinite(rj[k])
        med_j = float(np.nanmedian(rj[k][oj]))
        shift = (med_j - med_b) / (q3 - q1)
        vetosh = not (q1 <= med_j <= q3)
        rows.append({"индекс": k, "ρ июнь–лето (открыто в оба)": round(float(rho), 3),
                     "медиана июнь, оба сезона": round(float(med_b), 4),
                     "межкварт. размах": f"{q1:.4f}–{q3:.4f}",
                     "медиана июнь, только июнь": round(med_j, 4),
                     "сдвиг, долей размаха": round(float(shift), 2),
                     "п.1 ρ≥0.6": "да" if rho >= RHO_MIN else "нет",
                     "п.2 признак ветоши": "да" if vetosh else "нет",
                     "брать июнь": "да" if rho >= RHO_MIN and not vetosh else "нет"})
        print(rows[-1], flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "data/processed/s2_june_spectra_check.csv", index=False, encoding="utf-8-sig")
    print(t.to_string(index=False))

    ks = list(s2_composite.RATIOS)
    fig, ax = plt.subplots(2, len(ks), figsize=(4.6 * len(ks), 9), constrained_layout=True)
    for i, k in enumerate(ks):
        ok = both & np.isfinite(rj[k]) & np.isfinite(rs[k])
        lo, hi = np.nanpercentile(np.r_[rj[k][ok], rs[k][ok]], [1, 99])
        ax[0, i].hexbin(rs[k][ok], rj[k][ok], gridsize=60, extent=(lo, hi, lo, hi), bins="log", cmap="viridis")
        ax[0, i].plot([lo, hi], [lo, hi], "r--", lw=0.8)
        ax[0, i].set_xlabel(f"{k}, июль–август")
        ax[0, i].set_ylabel(f"{k}, июнь")
        ax[0, i].set_title(f"открыто в оба сезона, ρ = {t.iloc[i, 1]:.2f}", fontsize=10)
        b = np.linspace(lo, hi, 60)
        ax[1, i].hist(rj[k][ok], b, density=True, alpha=0.6, label="июнь: открыто в оба сезона")
        ax[1, i].hist(rj[k][only_j & np.isfinite(rj[k])], b, density=True, alpha=0.6, label="июнь: открыто только в июне")
        ax[1, i].set_xlabel(f"{k}, июнь (отношение каналов)")
        ax[1, i].set_ylabel("плотность")
        ax[1, i].legend(fontsize=8)
    fig.suptitle("Июнь против лета: спектральные индексы Sentinel-2 на открытом грунте, лист R-48-XI,XII", fontsize=13)
    out = outputs.png("s2_june_spectra_check.png")
    mapstyle.save_fig(fig, out, dpi=100)
    print(f"Рисунок: {out}")


if __name__ == "__main__":
    main()
