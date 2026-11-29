"""Открывает ли другой сезон съёмки породу под тундрой: июнь и сентябрь против июля–августа.

Зачем. Звено «мобилизация» (изменения пород по спектрам) пусто на трети листа:
спектр берётся только с открытого грунта (`src/spectral_mask.py`), а летом
(июль–август, `config.S2_MONTHS`) там сплошная зелёная тундра. Растительность
слабее в начале лета, сразу после схода снега (до распускания), и в конце —
после пожелтения (сентябрь). Если в эти окна NDVI заметно ниже, спектры можно
брать оттуда.

Что меряется. Медианный композит Sentinel-2 L2A (100 м, маска облаков и снега
по SCL — `config.S2_SCL_KEEP`) для окон «июнь» и «сентябрь», 2019–2025, тот же
поиск, что для лета (`s2_composite.search_scenes`, earth-search, без входа).
Сравнение с летним композитом:
* медиана NDVI по листу;
* доля пикселей 100 м с NDVI < 0.3 (абсолютный порог: спектр в основном от
  породы) и доля ячеек 500 м, где таких пикселей ≥ 2 %;
* то же в ячейках, где сейчас мобилизация не наблюдается (рабочая v0.8).
Относительная «обнажённость» проекта (нижние 10 % NDVI листа) по построению
всегда ~10 %, поэтому здесь — абсолютный порог.

Записано до расчёта: другой сезон полезен, если в ячейках без мобилизации доля
ячеек с открытым грунтом (≥ 2 % пикселей с NDVI < 0.3) хотя бы удваивается.

Выход: `data/processed/s2_season_exposure.csv`, рисунок
`outputs/прочее/s2_season_ndvi.png`.

Запуск из корня: ``python -X utf8 -u -m experiments.s2_season_exposure``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, integro_grid, mapstyle, outputs, s2_composite  # noqa: E402

THR = 0.3
PER_TILE = 10


def season(meta, months: tuple[int, ...]) -> tuple[np.ndarray, int]:
    config.S2_MONTHS = months
    scenes = s2_composite.search_scenes(meta, max_per_tile=PER_TILE)
    print(f"  месяцы {months}: сцен {len(scenes)}", flush=True)
    comp, n_obs = s2_composite.median_composite(scenes, meta, progress=None)
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (comp["b8a"] - comp["b04"]) / (comp["b8a"] + comp["b04"])
    return ndvi, len(scenes)


def per_cell(ndvi: np.ndarray, meta) -> pd.DataFrame:
    k = 5
    h, w = meta.prf, meta.pic
    a = ndvi[:h * k, :w * k].reshape(h, k, w, k)
    low = np.where(np.isfinite(a), a < THR, np.nan)
    with np.errstate(invalid="ignore"):
        frac = np.nanmean(low, axis=(1, 3))
        valid = np.isfinite(a).mean(axis=(1, 3))
    rr, cc = np.mgrid[0:h, 0:w]
    return pd.DataFrame({"row": rr.ravel(), "col": cc.ravel(), "low_frac": frac.ravel(), "valid": valid.ravel()})


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    meta = integro_grid.read_pgrid(config.GOLD_TARGET_PGRID)
    gap = pd.read_parquet(ROOT / "data/processed/knowledge_map_v0_8.parquet",
                          columns=["row", "col", "звено М мобилизация"])
    gap["пропуск"] = gap["звено М мобилизация"].isna()
    rows, maps = [], {}
    for name, months in (("июнь", (6,)), ("июль–август", (7, 8)), ("сентябрь", (9,))):
        ndvi, n = season(meta, months)
        maps[name] = ndvi
        c = per_cell(ndvi, meta).merge(gap[["row", "col", "пропуск"]], on=["row", "col"])
        open_ = (c.low_frac >= 0.02) & (c.valid > 0.3)
        rows.append({"сезон": name, "сцен": n, "медиана NDVI": round(float(np.nanmedian(ndvi)), 3),
                     "пикселей NDVI<0.3, %": round(100 * float(np.nanmean(ndvi < THR)), 1),
                     "ячеек с открытым грунтом, %": round(100 * open_.mean(), 1),
                     "то же в пропуске мобилизации, %": round(100 * open_[c.пропуск].mean(), 1),
                     "покрытие съёмкой, %": round(100 * (c.valid > 0.3).mean(), 1)})
        print(rows[-1], flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "data/processed/s2_season_exposure.csv", index=False, encoding="utf-8-sig")
    print(t.to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(18, 6.5))
    for a, (name, nd) in zip(ax, maps.items()):
        im = a.imshow(nd, cmap="RdYlGn", vmin=0, vmax=0.8)
        a.set_title(f"NDVI, {name}", fontsize=13)
        a.set_xticks([])
        a.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.7, label="NDVI (меньше — меньше растительности)")
    fig.suptitle("Лист R-48-XI,XII: растительность по сезонам, Sentinel-2, медиана 2019–2025, 100 м", fontsize=14)
    out = outputs.png("s2_season_ndvi.png")
    mapstyle.save_fig(fig, out, dpi=100)
    print(f"Рисунок: {out}")


if __name__ == "__main__":
    main()
