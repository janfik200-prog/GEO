"""Элементы залегания с геологической карты ГГК-200 R-48-XI,XII — проверка наклона моноклинали.

Карта распределения свит по разрезу (`experiments/gmo_svity_section.py`) строит
кровлю фундамента по выходам свит и рельефу; падение рифея там выходит около
1° на северо-запад. На скане листа (привязанный GeoTIFF geokniga) есть знаки
залегания: «наклонные (2–3°)» и «пологие (до 2°)» с углом. Здесь они сняты
вручную по увеличенным фрагментам скана (26.11.2026): положение знака — по
центру знака в пикселях фрагмента, угол — по подписи; направление падения
записано только там, где стрелка читается однозначно. Угол «2-4°» — как
написан, для сравнения берётся середина.

Сравнение: наклон кровли фундамента в модели — плоскость, подогнанная по
`basement_elev` в окне 5 км вокруг знака (рифей согласен, поэтому наклон
подошвы = наклон слоёв).

Запуск из корня: ``python -m experiments.digitize_bedding``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.anabar_inset import SHEET_CRS  # noqa: E402

# привязка скана R-48-XI,XII (GeoTIFF geokniga, WGS 84)
DX, DY, X0, Y0 = 0.0004050813, 0.0004052407, 105.998, 71.333
TILE_W, TILE_H, STRETCH = 1230, 547, 2.2     # фрагменты 4×3, по вертикали ×2.2
GRID = ROOT / "data/processed/svity_section_grid.parquet"
OUT = ROOT / "data/processed/bedding_ggk200.csv"

#: (фрагмент «строка столбец», x, y во фрагменте, угол мин, угол макс, падение °, примечание)
SIGNS = [
    ("00", 150, 350, 5.0, 5.0, None, "у контакта кембрия, северо-запад листа"),
    ("00", 110, 380, 4.0, 4.0, None, "там же"),
    ("00", 245, 490, 2.0, 4.0, None, "там же"),
    ("02", 1160, 400, 0.0, 2.0, 315, "пологое, без цифры; стрелка на СЗ"),
    ("12", 585, 1190, 2.0, 2.0, None, ""),
    ("22", 1220, 190, 2.0, 2.0, 290, "стрелка на З-СЗ"),
    ("22", 490, 190, 3.0, 3.0, None, "цифра «3» без знака градуса — неуверенно"),
    ("22", 520, 735, 2.0, 4.0, None, ""),
    ("13", 480, 40, 2.0, 3.0, None, ""),
    ("13", 325, 1170, 3.0, 3.0, None, ""),
    ("20", 240, 510, 2.0, 2.0, 290, "стрелка на З-СЗ"),
    ("20", 685, 990, 1.5, 1.5, 315, "1°30′, стрелка на СЗ"),
    ("23", 215, 210, 2.0, 4.0, None, ""),
    ("23", 290, 340, 2.0, 3.0, None, ""),
]
#: скважины, отмеченные на карте (двойной кружок с номером)
BOREHOLES = [("02", 145, 135, "5"), ("02", 370, 130, "4"), ("02", 1120, 480, "2"), ("13", 365, 48, "3")]


def lonlat(tile: str, px: float, py: float) -> tuple[float, float]:
    i, j = int(tile[0]), int(tile[1])
    x, y = j * TILE_W + px, i * TILE_H + py / STRETCH
    return X0 + x * DX, Y0 - y * DY


def model_dip(g: pd.DataFrame, x: float, y: float, r: float = 5000.0) -> tuple[float, float, int]:
    w = g[(g.x - x) ** 2 + (g.y - y) ** 2 <= r * r].dropna(subset=["basement_elev"])
    if len(w) < 20:
        return np.nan, np.nan, len(w)
    A = np.c_[w.x - x, w.y - y, np.ones(len(w))]
    (a, b, _), *_ = np.linalg.lstsq(A, w.basement_elev, rcond=None)
    dip = np.degrees(np.arctan(np.hypot(a, b)))
    az = (np.degrees(np.arctan2(-a, -b)) + 360) % 360      # куда падает: против градиента
    return dip, az, len(w)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    g = pd.read_parquet(GRID, columns=["x", "y", "basement_elev", "reliab"])
    g = g[g.reliab == 1]
    rows = []
    for t, px, py, lo, hi, az, note in SIGNS:
        lon, lat = lonlat(t, px, py)
        p = gpd.GeoSeries(gpd.points_from_xy([lon], [lat]), crs=4326).to_crs(SHEET_CRS)[0]
        d, a, n = model_dip(g, p.x, p.y)
        rows.append({"долгота": round(lon, 4), "широта": round(lat, 4), "угол_карта": (lo + hi) / 2,
                     "угол_мин": lo, "угол_макс": hi, "падение_карта": az, "угол_модель": round(d, 2),
                     "падение_модель": round(a) if a == a else None, "ячеек": n, "примечание": note})
    t = pd.DataFrame(rows)
    t.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(t.to_string(index=False))
    ok = t.dropna(subset=["угол_модель"])
    print(f"\nЗнаков {len(t)}; угол по карте: медиана {t.угол_карта.median():.1f}°, "
          f"в модели: медиана {ok.угол_модель.median():.2f}°; модель положе в {(ok.угол_модель < ok.угол_мин).mean():.0%} точек")
    for b in BOREHOLES:
        print(f"скважина {b[3]}: {lonlat(*b[:3])[0]:.4f} в.д., {lonlat(*b[:3])[1]:.4f} с.ш.")
    print(f"Таблица: {OUT}")


if __name__ == "__main__":
    main()
