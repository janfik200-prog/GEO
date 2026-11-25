"""Зона диафтореза (регрессивного метаморфизма) со скана ГГК-200 — канал О6 без спектров.

Зачем. О6 «диафторез» в предметной модели наблюдался только косвенно — по полосе
2.33 мкм ASTER (хлорит, эпидот, карбонат). Записка ГГК-1000/3 R-48 (с. 254, 318)
связывает единственное коренное золото у листа (пункты Меркю 5, Митя-Юряге,
россыпи Арбын, Уоран-Юряге) с Котуйкан-Монхолинской зоной диафтореза.

Где зона. На нашем листе R-48-XI,XII фундамент выходит узкими окнами, и
отдельного контура зоны на скане не видно (проверено по цвету и штриховке
25–26.11.2026). Зона откартирована на соседнем с юга листе R-48-XVII,XVIII:
«Нижний протерозой. Верхнеламуйкский комплекс повторно метаморфизованных пород
по метаморфическим и интрузивным образованиям архейского возраста» (PR1vl) —
полосы ССЗ простирания вокруг Котуйканского анортозитового массива; северный
конец подходит к южной рамке нашего листа у 106.5–106.7° в.д. и уходит под
рифей.

Что делается. Полигоны PR1vl выделяются по цвету заливки на привязанном скане
южного листа (медианный фильтр 9 px против линий и знаков; пороги подобраны по
образцу у подписи PR1vl, ±; ложные пятна в поле рифея на северо-западе листа
отброшены по положению), чистятся морфологией, переводятся в полигоны. Канал
для ячеек нашего листа — расстояние до ближайшего полигона PR1vl, м
(`diaph_dist_m`). Это расстояние до откартированного выхода, а не до
продолжения зоны под чехлом: куда она идёт под рифеем, скан не говорит.

Выход: `data/processed/diaphthorite_zone.gpkg` (полигоны, WGS 84) и
`data/processed/diaphthorite_channel.parquet` (row, col, diaph_dist_m).

Запуск из корня: ``python -m experiments.digitize_diaphthorites``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from affine import Affine
from PIL import Image, ImageFilter
from rasterio import features as rf
from scipy import ndimage
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cache_paths import GGK200  # noqa: E402
from src.anabar_inset import SHEET_CRS  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
SOUTH = GGK200 / "R-48-XVII_XVIII" / "r-48-xviixviiigeologicheskayakarta.tif"
GRID = ROOT / "data/processed/svity_section_grid.parquet"
OUT_G = ROOT / "data/processed/diaphthorite_zone.gpkg"
OUT_C = ROOT / "data/processed/diaphthorite_channel.parquet"
MIN_PX = 3000            # меньше — обрывки (≈ 0.5 км² при пикселе ~14×45 м)


def pr1vl_mask(rgb: np.ndarray) -> np.ndarray:
    """Заливка PR1vl: образец (240, 162, 198) против архея ARva (246, 192, 234)."""
    R, G, B = (rgb[..., i].astype(int) for i in range(3))
    m = (R >= 225) & (G >= 145) & (G <= 180) & (B >= 178) & (B <= 212) & (B - G >= 20) & (B - G <= 50)
    m = ndimage.binary_opening(m, iterations=2)
    return ndimage.binary_closing(m, iterations=4)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    im = Image.open(SOUTH)
    t = im.tag_v2
    dx, dy = t[33550][0], t[33550][1]
    x0, y0 = t[33922][3], t[33922][4]
    T = Affine(dx, 0, x0, 0, -dy, y0)
    med = np.asarray(im.convert("RGB").filter(ImageFilter.MedianFilter(9)))
    m = pr1vl_mask(med)
    lab, n = ndimage.label(m)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    keep = np.zeros_like(m)
    for i in np.where(sizes > MIN_PX)[0] + 1:
        r, c = ndimage.center_of_mass(lab == i)
        lon, lat = x0 + c * dx, y0 - r * dy
        if lon < 106.45 and lat > 70.5:       # поле рифея на северо-западе листа — не PR1vl
            continue
        keep |= lab == i
    polys = [shape(g) for g, v in rf.shapes(keep.astype(np.uint8), mask=keep, transform=T) if v == 1]
    z = gpd.GeoDataFrame({"тип": ["PR1vl повторно метаморфизованные породы (диафторез)"] * len(polys),
                          "источник": ["ГГК-200 R-48-XVII,XVIII, скан geokniga, цвет заливки"] * len(polys)},
                         geometry=polys, crs=4326)
    z = z[z.to_crs(SHEET_CRS).area > 2e5].reset_index(drop=True)
    z["площадь_км2"] = (z.to_crs(SHEET_CRS).area / 1e6).round(2)
    z.to_file(OUT_G, driver="GPKG")
    print(f"Полигонов PR1vl: {len(z)}, площадь {z['площадь_км2'].sum():.0f} км²")

    g = pd.read_parquet(GRID, columns=["row", "col", "x", "y"])
    u = z.to_crs(SHEET_CRS).union_all()
    pts = gpd.GeoSeries(gpd.points_from_xy(g.x, g.y), crs=SHEET_CRS)
    g["diaph_dist_m"] = pts.distance(u).to_numpy()
    g[["row", "col", "diaph_dist_m"]].to_parquet(OUT_C, index=False)
    d = g.diaph_dist_m / 1000
    print(f"Расстояние от ячеек листа до PR1vl, км: мин {d.min():.1f}, медиана {d.median():.1f}, "
          f"макс {d.max():.1f}; ближе 5 км — {(d < 5).mean():.0%}, ближе 10 км — {(d < 10).mean():.0%}")
    print(f"Полигоны: {OUT_G}\nКанал: {OUT_C}")


if __name__ == "__main__":
    main()
