"""Коры выветривания и интрузии со скана ГГК-200 R-48-XI,XII — свои каналы О10 и О4.

Зачем. В варианте А у О10 (коры) и О4 (интрузии, кроме магнитных тел) своих
каналов не было — только слои формулы ВНИГНИ (⚠): линии кор `kory` и буферы
даек `dayki_buf`. Здесь те же геологические тела сняты с самой геологической
карты, с разделением, которого в слоях формулы нет.

Коры. Легенда: «Кора выветривания на ультраметагенных образованиях архея –
нижнего протерозоя и её возраст» — знак с подписью PR1-2 у контакта рифея с
фундаментом (мощность до 15 м по колонке; на карте — отрезки контакта).
Положения подписей сняты вручную по увеличенным фрагментам (26.11.2026); кора —
отрезки контакта фундамент–рифей в пределах `CRUST_R` от подписи. Сверка со
слоем формулы: линии `kory` идут ещё по участкам контакта, где на ГГК-200 знака
коры нет (например, у р. Тугуттур, проверено по скану), — у формулы источник
шире геологической карты листа.

Интрузии (по цвету скана и разметке свит):
* дайки — тонкие зелёные линии (G > R+25 и G > B+25; реки — сине-зелёные, отсеяны):
  в легенде так показаны и позднепермские–раннетриасовые долериты βP2–T1, и
  позднепротерозойские диабазы νβ¹PR3 (силлы и дайки) — по цвету не различимы,
  по подписям на листе линии в основном βP2–T1;
* тела позднепротерозойских диабазов (силлы, штоки) — зелёные заливки вне
  кембрия;
* раннепротерозойские граниты γ1PR1 — красная заливка (одно тело на северо-
  востоке у рамки).
Архейские перидотиты νAR на листе — точки меньше ячейки, не сняты.

Каналы на ячейки 500 м: `crust_dist_m`, `dyke_dist_m`, `dyke_dens` (длина даек
в радиусе 2 км, км/км²), `sill_dist_m`, `granite_dist_m`.

Выход: `data/processed/crusts_intrusions.gpkg` (слои crust, dyke, sill, granite)
и `data/processed/crusts_intrusions_channels.parquet`.

Запуск из корня: ``python -m experiments.digitize_crusts_intrusions``.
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
from shapely.geometry import LineString, Point, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cache_paths import GGK200  # noqa: E402
from src.anabar_inset import SHEET_CRS  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
TIF = GGK200 / "R-48-XI_XII" / "r-48-xixiigeologicheskayakarta.tif"
SVITY = ROOT / "data/processed/svita_labeled.gpkg"
GRID = ROOT / "data/processed/svity_section_grid.parquet"
OUT_G = ROOT / "data/processed/crusts_intrusions.gpkg"
OUT_C = ROOT / "data/processed/crusts_intrusions_channels.parquet"
CRUST_R = 2000.0
#: подписи коры PR1-2 — пиксели GeoTIFF (x, y), сняты вручную
CRUST_LABELS = [(4853, 909), (4823, 969), (4447, 1189), (1763, 1594), (2437, 1579), (3269, 1599)]
RIF = ("ильинская", "бурдурская", "лабастахская", "усть-ильинская", "котуйканская", "юсмастахская")


def to_lines(mask: np.ndarray, T: Affine) -> gpd.GeoSeries:
    """Скелет маски линий → отрезки между соседними пикселями скелета (упрощённо — контуры)."""
    polys = [shape(g) for g, v in rf.shapes(mask.astype(np.uint8), mask=mask, transform=T) if v == 1]
    return gpd.GeoSeries(polys, crs=4326)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    im = Image.open(TIF).convert("RGB")
    t = Image.open(TIF).tag_v2
    dx, dy, x0, y0 = t[33550][0], t[33550][1], t[33922][3], t[33922][4]
    T = Affine(dx, 0, x0, 0, -dy, y0)
    a = np.asarray(im).astype(int)
    med = np.asarray(im.filter(ImageFilter.MedianFilter(9))).astype(int)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    Rm, Gm, Bm = med[..., 0], med[..., 1], med[..., 2]

    sv = gpd.read_file(SVITY).to_crs(4326)
    camb = rf.rasterize([(g, 1) for g in sv[sv.svita.str.startswith("кембрий")].geometry.buffer(0.003)],
                        out_shape=R.shape, transform=T).astype(bool)

    dyke = (G > R + 25) & (G > B + 25)
    sill = ndimage.binary_opening((Gm > Rm + 20) & ~camb, iterations=2)
    lab, n = ndimage.label(sill)
    sz = ndimage.sum(sill, lab, range(1, n + 1))
    sill = np.isin(lab, 1 + np.where(sz > 200)[0])
    dyke &= ~ndimage.binary_dilation(sill, iterations=3) & ~camb
    granite = ndimage.binary_opening((Rm > 200) & (Gm < 110) & (Bm < 150), iterations=1)

    layers = {}
    for name, m in (("dyke", dyke), ("sill", sill), ("granite", granite)):
        s = to_lines(m, T).to_crs(SHEET_CRS)
        s = s[s.area > (2e3 if name == "dyke" else 5e4)]
        layers[name] = gpd.GeoDataFrame({"тип": [name] * len(s)}, geometry=s.values, crs=SHEET_CRS)

    # коры: контакт фундамент–рифей у подписей PR1-2
    base = sv[sv.svita == "архей и нижний протерозой"].to_crs(SHEET_CRS).union_all()
    rif = sv[sv.svita.isin(RIF)].to_crs(SHEET_CRS).union_all()
    contact = base.boundary.intersection(rif.buffer(150))
    pts = gpd.GeoSeries([Point(x0 + px * dx, y0 - py * dy) for px, py in CRUST_LABELS], crs=4326).to_crs(SHEET_CRS)
    crust = contact.intersection(unary_union(list(pts.buffer(CRUST_R))))
    layers["crust"] = gpd.GeoDataFrame({"тип": ["кора PR1-2"]}, geometry=[crust], crs=SHEET_CRS)
    for name, g in layers.items():
        g.to_crs(4326).to_file(OUT_G, layer=name, driver="GPKG")

    g = pd.read_parquet(GRID, columns=["row", "col", "x", "y"])
    P = gpd.GeoSeries(gpd.points_from_xy(g.x, g.y), crs=SHEET_CRS)
    out = g[["row", "col"]].copy()
    for name, col in (("crust", "crust_dist_m"), ("dyke", "dyke_dist_m"), ("sill", "sill_dist_m"),
                      ("granite", "granite_dist_m")):
        out[col] = P.distance(layers[name].union_all()).to_numpy()
    # плотность даек: площадь пикселей даек в круге 2 км → длина (ширина линии ≈ 2 пикселя)
    dk = layers["dyke"].union_all()
    out["dyke_dens"] = [dk.intersection(p.buffer(2000)).area for p in P]
    out["dyke_dens"] = out.dyke_dens / (2 * 30.0) / 1000 / (np.pi * 4)     # км на км²
    out.to_parquet(OUT_C, index=False)

    k = gpd.read_file(ROOT / "data/Gis-integro/shp_dbf/kory.shp").set_crs(SHEET_CRS, allow_override=True)
    ours = layers["crust"].union_all()
    kl = k.length.sum()
    near = k.intersection(ours.buffer(500)).length.sum()
    print(f"Кора: длина по ГГК-200 {ours.length / 1000:.1f} км; у формулы {kl / 1000:.1f} км, "
          f"из них в 500 м от нашей {near / kl:.0%}")
    db = gpd.read_file(ROOT / "data/Gis-integro/shp_dbf/dayki_buf.shp").set_crs(SHEET_CRS, allow_override=True)
    inside = layers["dyke"].union_all().intersection(db.union_all()).area / layers["dyke"].union_all().area
    print(f"Дайки: пикселей-линий {len(layers['dyke'])} фрагментов; внутри буферов формулы {inside:.0%}")
    print(f"Тела диабазов: {len(layers['sill'])}, площадь {layers['sill'].area.sum() / 1e6:.1f} км²; "
          f"граниты: {layers['granite'].area.sum() / 1e6:.1f} км²")
    print(out.describe().round(0).to_string())
    print(f"Слои: {OUT_G}\nКаналы: {OUT_C}")


if __name__ == "__main__":
    main()
