"""Продолжение зоны диафтореза под рифеем — по гравитационному и магнитному полям.

Зачем. Зона диафтореза (PR1vl, Котуйкан-Монхолинская) откартирована только на
южном листе R-48-XVII,XVIII (`experiments/digitize_diaphthorites.py`) и
подходит к нашему листу у 106.5–106.7° в.д.; дальше она под рифеем, и канал
«расстояние до зоны» работал только в юго-западном углу листа. Записка
ГГК-1000/3 R-48: Котуйкан-Монхолинская зона «задаёт магнитные и гравитационные
минимумы». Здесь проверяется, есть ли такой минимум у зоны на южном листе, и
прослеживается ли он к северо-западу под наш лист.

Данные: сетки организации 500 м (`data/SBORKA_DOP/geotiff/grav_mag__*.tif`,
СК листа) — остаточное гравитационное поле `gr_ost_35`, магнитное `mg_all`
(у магнитного поля есть пропуски). Обе сетки сглажены гауссом σ = 1 км.

Правило, записанное до расчёта: продолжение зоны — область минимума,
**связная** с откартированной зоной (одна связная компонента ниже порога,
пересекающая полигоны PR1vl): гравитационное поле ниже −1 мГал (уровень зоны:
среднее −0.77, кольцо 1.5–8 км вокруг −0.26). Магнитный минимум (ниже −1)
— подтверждение: ячейки, где оба минимума, — «уверенно», где только
гравитационный — «по гравике». Связность не даёт засчитать посторонние
минимумы, но и не доказывает, что это та же зона: минимум может давать и
другое лёгкое или немагнитное тело под чехлом. Это кандидат, а не карта.

Выход: `data/processed/diaphthorite_trace.gpkg` (полигоны продолжения) и
колонка `diaph_trace_dist_m` в `data/processed/diaphthorite_channel.parquet`
(расстояние до зоны или её продолжения).

Запуск из корня: ``python -m experiments.diaphthorite_field_trace``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from affine import Affine  # noqa: E402
from PIL import Image  # noqa: E402
from rasterio import features as rf  # noqa: E402
from scipy import ndimage  # noqa: E402
from shapely.geometry import shape  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import mapstyle, outputs  # noqa: E402
from src.anabar_inset import SHEET_CRS  # noqa: E402

D = ROOT / "data/SBORKA_DOP/geotiff"
T = Affine(500, 0, 461054, 0, -500, 7921240)
ZONE = ROOT / "data/processed/diaphthorite_zone.gpkg"
CH = ROOT / "data/processed/diaphthorite_channel.parquet"
GRID = ROOT / "data/processed/svity_section_grid.parquet"
OUT_G = ROOT / "data/processed/diaphthorite_trace.gpkg"
GR_T, MG_T = -1.0, -1.0


def field(name: str) -> np.ndarray:
    v = np.asarray(Image.open(D / f"grav_mag__{name}.tif")).astype(float)
    v[np.abs(v) > 1e30] = np.nan
    return v


def connected_low(v: np.ndarray, thr: float, seed: np.ndarray) -> np.ndarray:
    ok = np.isfinite(v)
    s = ndimage.gaussian_filter(np.nan_to_num(v), 2)
    low = (s < thr) & ok
    lab, _ = ndimage.label(low)
    ids = np.unique(lab[seed & low])
    return np.isin(lab, ids[ids > 0])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    gr, mg = field("gr_ost_35"), field("mg_all")
    z = gpd.read_file(ZONE).to_crs(SHEET_CRS)
    sv = gpd.read_file(ROOT / "data/processed/svita_labeled.gpkg").to_crs(SHEET_CRS)
    frame = sv.union_all().envelope
    inz = rf.rasterize([(g, 1) for g in z.geometry], out_shape=gr.shape, transform=T).astype(bool)
    sheet = rf.rasterize([(frame, 1)], out_shape=gr.shape, transform=T).astype(bool)
    g_low = connected_low(gr, GR_T, inz)
    m_low = connected_low(mg, MG_T, inz)
    cls = np.zeros(gr.shape, np.uint8)
    cls[g_low] = 1
    cls[g_low & m_low] = 2
    cls[~sheet] = 0                                   # продолжение — только на нашем листе
    print(f"Продолжение на листе: по гравике {(cls >= 1).sum() * 0.25:.0f} км² "
          f"({(cls >= 1).sum() / sheet.sum():.0%} листа), из них с магнитным минимумом "
          f"{(cls == 2).sum() * 0.25:.0f} км²")
    polys = [(shape(g), int(v)) for g, v in rf.shapes(cls, mask=cls > 0, transform=T)]
    tr = gpd.GeoDataFrame({"класс": ["уверенно (гравика и магнитка)" if v == 2 else "по гравике"
                                     for _, v in polys]},
                          geometry=[p for p, _ in polys], crs=SHEET_CRS)
    tr.to_crs(4326).to_file(OUT_G, driver="GPKG")

    g = pd.read_parquet(GRID, columns=["row", "col", "x", "y"])
    P = gpd.GeoSeries(gpd.points_from_xy(g.x, g.y), crs=SHEET_CRS)
    both = z.union_all().union(tr.union_all())
    ch = pd.read_parquet(CH)[["row", "col", "diaph_dist_m"]]
    ch = ch.merge(g[["row", "col"]].assign(diaph_trace_dist_m=P.distance(both).to_numpy()), on=["row", "col"])
    ch.to_parquet(CH, index=False)
    for c in ("diaph_dist_m", "diaph_trace_dist_m"):
        print(f"{c}: ближе 5 км {(ch[c] < 5000).mean():.0%} листа, ближе 10 км {(ch[c] < 10000).mean():.0%}")

    ext = [461054, 461054 + gr.shape[1] * 500, 7921240 - gr.shape[0] * 500, 7921240]
    fig, ax = plt.subplots(1, 2, figsize=(16, 9))
    for a, v, t in ((ax[0], gr, "остаточное гравитационное поле (σ 35), мГал"), (ax[1], mg, "магнитное поле, нТл")):
        lo, hi = np.nanpercentile(v, [3, 97])
        im = a.imshow(v, extent=ext, cmap="RdBu_r", vmin=lo, vmax=hi)
        plt.colorbar(im, ax=a, shrink=0.6, label=t)
        z.boundary.plot(ax=a, color="k", lw=1)
        tr.boundary.plot(ax=a, color="lime", lw=1.6)
        gpd.GeoSeries([frame], crs=SHEET_CRS).boundary.plot(ax=a, color="m", lw=1.5)
        a.set_xlabel("X, м (СК листа)")
        a.set_ylabel("Y, м")
    ax[0].set_title("Остаточное гравитационное поле", fontsize=12)
    ax[1].set_title("Магнитное поле", fontsize=12)
    fig.suptitle("Чёрное — зона диафтореза PR1vl на южном листе R-48-XVII,XVIII; зелёное — её продолжение "
                 "под рифеем по минимуму полей (кандидат); рамка — лист R-48-XI,XII", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = outputs.png("diaphthorite_field_trace.png")
    mapstyle.save_fig(fig, out, dpi=90)
    print(f"Слой: {OUT_G}\nРисунок: {out}")


if __name__ == "__main__":
    main()
