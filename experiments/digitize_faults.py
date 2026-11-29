"""Разломы с геологической карты ГГК-200 R-48-XI,XII — свои каналы О1 для обеих веток.

Зачем. Звено «путь» в обеих картах держится на линеаментах по рельефу (ветка А)
и на разломных зонах ВНИГНИ — коридорах по ~2000 км² (ветка Б, ⚠). На самой
геологической карте разломы показаны линиями: «тектонические контакты
достоверные и предполагаемые» и «разрывы без смещения горных пород» — это
наблюдение съёмщиков, его в модели не было. Для ветки Б это дополнение к зонам
ВНИГНИ (где в зоне реальные разломы и их узлы), для ветки А — вторая,
независимая от рельефа опора пути.

Как выделено (привязанный GeoTIFF geokniga, WGS 84):
* скан растягивается по вертикали до квадратного пикселя (исходный ~14×45 м);
* разломы на скане — толстые тёмные линии, границы свит — тонкие: маска
  «тёмное» (R+G+B < 330) после эрозии по горизонтали 1×3 (толщина ≥ 3 пикс.),
  после растяжения ещё и по вертикали;
* прямые отрезки — вероятностное преобразование Хафа (длина ≥ 1.2 км, разрыв ≤
  200 м); отрезок засчитывается, если не меньше `MIN_ON` его пикселей лежит на
  маске (иначе это цепочка надписей и знаков);
* отрезки на рамке и километровой сетке отброшены (сетка тонкая, но на
  пересечениях с толстыми линиями даёт ложные куски);
* близкие параллельные отрезки (одна линия, распознанная дважды) сливаются при
  растеризации.

Каналы на ячейки 500 м (`data/processed/ggk_faults_channels.parquet`):
`gf_dist_m` — расстояние до разлома; `gf_dens` — длина разломов в круге 2 км,
км/км²; `gf_node_dist_m` — расстояние до пересечения разломов разных
направлений (угол > 30°); `gf_nw` — доля длины СЗ-простирания (290–340°) в
круге 2 км.

Проверка: сверка с разломными зонами ВНИГНИ (доля длины внутри зон) и с
линеаментами по рельефу (доля длины ближе 500 м к линеаменту вне долин).

Запуск из корня: ``python -m experiments.digitize_faults``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from shapely.geometry import LineString, Point
from skimage.transform import probabilistic_hough_line

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cache_paths import GGK200  # noqa: E402
from src.anabar_inset import SHEET_CRS  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
TIF = GGK200 / "R-48-XI_XII" / "r-48-xixiigeologicheskayakarta.tif"
GRID = ROOT / "data/processed/svity_section_grid.parquet"
OUT_G = ROOT / "data/processed/ggk_faults.gpkg"
OUT_C = ROOT / "data/processed/ggk_faults_channels.parquet"
MIN_LEN_M, GAP_M, MIN_ON = 1200.0, 200.0, 0.8
BASE_GAP_M = 60.0


def main(dark_thr: int = 330, min_len_m: float = MIN_LEN_M, min_on: float = MIN_ON,
         out_g: Path = OUT_G, out_c: Path = OUT_C, clean: bool = True) -> None:
    """Параметры — для проверки устойчивости (`experiments/gmo_faults_stability.py`)."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    im = Image.open(TIF)
    t = im.tag_v2
    dx, dy, x0, y0 = t[33550][0], t[33550][1], t[33922][3], t[33922][4]
    lat0 = y0 - im.height * dy / 2
    px_x = dx * 111_320 * np.cos(np.radians(lat0))      # м на пиксель по x
    k = dy * 111_320 / px_x                               # во сколько растянуть по y
    big = im.convert("RGB").resize((im.width, int(round(im.height * k))), Image.BILINEAR)
    a = np.asarray(big).astype(int)
    dark = a.sum(axis=2) < dark_thr
    thick = ndimage.binary_erosion(dark, structure=np.ones((3, 3)))
    thick = ndimage.binary_dilation(thick, structure=np.ones((3, 3)))
    # рамка
    thick[:15, :] = thick[-15:, :] = False
    thick[:, :15] = thick[:, -15:] = False
    L = int(min_len_m / px_x)
    G = int(GAP_M / px_x)
    segs = probabilistic_hough_line(thick, threshold=10, line_length=L, line_gap=G, rng=7)
    # Чистка (29.11.2026, по просмотру наложения на скан): ложные отрезки дают
    # (1) край тёмно-зелёной заливки кембрия — отрезок идёт по зелёному фону;
    # (2) штриховка гнейсов фундамента — короткие штрихи одного направления,
    #     которые Хаф сшивает через промежутки: у такого отрезка длинные
    #     разрывы на маске. Настоящий разлом сплошной или пунктир с короткими
    #     разрывами, поэтому в фундаменте (заливка с синим выше красного —
    #     малиновые тона архея) требуется наибольший разрыв ≤ `BASE_GAP_M`.
    R, Gc, B = a[..., 0], a[..., 1], a[..., 2]
    # доля зелёного в полосе ~200 м вокруг отрезка: край заливки кембрия даёт ~0.5
    green = ndimage.uniform_filter((Gc > R + 5).astype(float), 15)
    base = ndimage.uniform_filter(((B > Gc + 25) & (R > 180)).astype(float), 25) > 0.4
    keep, dropped = [], {"кембрий (зелёный фон)": 0, "штриховка фундамента": 0}
    for (c0, r0), (c1, r1) in segs:
        n = int(max(abs(c1 - c0), abs(r1 - r0))) + 1
        cc = np.linspace(c0, c1, n).round().astype(int)
        rr = np.linspace(r0, r1, n).round().astype(int)
        on = thick[rr, cc]
        if on.mean() < min_on:
            continue
        if abs(r1 - r0) < 2 or abs(c1 - c0) < 2:      # строго по сетке — вероятно, сетка
            continue
        if clean:
            if green[rr, cc].mean() > 0.3:
                dropped["кембрий (зелёный фон)"] += 1
                continue
            if base[rr, cc].mean() > 0.5:
                off = np.diff(np.r_[0, (~on).astype(int), 0])
                runs = np.flatnonzero(off == -1) - np.flatnonzero(off == 1)
                if runs.size and runs.max() * px_x > BASE_GAP_M:
                    dropped["штриховка фундамента"] += 1
                    continue
        keep.append(((c0, r0), (c1, r1)))
    print("Отброшено чисткой:", dropped)
    dyb = dy / k
    lines = [LineString([(x0 + c0 * dx, y0 - r0 * dyb), (x0 + c1 * dx, y0 - r1 * dyb)])
             for (c0, r0), (c1, r1) in keep]
    f = gpd.GeoDataFrame({"источник": ["ГГК-200 R-48-XI,XII, скан, толстые тёмные линии"] * len(lines)},
                         geometry=lines, crs=4326).to_crs(SHEET_CRS)
    az = np.degrees(np.arctan2([g.coords[1][0] - g.coords[0][0] for g in f.geometry],
                               [g.coords[1][1] - g.coords[0][1] for g in f.geometry])) % 180
    f["азимут"] = az.round(0)
    f["длина_м"] = f.length.round(0)
    f.to_crs(4326).to_file(out_g, driver="GPKG")
    print(f"Отрезков Хафа {len(segs)}, на маске {len(keep)}; длина {f.length.sum() / 1000:.0f} км")
    hist = np.histogram((az + 0) % 180, bins=[0, 30, 60, 90, 120, 150, 180], weights=f.length)[0]
    print("Длина по азимутам 0–30–60–90–120–150–180°, %:", (100 * hist / hist.sum()).round(0))

    # узлы: пересечения отрезков с разницей направлений > 30°
    tree = f.sindex
    nodes = []
    geoms = f.geometry.to_list()
    for i, g in enumerate(geoms):
        for j in tree.query(g, predicate="intersects"):
            if j <= i:
                continue
            d = abs(az[i] - az[j]) % 180
            if min(d, 180 - d) > 30:
                p = g.intersection(geoms[j])
                if p.geom_type == "Point":
                    nodes.append(p)
    print(f"Узлов пересечения: {len(nodes)}")

    g = pd.read_parquet(GRID, columns=["row", "col", "x", "y"])
    P = gpd.GeoSeries(gpd.points_from_xy(g.x, g.y), crs=SHEET_CRS)
    U = f.union_all()
    out = g[["row", "col"]].copy()
    out["gf_dist_m"] = P.distance(U).to_numpy()
    nw = f[(f.азимут >= 110) & (f.азимут <= 160)].union_all()      # 290–340° = 110–160° по модулю 180
    buf = P.buffer(2000)
    lens = np.array([U.intersection(b).length for b in buf])
    lnw = np.array([nw.intersection(b).length for b in buf])
    out["gf_dens"] = lens / 1000 / (np.pi * 4)
    out["gf_nw"] = np.where(lens > 0, lnw / np.maximum(lens, 1), np.nan)
    out["gf_node_dist_m"] = P.distance(gpd.GeoSeries(nodes, crs=SHEET_CRS).union_all()).to_numpy() if nodes else np.nan
    out.to_parquet(out_c, index=False)

    zones = pd.concat([gpd.read_file(ROOT / f"data/Gis-integro/shp_dbf/{n}.shp")
                       for n in ("glub_raz_nw", "glub_r_nw")]).set_crs(SHEET_CRS, allow_override=True).union_all()
    print(f"Длина разломов внутри разломных зон ВНИГНИ: {f.intersection(zones).length.sum() / f.length.sum():.0%} "
          f"(зоны занимают {zones.area / gpd.read_file(ROOT / 'data/processed/svita_labeled.gpkg').to_crs(SHEET_CRS).union_all().envelope.area:.0%} листа)")
    print(out.describe().round(2).to_string())
    print(f"Слой: {OUT_G}\nКаналы: {OUT_C}")


if __name__ == "__main__":
    main()
