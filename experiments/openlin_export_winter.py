"""Архив для геологов: зимний снимок Sentinel-2 всего листа Анабара, 10 м, GeoTIFF (Артур 02.12.2026).

Источник — композит, на котором работает Анфиса (ANZ4): datacache/s2_lowsun/composite/winter_anabar_10m_лист_родн.npz
(experiments/openlin_winter.py: каждая сцена нормирована медианой и разбросом, затем медиана по 12 сценам при солнце
ниже 10°). Карты сети в архив не входят (разметка 8 окон ещё не получена).
    python -m experiments.openlin_export_winter
"""
from __future__ import annotations

import csv
import re
import zipfile
from pathlib import Path

import numpy as np

SRC = Path("datacache/s2_lowsun/composite/winter_anabar_10m_лист_родн.npz")
DST = Path("outputs/для_передачи/2026-12-02_геологам_зимний_снимок_Анабар")
OUT = DST / "_сборка"                     # файлы собираются здесь; в папке передачи остаётся только архив
PFX = "Анабар_зима_S2_10м"


def _u8(a, valid, q=(1, 99)):
    """Растяжка 1–99 % в 1…255; 0 — нет данных."""
    lo, hi = np.percentile(a[valid], q)
    out = np.clip((a - lo) / (hi - lo) * 254 + 1, 1, 255).astype("uint8")
    out[~valid] = 0
    return out, float(lo), float(hi)


def _tif(path, a, z, nodata=0, desc=""):
    import rasterio
    from rasterio.transform import from_origin
    tr = from_origin(float(z["x0"]), float(z["y_top"]), float(z["res_m"]), float(z["res_m"]))
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype=a.dtype,
                       crs=f"EPSG:{int(z['epsg'])}", transform=tr, nodata=nodata, compress="deflate", predictor=2,
                       tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER") as d:
        d.write(a, 1)
        d.set_band_description(1, desc)
        d.build_overviews([2, 4, 8, 16, 32], rasterio.enums.Resampling.average)
        d.update_tags(ns="rio_overview", resampling="average")


def main():
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(SRC)
    valid = (z["count"] > 0) & np.isfinite(z["shade"])
    rng = {}
    for key, name, desc in (("shade", "тени", "тени от рельефа: B04 минус яркость поверхности (сглаживание 2 км)"),
                            ("B04", "B04_красный", "B04 красный, 665 нм"),
                            ("B08", "B08_ближний_ИК", "B08 ближний ИК, 842 нм")):
        a, lo, hi = _u8(z[key].astype("float32"), valid)
        rng[name] = (lo, hi)
        _tif(OUT / f"{PFX}_{name}.tif", a, z, desc=desc)
        print(name, "ok", flush=True)
    cnt = np.where(valid, z["count"], 0).astype("uint8")
    _tif(OUT / f"{PFX}_число_сцен.tif", cnt, z, desc="число сцен в медиане")
    # обзор
    sh = _u8(z["shade"].astype("float32"), valid)[0]
    Image.fromarray(sh[::8, ::8]).save(OUT / f"{PFX}_обзор_80м.jpg", quality=90)
    # сцены
    rows = []
    for s, el, az in zip(z["scenes"], z["sun"], z["azimuth"]):
        m = re.match(r"(S2[AB])_MSIL2A_(\d{8})T\d+_R(\d+)_T(\w+)_", str(s))
        d = m.group(2)
        rows.append((str(s), m.group(1), f"{d[6:8]}.{d[4:6]}.{d[:4]}", m.group(4), f"{el:.1f}", f"{az:.0f}"))
    with open(OUT / "сцены.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(("сцена", "спутник", "дата", "квадрат", "высота солнца, °", "азимут солнца, °"))
        w.writerows(rows)
    H, W = valid.shape
    el = np.asarray(z["sun"], float); az = np.asarray(z["azimuth"], float)
    txt = f"""Зимний снимок Sentinel-2 всего листа Анабара (R-48-XI,XII), 10 м

Что это. Медиана {len(rows)} зимних сцен Sentinel-2 (уровень L2A), снятых при низком солнце: высота
{el.min():.1f}–{el.max():.1f}°, азимут {az.min():.0f}–{az.max():.0f}° (солнце с юга). При таком освещении микрорельеф
даёт тени, и уступы, ложбины, бровки видны лучше, чем на летних снимках. Сцены с одинаковым освещением
складываются, поэтому тени не гасят друг друга, а облака, шум и перемёты снега — гасятся.
Это тот же снимок, на котором работает Анфиса. Карт сети в архиве нет.

Файлы (GeoTIFF, 1 канал, 8 бит, 0 — нет данных, сжатие deflate, с обзорными уровнями):
  {PFX}_тени.tif          — главный слой: красный канал за вычетом собственной яркости поверхности
                             (сглаживание 2 км). Остаются только тени и свет от склонов.
  {PFX}_B04_красный.tif   — красный канал, 665 нм, как есть.
  {PFX}_B08_ближний_ИК.tif — ближний ИК, 842 нм.
  {PFX}_число_сцен.tif    — сколько сцен попало в медиану в каждой клетке ({int(cnt[valid].min())}–{int(cnt.max())}).
  {PFX}_обзор_80м.jpg     — обзор слоя «тени» с шагом 80 м, без привязки.
  сцены.csv               — список сцен: дата, квадрат, высота и азимут солнца.

Привязка: WGS 84 / UTM зона 47N (EPSG:{int(z['epsg'])}), шаг 10 м, {W} × {H} клеток
(≈ {W * 0.01:.0f} × {H * 0.01:.0f} км), левый верхний угол X = {float(z['x0']):.1f}, Y = {float(z['y_top']):.1f}.

Значения — не отражение, а относительная яркость: каждая сцена перед медианой приведена к медиане 0 и
единичному разбросу, затем растянута в 1…255 по 1-му и 99-му процентилям листа. Сравнивать можно светлее /
темнее, абсолютных коэффициентов отражения здесь нет.

Ограничения.
  • Солнце всегда с юга: структуры, идущие строго север — юг, тенью почти не выражаются.
  • Зима: снег сглаживает мелкий рельеф, яркие пятна — снежники и надувы.
  • Швы между сценами в основном сглажены медианой, но на краях квадратов возможны ступеньки яркости.

Источник данных: Copernicus Sentinel-2 (ESA), открытые данные; получены через Microsoft Planetary Computer.
Подготовлено 02.12.2026.
"""
    (OUT / "ПРОЧТИ.txt").write_text(txt, encoding="utf-8-sig")
    zp = DST / "Анабар_зимний_снимок_S2_10м.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as zf:     # tif уже сжаты
        for p in sorted(OUT.iterdir()):
            if p != zp:
                zf.write(p, f"Анабар_зимний_снимок/{p.name}")
    with zipfile.ZipFile(zp) as zf:                                # архив читается целиком — только потом убрать сборку
        assert zf.testzip() is None and len(zf.namelist()) == len(list(OUT.iterdir()))
    import shutil
    shutil.rmtree(OUT)
    print(zp, f"{zp.stat().st_size / 1e6:.0f} МБ")


if __name__ == "__main__":
    main()
