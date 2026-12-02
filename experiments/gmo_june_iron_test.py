"""Ветка Б: июньское окисное железо (Sentinel-2 b04/b02) там, где летом закрыто.

Зачем. Звено «мобилизация» не наблюдается там, где летом сплошная тундра.
Июнь открывает грунт в 6 раз чаще (`experiments/s2_season_exposure.py`),
но сверка индексов (`experiments/s2_june_spectra_check.py`, 30.11.2026)
пропустила только окисное железо b04/b02: глинистый и закисные индексы на
открытом только в июне грунте сдвинуты так, как их сдвигает ветошь.

Что делается. Канал `s2_iron_ox` (критерий К16) остаётся летним везде, где он
есть. В ячейках 500 м, где летнего значения нет (маска обнажённости), берётся
июньское: среднее b04/b02 по пикселям 100 м с июньским NDVI < порога, если
таких пикселей в ячейке не меньше доли `MIN_OPEN`. Июньская шкала приводится
к летней квантильным сопоставлением по ячейкам, где есть оба значения.

Записано до расчёта:
1. Июнь видит то же, что лето, и на уровне ячеек: в ячейках с обоими
   значениями ρ ≥ 0.6.
2. Устойчивость к своим настройкам: порог NDVI 0.25 / 0.3 / 0.35 и доля
   открытых пикселей 2 % / 5 % — между собой ρ ≥ 0.9 и верхние 20 %
   совпадают ≥ 70 % (опорный — 0.3 и 2 %).
3. Покрытие звена «мобилизация» растёт.
Прошло всё — июнь можно брать в рабочую ветку Б. Сходство с картой ВНИГНИ —
справочно.

Выход: `data/processed/june_iron_test_b.csv`.

Запуск из корня: ``python -X utf8 -u -m experiments.gmo_june_iron_test``.
"""
from __future__ import annotations

import contextlib
import importlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.gmo_k14_variants import compare, orient, to_grid, vnigni_rho  # noqa: E402

ARGV = ["--v0-8", "--вариант-б"]
NPZ = ROOT / "data/processed/s2_june_composite.npz"
RHO_MIN, TOP_MIN = 0.9, 0.70


class _Quiet(io.StringIO):
    def reconfigure(self, **_):
        pass


def june_cells(h, w, thr, min_open):
    z = np.load(NPZ)
    b02, b04, b8a = z["jun_b02"], z["jun_b04"], z["jun_b8a"]
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (b8a - b04) / (b8a + b04)
        ratio = b04 / b02
    k = 5
    cut = lambda a: a[:h * k, :w * k].reshape(h, k, w, k)  # noqa: E731
    nd, ra = cut(ndvi), cut(ratio)
    open_ = np.isfinite(nd) & (nd < thr) & np.isfinite(ra)
    frac = open_.mean(axis=(1, 3))
    with np.errstate(invalid="ignore"):
        val = np.where(open_, ra, 0).sum(axis=(1, 3)) / open_.sum(axis=(1, 3))
    return np.where(frac >= min_open, val, np.nan)


def quantile_map(x, ref_x, ref_y):
    q = np.linspace(0, 1, 101)
    return np.interp(x, np.nanquantile(ref_x, q), np.nanquantile(ref_y, q))


def build(thr=None, min_open=None):
    km = importlib.reload(importlib.import_module("experiments.gmo_knowledge_map_v0"))
    km.configure(list(ARGV))
    with contextlib.redirect_stdout(_Quiet()):
        df = km.load()
    info = {}
    if thr is not None:
        h, w = int(df.row.max()) + 1, int(df.col.max()) + 1
        j = june_cells(h, w, thr, min_open)[df.row, df.col]
        s = df.s2_iron_ox.to_numpy()
        both = np.isfinite(j) & np.isfinite(s)
        info["ρ июнь–лето по ячейкам"] = round(spearmanr(j[both], s[both]).statistic, 3)
        info["ячеек с обоими"] = int(both.sum())
        jm = quantile_map(j, j[both], s[both])
        add = np.isnan(s) & np.isfinite(jm)
        info["ячеек добавлено июнем"] = int(add.sum())
        df["s2_iron_ox"] = df.s2_iron_ox.astype(float)
        df.loc[add, "s2_iron_ox"] = jm[add]
    with contextlib.redirect_stdout(_Quiet()):
        return km.build(df), info


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    base, _ = build()
    runs = {"v0.8 Б (база)": (base, {})}
    for thr, mo in ((0.3, 0.02), (0.25, 0.02), (0.35, 0.02), (0.3, 0.05)):
        runs[f"июнь: NDVI<{thr}, открыто ≥{mo:.0%}"] = build(thr, mo)
        print(f"  {thr} {mo}", runs[f'июнь: NDVI<{thr}, открыто ≥{mo:.0%}'][1], flush=True)
    ref = runs["июнь: NDVI<0.3, открыто ≥2%"][0]
    rows = []
    for name, (m, info) in runs.items():
        rb, tb = compare(m.итог, base.итог)
        rr, tr = compare(m.итог, ref.итог)
        rows.append({"вариант": name, **info,
                     "мобилизация наблюдается, %": round(100 * m["звено М мобилизация"].notna().mean(), 1),
                     "СЗ, %": round(orient(to_grid(m, m.итог.rank(pct=True)))[3]),
                     "ρ с базой": round(rb, 3), "верх 20 % с базой": f"{tb:.0%}",
                     "ρ с опорным июнем": round(rr, 3), "верх 20 % с опорным": f"{tr:.0%}",
                     "устойчиво к настройкам": "да" if rr >= RHO_MIN and tr >= TOP_MIN else "нет",
                     "ρ с ВНИГНИ (справочно)": round(vnigni_rho(m), 3)})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(ROOT / "data/processed/june_iron_test_b.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
