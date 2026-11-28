"""Устойчивость рабочей v0.7 к настройкам двух главных опор: подсвиты и кромки полей.

Разбор опор (26.11.2026): в верхних 20 % карты место накопления ветки А на
80 % ведут грубообломочные подсвиты (`experiments/coarse_facies_channel.py`),
источник обеих веток на 62–75 % — кромки гравитационного и магнитного полей
(`edge_distance` в `gmo_knowledge_map_v0.py`). Их собственные настройки в
прежних проверках не варьировались.

Записано до расчёта (порог тот же, что в `gmo_v03_stability.py`: ρ ≥ 0.9 с
базовой и верхние 20 % совпадают ≥ 70 %). Соседние значения:

Подсвиты (наша оценка по описанию колонки, не литература):
* доля il1 в ильинской 0.50 и 0.62 (по разрезам 0.56);
* ранги крупности «сжаты» (0.25 → 0.5, 0.5 → 0.625, 0.75 → 0.875) и
  «растянуты» (0.75 → 0.5, 0.5 → 0.25, 0.25 → 0);
* глубина, на которой вклад обнуляется, 300 и 700 м вместо 500;
* основание il1 (конгломерато-брекчии) — 10 % и 25 % мощности вместо 15 %.

Кромки полей (смена знака тилт-производной):
* тилт перед поиском кромок сглажен гауссом σ = 1 и 2 ячейки (0.5 и 1 км);
* кромкой считается только смена знака при |тилт| ≥ 0.05 по обе стороны
  (отсев шумовых смен около нуля);
* только гравитационное или только магнитное поле.

Обе ветки, рабочая v0.7.

Запуск из корня: ``python -X utf8 -u -m experiments.gmo_v07_supports_stability``.
"""
from __future__ import annotations

import contextlib
import importlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TOP, RHO_MIN, TOP_MIN = 0.2, 0.9, 0.70
TMP = ROOT / "data/processed/_sup_stab.parquet"


class _Quiet(io.StringIO):
    def reconfigure(self, **_):
        pass


def facies(il1=95 / 170, ranks=None, cut=500.0, base=0.15) -> Path:
    cf = importlib.reload(importlib.import_module("experiments.coarse_facies_channel"))
    br1, br2, br3 = cf.BR1, cf.BR2, cf.BR3
    iv = {"il": [(0.0, il1 * base, 1.0), (il1 * base, il1, 0.25), (il1, 1.0, 1.0)],
          "br": [(0.0, br1, 0.25), (br1, br1 + br2, 0.5), (br1 + br2, br1 + br2 + br3 * 2 / 3, 0.75),
                 (br1 + br2 + br3 * 2 / 3, 1.0, 0.25)],
          "lb": [(0.0, 0.2, 0.75), (0.2, 0.8, 0.25), (0.8, 1.0, 0.75)]}
    if ranks:
        iv = {k: [(a, b, ranks.get(w, w)) for a, b, w in v] for k, v in iv.items()}
    cf.INTERVALS, cf.CUT_M, cf.OUT = iv, cut, TMP
    with contextlib.redirect_stdout(_Quiet()):
        cf.main()
    return TMP


def edge_variant(km, sigma=0.0, thr=0.0, only=None):
    orig = km.edge_distance

    def ed(df, col):
        if only and not col.startswith(only):
            return pd.Series(np.nan, index=df.index)
        if sigma == 0 and thr == 0:
            return orig(df, col)
        nrow, ncol = int(df.row.max()) + 1, int(df.col.max()) + 1
        a = np.full((nrow, ncol), np.nan)
        a[df.row, df.col] = df[col]
        ok = np.isfinite(a)
        if sigma:
            w = ndimage.gaussian_filter(ok.astype(float), sigma)
            a = np.where(ok, ndimage.gaussian_filter(np.nan_to_num(a), sigma) / np.maximum(w, 1e-6), np.nan)
        s = np.where(np.abs(a) >= thr, np.sign(a), 0.0)
        edge = np.zeros_like(ok)
        for dr, dc in ((0, 1), (1, 0)):
            x, y = s[:nrow - dr, :ncol - dc], s[dr:, dc:]
            hit = (x * y) < 0
            edge[:nrow - dr, :ncol - dc] |= hit
            edge[dr:, dc:] |= hit
        d = ndimage.distance_transform_edt(~edge) * 500.0
        return pd.Series(d[df.row, df.col], index=df.index).where(df[col].notna())
    km.edge_distance = ed


def build(argv, fac: Path | None = None, **edge) -> pd.Series:
    km = importlib.reload(importlib.import_module("experiments.gmo_knowledge_map_v0"))
    if fac is not None:
        km.FACIES_CH = fac
    if edge:
        edge_variant(km, **edge)
    km.configure(argv)
    with contextlib.redirect_stdout(_Quiet()):
        return km.build(km.load()).итог


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    fac_set = [("il1 = 0.50 ильинской", dict(il1=0.50)), ("il1 = 0.62 ильинской", dict(il1=0.62)),
               ("ранги крупности сжаты", dict(ranks={0.25: 0.5, 0.5: 0.625, 0.75: 0.875})),
               ("ранги крупности растянуты", dict(ranks={0.75: 0.5, 0.5: 0.25, 0.25: 0.0})),
               ("обнуление на 300 м", dict(cut=300.0)), ("обнуление на 700 м", dict(cut=700.0)),
               ("основание il1 10 %", dict(base=0.10)), ("основание il1 25 %", dict(base=0.25))]
    edge_set = [("кромки: тилт сглажен 0.5 км", dict(sigma=1.0)), ("кромки: тилт сглажен 1 км", dict(sigma=2.0)),
                ("кромки: |тилт| ≥ 0.05", dict(thr=0.05)), ("кромки: только гравика", dict(only="pf_gr")),
                ("кромки: только магнитка", dict(only="pf_mag"))]
    rows = []
    for branch, argv in (("А", ["--v0-7"]), ("Б", ["--v0-7", "--вариант-б"])):
        base = build(argv)
        t0 = base.rank(pct=True) >= 1 - TOP
        todo = [(n, dict(fac=facies(**kw))) for n, kw in fac_set] if branch == "А" else []
        todo += [(n, kw) for n, kw in edge_set]
        for name, kw in todo:
            if "fac" in kw:
                kw = dict(fac=facies(**dict(fac_set)[name]))
            it = build(argv, **kw)
            rho = spearmanr(it, base, nan_policy="omit").statistic
            share = ((it.rank(pct=True) >= 1 - TOP) & t0).sum() / t0.sum()
            rows.append({"ветка": branch, "настройка": name, "ρ с базовой": round(rho, 3),
                         "верх 20 % совпадает": f"{share:.0%}",
                         "устойчиво": "да" if rho >= RHO_MIN and share >= TOP_MIN else "нет"})
            print(rows[-1], flush=True)
    TMP.unlink(missing_ok=True)
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(ROOT / "data/processed/v07_supports_stability.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
