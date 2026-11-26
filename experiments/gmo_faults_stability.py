"""Устойчивость карты к настройкам выделения разломов со скана ГГК-200.

Разломы (`experiments/digitize_faults.py`) выделены с тремя настройками,
выбранными без опоры: порог «тёмного» (R+G+B < 330), наименьшая длина отрезка
(1.2 км) и доля пикселей отрезка на маске толстых линий (0.8). Записано до
расчёта: карта устойчива, если при каждом соседнем значении (порог 300 и 360;
длина 0.8 и 1.6 км; доля 0.7 и 0.9) ранговая корреляция итога с базовой
картой не ниже 0.9 и верхние 20 % совпадают не меньше чем на 70 % — тот же
порог, что в `gmo_v03_stability.py`. Обе ветки: А (v0.5) и Б (v0.4.б), с
разломами ГГК.

Запуск из корня: ``python -X utf8 -u -m experiments.gmo_faults_stability``.
"""
from __future__ import annotations

import contextlib
import importlib
import io
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import digitize_faults as dfa  # noqa: E402

TMP = ROOT / "data/processed/_gf_stab"
TOP, RHO_MIN, TOP_MIN = 0.2, 0.9, 0.70


class _Quiet(io.StringIO):
    def reconfigure(self, **_):
        pass


def build(argv, ch: Path) -> pd.Series:
    km = importlib.reload(importlib.import_module("experiments.gmo_knowledge_map_v0"))
    km.GF_CH = ch
    km.configure(argv)
    with contextlib.redirect_stdout(_Quiet()):
        return km.build(km.load()).итог


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    TMP.mkdir(exist_ok=True)
    settings = [("порог тёмного 300", dict(dark_thr=300)), ("порог тёмного 360", dict(dark_thr=360)),
                ("длина ≥ 0.8 км", dict(min_len_m=800.0)), ("длина ≥ 1.6 км", dict(min_len_m=1600.0)),
                ("доля на маске 0.7", dict(min_on=0.7)), ("доля на маске 0.9", dict(min_on=0.9))]
    chans = {}
    for name, kw in settings:
        c = TMP / f"{len(chans)}.parquet"
        with contextlib.redirect_stdout(_Quiet()):
            dfa.main(out_g=TMP / f"{len(chans)}.gpkg", out_c=c, **kw)
        chans[name] = c
    rows = []
    for branch, argv in (("А", ["--v0-5", "--разломы-ггк"]), ("Б", ["--v0-4", "--вариант-б", "--разломы-ггк"])):
        base = build(argv, dfa.OUT_C)
        t0 = base.rank(pct=True) >= 1 - TOP
        for name, c in chans.items():
            it = build(argv, c)
            rho = spearmanr(it, base, nan_policy="omit").statistic
            share = ((it.rank(pct=True) >= 1 - TOP) & t0).sum() / t0.sum()
            rows.append({"ветка": branch, "настройка": name, "ρ с базовой": round(rho, 3),
                         "верх 20 % совпадает": f"{share:.0%}",
                         "устойчиво": "да" if rho >= RHO_MIN and share >= TOP_MIN else "нет"})
            print(rows[-1], flush=True)
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(ROOT / "data/processed/faults_stability.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
