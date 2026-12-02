"""Проверки для статьи в «Геоинформатику» по рабочей карте v0.10 Б.

Четыре расчёта из плана статьи (`docs II presentation/Статья-Геоинформатика-
содержание.md`, раздел «Что сделать до черновика»):

1. **Заверка по геохимии** для рабочей (сглаженной) v0.10 Б, без сглаживания
   и для карты ВНИГНИ — тем же тестом, что в `knowledge_map_xai.py` (раздел 7)
   и `gmo_hyp_remaining.test`: отношение Мантеля — Хензеля «верхние q / прочие»
   внутри слоёв обнажённости; для ореолов Au нуль — каждый ореол целиком с
   поворотом в случайное место листа, порог — свой 95-й перцентиль нуля у
   каждой карты; для проб Au (коренные и рыхлые, без шлихов) — бутстрэп
   блоков 10 км. Верхние 20 % (основная доля статьи) и 10 %.
2. **Контрольный вариант без чужих входов:** фация ВНИГНИ ⚠ (К25) заменена
   своими грубообломочными подсвитами по разрезу (К25а, объект О13а), как в
   `gmo_b_replace_vnigni.py`. Сходство с картой ВНИГНИ у этого варианта —
   согласие без общих входов. Для ρ с ВНИГНИ — нуль циклическими сдвигами
   ≥ 10 км (`knowledge_map_xai.shift_control`); связь каждого звена с картой
   ВНИГНИ — чтобы видеть, каким фактором держится согласие.
3. **Что дают параметры из литературы:** v0.10 Б без долей площади (радиусы
   как до v0.4: свои квантили, у К9а — квантиль как у К2), без весов-рангов
   (все веса 1) и без того и другого. Мера — ρ и верхние 20 % с рабочей,
   сходство с ВНИГНИ и та же заверка по геохимии.
4. **Устойчивость к выделению разломов** со скана ГГК-200 для v0.10 Б — те же
   шесть соседних настроек, что в `gmo_faults_stability.py` (порог тёмного
   300/360, длина 0.8/1.6 км, доля на маске 0.7/0.9).

Записано до расчёта:
* правило устойчивости (п. 4) — прежнее: ρ ≥ 0.9 и верхние 20 % ≥ 70 %;
* заверка (п. 1) засчитывается карте, если отношение по ореолам выше её
  порога q95 и по пробам отношение > 1 (интервал справочно); иначе — «не
  выше случайного»;
* параметры из литературы (п. 3) считаются значимыми для карты, если хотя
  бы один вариант без них не проходит правило устойчивости против рабочей;
  если все проходят — в статье это «уточнение, не меняющее карту», и
  ценность параметров — в обоснованности, а не в изменении результата.

Выход: `outputs/metrics/article_checks_v010.csv` (все строки),
`outputs/metrics/article_checks_v010.log`.
Запуск из корня: ``python -X utf8 -u -m experiments.article_checks_v010``.
"""
from __future__ import annotations

import contextlib
import importlib
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import digitize_faults as dfa  # noqa: E402
from experiments import gmo_hyp_remaining as hr  # noqa: E402
from experiments import knowledge_map_xai as xai  # noqa: E402
from src import criterial_target  # noqa: E402

# Карта статьи (ключ --статья, решение 02.12.2026): веса О12 0.5 / О13 1.0.
ARGV = ["--v0-10", "--вариант-б", "--статья"]
TOP, RHO_MIN, TOP_MIN = 0.2, 0.9, 0.70
N_PERM_MAIN, N_PERM_VAR = 1000, 500
METRICS = ROOT / "outputs/metrics"
LOG = METRICS / "article_checks_v010.log"
TMP = ROOT / "data/processed/_gf_stab_v010"
LINKS = ("И источник", "М мобилизация", "П путь", "Н место накопления")


class _Quiet(io.StringIO):
    def reconfigure(self, **_):
        pass


def log(msg: str = "") -> None:
    print(msg, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def fresh_km():
    return importlib.reload(importlib.import_module("experiments.gmo_knowledge_map_v0"))


def build(*, facies_own: bool = False, areas: bool = True, weights: bool = True,
          gf_ch: Path | None = None) -> pd.DataFrame:
    """v0.10 Б (сглаженная) с правками; конфигурация — как у рабочей."""
    km = fresh_km()
    if gf_ch is not None:
        km.GF_CH = gf_ch
    if not areas:
        # параметры по литературе без долей площади: только веса-ранги
        def lit_weights_only():
            km.W_CRIT.update(km.LIT_W_CRIT)
            km.W_OBJ.update(km.LIT_W_OBJ)
        km.apply_literature = lit_weights_only
    km.configure(list(ARGV))
    if not areas:
        # К9а в v0.10 задан долей площади напрямую — свой квантиль, как у К2 до v0.4
        o4 = km.MODEL["И источник"]["О4 интрузии"]
        o4["К9а близость к дайке (ГГК-200)"] = [("dyke_dist_m", km.R_K2)]
    if not weights:
        km.W_CRIT.clear()
        km.W_OBJ.clear()
    with contextlib.redirect_stdout(_Quiet()):
        df = km.load()
    if facies_own:
        for objs in km.MODEL.values():
            for o in list(objs):
                for c in list(objs[o]):
                    objs[o][c] = [(f, h) for f, h in objs[o][c] if f not in ("dist_facies", "geo2_facies2")]
                    if not objs[o][c]:
                        del objs[o][c]
                if not objs[o]:
                    del objs[o]
        df = df.merge(pd.read_parquet(km.FACIES_CH, columns=["row", "col", "fac_coarse"]),
                      on=["row", "col"], how="left")
        km.MODEL["Н место накопления"][km.COARSE] = {
            "К25а грубообломочная подсвита у поверхности": [("fac_coarse", "↑")]}
        km.W_OBJ[km.COARSE] = km.W_OBJ.get("О13 грубообломочные фации", 1.0) if weights else 1.0
    with contextlib.redirect_stdout(_Quiet()):
        return km.build(df)


def compare(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    rho = spearmanr(a, b, nan_policy="omit").statistic
    ta, tb = a.rank(pct=True) >= 1 - TOP, b.rank(pct=True) >= 1 - TOP
    return float(rho), float((ta & tb).sum() / tb.sum())


def vnigni(m: pd.DataFrame) -> np.ndarray:
    meta, prog = criterial_target.load_prognoz_grid()
    # шкала критериального прогноза обратная: перспективно меньшее значение
    return -np.asarray(prog).reshape(meta.prf, meta.pic)[m.row, m.col]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    LOG.write_text("", encoding="utf-8")
    t0 = time.time()
    rows: list[dict] = []

    # ------------------------------------------------------------ сборка карт
    log("СБОРКА КАРТ")
    base = build()
    saved = pd.read_parquet(ROOT / "data/processed/knowledge_map_v0_10_b_статья.parquet", columns=["row", "col", "итог"])
    chk = base[["row", "col", "итог"]].merge(saved, on=["row", "col"], suffixes=("", "_файл"))
    log(f"   рабочая v0.10 Б пересобрана; с сохранённой: наибольшее расхождение "
        f"{(chk.итог - chk.итог_файл).abs().max():.2e} ({len(chk)} ячеек)")
    nosm = pd.read_parquet(ROOT / "data/processed/knowledge_map_v0_10_b_без_сгл_статья.parquet")
    maps = {"v0.10 Б (рабочая)": base, "v0.10 Б без сглаживания": nosm,
            "контроль: свои подсвиты вместо фации ВНИГНИ": build(facies_own=True),
            "без долей площади из литературы": build(areas=False),
            "без весов-рангов из литературы": build(weights=False),
            "без параметров из литературы": build(areas=False, weights=False)}
    log(f"   собрано {len(maps)} карт за {time.time() - t0:.0f} с")

    # -------------------------------------------- 2–3. сходство с рабочей и с ВНИГНИ
    log("\n2–3. СХОДСТВО С РАБОЧЕЙ КАРТОЙ И С КАРТОЙ ВНИГНИ")
    for name, m in maps.items():
        m = m.copy()
        m["vnigni"] = vnigni(m)
        ok = np.isfinite(m.vnigni) & m.итог.notna()
        rho_b, top_b = compare(m.итог, base.set_index(["row", "col"]).итог.reindex(
            pd.MultiIndex.from_frame(m[["row", "col"]])).reset_index(drop=True))
        rho_v, top_v = compare(m.итог[ok].reset_index(drop=True), pd.Series(m.vnigni[ok].to_numpy()))
        sc = xai.shift_control(m[ok], m.итог[ok], m.vnigni[ok])
        row = {"блок": "сходство", "карта": name, "ρ с рабочей": round(rho_b, 3),
               "верх 20 % с рабочей": round(top_b, 3),
               "проходит правило": "да" if rho_b >= RHO_MIN and top_b >= TOP_MIN else "нет",
               "ρ с ВНИГНИ": round(rho_v, 3), "верх 20 % с ВНИГНИ": round(top_v, 3),
               "нуль сдвигов 95 %": f"[{sc['null_lo']:+.2f}; {sc['null_hi']:+.2f}]",
               "p сдвигов": round(sc["p"], 4)}
        for l in LINKS:
            col = f"звено {l}"
            if col in m:
                o = ok & m[col].notna()
                row[f"ρ ВНИГНИ со звеном {l.split()[0]}"] = round(
                    spearmanr(m[col][o], m.vnigni[o]).statistic, 3)
        rows.append(row)
        log(f"   {name}: с рабочей ρ {rho_b:.3f}, верх 20 % {top_b:.0%} ({row['проходит правило']}); "
            f"с ВНИГНИ ρ {rho_v:+.3f} (нуль {row['нуль сдвигов 95 %']}, p {sc['p']:.4f}), "
            f"верх 20 % {top_v:.0%}; звенья: " +
            ", ".join(f"{k.split()[-1]} {v:+.2f}" for k, v in row.items() if k.startswith("ρ ВНИГНИ со")))

    # ----------------------------------------------------- 1. заверка по геохимии
    log("\n1. ЗАВЕРКА ПО ГЕОХИМИИ (ореолы и пробы Au, на вход не подавались)")
    frame, au_h, pts = hr.load()
    hr.SHEET = frame[["row", "col"]]
    hr.FOOT = hr.footprints(au_h)
    fr = frame.copy()
    for i, (name, m) in enumerate(maps.items()):
        fr = fr.merge(m[["row", "col", "итог"]].rename(columns={"итог": f"m{i}"}), on=["row", "col"], how="left")
    v = vnigni(fr)
    fr["vn"] = v
    cols = [f"m{i}" for i in range(len(maps))] + ["vn"]
    fr = fr[fr[cols].notna().all(axis=1)].reset_index(drop=True)
    log(f"   общих ячеек всех карт: {len(fr)}")
    orig_perm = hr.fast_perm
    named = [("ВНИГНИ", "vn")] + [(n, f"m{i}") for i, n in enumerate(maps)]
    for name, col in named:
        main_map = name in ("ВНИГНИ", "v0.10 Б (рабочая)", "контроль: свои подсвиты вместо фации ВНИГНИ")
        for q in ((0.8, 0.9) if main_map else (0.8,)):
            nperm = N_PERM_MAIN if main_map else N_PERM_VAR
            hr.fast_perm = lambda d, n_perm=nperm, thr=0.1: orig_perm(d, n_perm=n_perm, thr=thr)
            g = (fr[col] >= fr[col].quantile(q)).to_numpy()
            r = hr.test(f"{name}, верхние {round((1 - q) * 100)} %", fr, g, au_h, pts, strata=fr.stratum)
            ok_h = r["отн. ореолы"] > r["нуль q95"]
            ok_p = r["отн. пробы"] > 1
            r.update({"блок": "геохимия", "карта": name, "доля": round(1 - q, 2),
                      "выше порога по ореолам": "да" if ok_h else "нет",
                      "заверка": "засчитана" if ok_h and ok_p else "не выше случайного"})
            rows.append(r)
            log(f"      → {r['заверка']}")
    hr.fast_perm = orig_perm

    # --------------------------------------------- 4. устойчивость к разломам
    log("\n4. УСТОЙЧИВОСТЬ v0.10 Б К ВЫДЕЛЕНИЮ РАЗЛОМОВ СО СКАНА ГГК-200")
    TMP.mkdir(exist_ok=True)
    settings = [("порог тёмного 300", dict(dark_thr=300)), ("порог тёмного 360", dict(dark_thr=360)),
                ("длина ≥ 0.8 км", dict(min_len_m=800.0)), ("длина ≥ 1.6 км", dict(min_len_m=1600.0)),
                ("доля на маске 0.7", dict(min_on=0.7)), ("доля на маске 0.9", dict(min_on=0.9))]
    for i, (name, kw) in enumerate(settings):
        c = TMP / f"{i}.parquet"
        with contextlib.redirect_stdout(_Quiet()):
            dfa.main(out_g=TMP / f"{i}.gpkg", out_c=c, **kw)
        m = build(gf_ch=c)
        rho, share = compare(m.итог, base.итог)
        rows.append({"блок": "разломы", "карта": name, "ρ с рабочей": round(rho, 3),
                     "верх 20 % с рабочей": round(share, 3),
                     "проходит правило": "да" if rho >= RHO_MIN and share >= TOP_MIN else "нет"})
        log(f"   {name}: ρ {rho:.3f}, верх 20 % {share:.0%} → {rows[-1]['проходит правило']}")

    t = pd.DataFrame(rows)
    t.to_csv(METRICS / "article_checks_v010.csv", index=False, encoding="utf-8-sig")
    log(f"\nГотово за {time.time() - t0:.0f} с: {METRICS / 'article_checks_v010.csv'}")


if __name__ == "__main__":
    main()
