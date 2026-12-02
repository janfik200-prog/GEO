"""Тест: звено «сохранность» в оценке перспективности (v0.10 Б).

Сейчас звено С — фильтр: в мягкое «и» не входит, итог не меняет, умножает
уверенность (`gmo_knowledge_map_v0.preservation`). Здесь проверяется, что
будет, если ввести его в саму оценку. Решение — за руководителем; тест
показывает, как меняется карта и как ведёт себя заверка.

Варианты (все поверх рабочей v0.10 Б, звенья И/М/П/Н уже сглажены σ 0.5 км):
* **А «пятое звено»** — С входит в мягкое «и» пятым звеном (среднее
  геометрическое наблюдённых звеньев); С сглаживается так же, σ 0.5 км; где С
  не наблюдается (разрез не восстановлен, кровля глубже 500 м и нет полей) —
  выпадает из среднего, как любое звено;
* **Б «пятое звено без запрета»** — то же, но запрет К28а «рифей полностью
  размыт» снят: показывает, что даёт сам запрет;
* **В «множитель»** — итог × множитель С (тот, что сейчас идёт в
  уверенность; где С не наблюдается — у ближайшей посчитанной ячейки): самый
  жёсткий вариант;
* **Г «только запрет»** — итог не трогается, кроме ячеек, где рифей размыт
  полностью: там итог = 0.

Записано до расчёта (что смотреть, без правила «принять/отклонить»):
* сходство с рабочей: ρ и верхние 20 % (правило устойчивости ρ ≥ 0.9 и
  верх ≥ 70 % — как мера «меняет ли карту»);
* сколько ореол-ячеек и проб Au попадает в зону запрета (если золото
  лежит там, где модель его запрещает, запрет противоречит данным);
* заверка по геохимии тем же тестом, что в `article_checks_v010.py`
  (ореолы: отношение выше своего q95; пробы: отношение > 1);
* сходство с картой ВНИГНИ — справочно.

Выход: `outputs/metrics/preservation_in_score.csv`, рисунок
`outputs/прочее/preservation_in_score.png`.
Запуск из корня: ``python -X utf8 -u -m experiments.gmo_preservation_in_score``.
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import gmo_hyp_remaining as hr  # noqa: E402
from experiments import gmo_h11_svity_halos as h  # noqa: E402
from experiments.article_checks_v010 import (ARGV, N_PERM_MAIN, RHO_MIN, TOP, TOP_MIN, _Quiet,  # noqa: E402
                                             compare, fresh_km, vnigni)
from experiments.knowledge_map_xai import shift_control  # noqa: E402
from src import mapstyle, outputs  # noqa: E402

LINKS = ("И источник", "М мобилизация", "П путь", "Н место накопления")
C = "С сохранность"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    km = fresh_km()
    km.configure(list(ARGV))
    with contextlib.redirect_stdout(_Quiet()):
        df = km.load()
        m = km.build(df)
        s, lead, mult = km.preservation(df)
    assert (m[f"звено {C}"].fillna(-9) == s.fillna(-9)).all()
    gone = lead == "запрет: рифей размыт"
    print(f"Ячеек {len(m)}; С наблюдается {s.notna().mean():.0%}; запрет (рифей размыт) {gone.mean():.1%} листа")

    sc4 = m[[f"звено {l}" for l in LINKS]].rename(columns=lambda c: c.replace("звено ", ""))
    km.LINK_SMOOTH[C] = 1.0

    def five(sval: pd.Series) -> pd.Series:
        sc5 = sc4.assign(**{C: sval})
        sc5 = km.smooth_links(df, sc5)[[C]].join(sc4)          # сглаживается только С, И–Н уже сглажены
        return km.soft_and(sc5)[0]

    s_noban = s.copy()
    s_noban[gone] = np.nan
    variants = {
        "рабочая v0.10 Б (С — только уверенность)": m.итог,
        "А: пятое звено": five(s),
        "Б: пятое звено без запрета": five(s_noban),
        "В: множитель": m.итог * mult,
        "Г: только запрет": m.итог.where(~gone, 0.0),
    }

    # --- геохимия: что лежит в зоне запрета и заверка
    frame, au_h, pts = hr.load()
    hr.SHEET = frame[["row", "col"]]
    hr.FOOT = hr.footprints(au_h)
    fr = frame.copy()
    keys = list(variants)
    for i, k in enumerate(keys):
        fr = fr.merge(m[["row", "col"]].assign(**{f"v{i}": variants[k].to_numpy()}), on=["row", "col"], how="left")
    fr = fr.merge(m[["row", "col"]].assign(gone=gone.to_numpy()), on=["row", "col"], how="left")
    fr["vn"] = vnigni(fr)
    fr = fr[fr[[f"v{i}" for i in range(len(keys))] + ["vn"]].notna().all(axis=1)].reset_index(drop=True)
    pos_h = h.halo_fraction(au_h, fr) >= 0.1
    pos_p = h.point_cells(pts, fr)
    gz = fr.gone.fillna(False).to_numpy(bool)
    print(f"В зоне запрета: {gz.mean():.1%} ячеек; ореол-ячеек Au {int(pos_h[gz].sum())} из {int(pos_h.sum())}; "
          f"проб-ячеек Au {int(pos_p[gz].sum())} из {int(pos_p.sum())}")
    rows = [{"вариант": "зона запрета", "доля листа": round(float(gz.mean()), 3),
             "ореол-ячеек в запрете": int(pos_h[gz].sum()), "ореол-ячеек всего": int(pos_h.sum()),
             "проб в запрете": int(pos_p[gz].sum()), "проб всего": int(pos_p.sum())}]

    base = variants[keys[0]]
    orig = hr.fast_perm
    hr.fast_perm = lambda d, n_perm=N_PERM_MAIN, thr=0.1: orig(d, n_perm=n_perm, thr=thr)
    for i, k in enumerate(keys):
        v = variants[k]
        rho, top = compare(v, base)
        mm = m[["row", "col"]].assign(итог=v.to_numpy(), vn=vnigni(m))
        ok = np.isfinite(mm.vn) & mm.итог.notna()
        rv, tv = compare(mm.итог[ok].reset_index(drop=True), mm.vn[ok].reset_index(drop=True))
        sc = shift_control(mm[ok], mm.итог[ok], mm.vn[ok])
        col = f"v{i}"
        g = (fr[col] >= fr[col].quantile(1 - TOP)).to_numpy()
        with contextlib.redirect_stdout(_Quiet()):
            r = hr.test(f"{k}, верх 20 %", fr, g, au_h, pts, strata=fr.stratum)
        ok_h, ok_p = r["отн. ореолы"] > r["нуль q95"], r["отн. пробы"] > 1
        top_gone = float((g & gz).sum() / g.sum())
        rows.append({"вариант": k, "ρ с рабочей": round(rho, 3), "верх 20 % с рабочей": round(top, 3),
                     "меняет карту": "нет" if rho >= RHO_MIN and top >= TOP_MIN else "да",
                     "верх 20 % в зоне запрета": round(top_gone, 3),
                     "ρ с ВНИГНИ": round(rv, 3), "p сдвигов": round(sc["p"], 4),
                     "верх 20 % с ВНИГНИ": round(tv, 3),
                     "ореолы отн.": r["отн. ореолы"], "ореолы порог q95": r["нуль q95"],
                     "ореолы p": r["p ореолы"], "ореол-ячеек в верхе": r["в группе ореол"],
                     "пробы отн.": r["отн. пробы"], "пробы 95 %": r["95% пробы"],
                     "проб в верхе": r["в группе проб"],
                     "заверка": "засчитана" if ok_h and ok_p else "не выше случайного"})
        print({kk: vv for kk, vv in rows[-1].items()}, flush=True)
    hr.fast_perm = orig
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "outputs/metrics/preservation_in_score.csv", index=False, encoding="utf-8-sig")
    print(t.to_string(index=False))

    # --- рисунок: верхние 20 % каждого варианта против рабочей
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    nrow, ncol = int(m.row.max()) + 1, int(m.col.max()) + 1

    def grid(v):
        a = np.full((nrow, ncol), np.nan)
        a[m.row, m.col] = np.asarray(v, float)
        return a

    ext = [m.x.min() - 250, m.x.max() + 250, m.y.min() - 250, m.y.max() + 250]
    fig, axs = plt.subplots(1, 5, figsize=(26, 6.5), constrained_layout=True)
    S = grid(s)
    im = axs[0].imshow(S, extent=ext, cmap="viridis", vmin=0, vmax=1)
    gg = grid(gone.astype(float))
    axs[0].contour(gg, levels=[0.5], colors="red", linewidths=0.8, extent=ext, origin="upper")
    fig.colorbar(im, ax=axs[0], shrink=0.7, label="оценка звена С, 0–1")
    axs[0].set_title("Звено «сохранность» (красный контур — запрет: рифей размыт)", fontsize=10)
    tb = np.nan_to_num(grid(base.rank(pct=True))) >= 1 - TOP
    cm = ListedColormap(["#eeeeee", "#d62728", "#1f77b4", "#2ca02c"])
    for a, k in zip(axs[1:], keys[1:]):
        r = grid(variants[k].rank(pct=True))
        tm = np.nan_to_num(r) >= 1 - TOP
        cat = np.where(np.isfinite(r), 0, np.nan)
        cat[tb & tm], cat[tb & ~tm], cat[~tb & tm] = 3, 1, 2
        a.imshow(cat, extent=ext, cmap=cm, vmin=0, vmax=3, interpolation="nearest")
        rr = t.set_index("вариант").loc[k]
        a.set_title(f"{k}\nρ {rr['ρ с рабочей']}, верх 20 % {rr['верх 20 % с рабочей']:.0%}; "
                    f"ореолы {rr['ореолы отн.']} (порог {rr['ореолы порог q95']})", fontsize=10)
    for a in axs:
        a.set_xlabel("x, м (СК листа)")
        a.set_ylabel("y, м")
    fig.legend(handles=[Patch(color="#2ca02c", label="верх 20 % в обеих"),
                        Patch(color="#d62728", label="ушло из верха рабочей"),
                        Patch(color="#1f77b4", label="пришло в верх")],
               loc="lower center", ncol=3, fontsize=10)
    fig.suptitle("Сохранность в оценке перспективности: тест на v0.10 Б, лист R-48-XI,XII, ячейка 500 м",
                 fontsize=12)
    out = outputs.png("preservation_in_score.png")
    mapstyle.save_fig(fig, out, dpi=120)
    print(f"Рисунок: {out}")


if __name__ == "__main__":
    main()
