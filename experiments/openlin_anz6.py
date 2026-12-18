"""ANZ6 — ANZ4 (снимок 10 м, прежний фон и потеря) с новыми врезками: тень и свет от микрорельефа, почти прямые,
извилистость, разрывы (openlin_anz6_insert). Объявление: audit/ANZ6_DECLARATION.md.

Что меняется против ANZ4 — только врезки (план и их рисование), всё остальное — код ANZ4 без правок:
  * S.make_plan → make_plan6 (виды KINDS6, геометрия insertion6, ширины рельефа 10/20/60/120/240 м);
  * S.apply_plan → apply_plan6 с азимутом солнца листа (медиана азимутов сцен композита 10 м).
Подмены ставятся при импорте этого модуля — и в главном процессе, и в фоновых процессах признаков (spawn).
Отличие от ANZ4 в служебном: признаки — 1 процесс (память, урок ANZ4 попытки 3); папка _tmp не удаляется в конце
(нужна для парного (а) ANZ4 ↔ ANZ6 после прогона).
Запуск: python -m experiments.openlin_anz6 --run [--crop N] | --paired | --windows | --validate
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import experiments.openlin_anz4 as A4          # ставит шаг 10 м до цепочки импортов
from experiments import openlin_anz6_insert as I
from experiments import openlin_syn_insert as S
from experiments.openlin_fam import OUT

OUT_DIR = OUT / "anz6"
ANZ6_N_TESTS = 0                    # p не считается (объявление, «Меры»)
ANZ6_N_TESTS_PRIOR = A4.ANZ4_N_TESTS_PRIOR + A4.ANZ4_N_TESTS   # 160 + 0 (RELU4 154 + 6; ANZ1–ANZ5 по 0)
COMP = Path("datacache/s2_lowsun/composite")
_state = {"sun_az": None}
_orig_job, _orig_pool, _orig_apply = A4._job, A4._pool, S.apply_plan


def sun_az_of(site: str) -> float:
    z = np.load(COMP / f"winter_{site}_10m_лист_родн.npz", allow_pickle=True)
    return float(np.median(z["azimuth"]))


def _apply(img, dem, alos, plan, sig_img, sig_dem, res_m, valid=None):
    return I.apply_plan6(img, dem, alos, plan, sig_img, sig_dem, res_m, valid=valid, sun_az=_state["sun_az"])


def _job6(args):
    """Фоновый процесс признаков: подмены уже стоят (импорт модуля); азимут солнца — по листу задания."""
    _state["sun_az"] = sun_az_of(args[0])
    return _orig_job(args)


def _keep_tmp(path, *a, **k):
    if Path(path).name == "_tmp":
        return None                                  # _tmp ANZ6 сохраняется (парное (а) после прогона)
    return _shutil_rmtree(path, *a, **k)


_orig_dirs = A4.S1.insertion_dirs


def _dirs(ins, cells, res_m=A4.RES10):
    return I.dirs6(ins, cells, res_m) if "wig_seed" in ins else _orig_dirs(ins, cells, res_m)


def patch():
    A4.S1.insertion_dirs = _dirs                     # направление извилистой врезки для (а) — по её следу
    S.make_plan = I.make_plan6
    S.apply_plan = _apply
    A4._job = _job6
    A4._pool = lambda n: _orig_pool(1)
    A4.OUT_DIR = OUT_DIR
    A4.A3.OUT_DIR = OUT_DIR
    A4.TEACHER = A4.TEACHER + " + врезки ANZ6 (тень и свет, почти прямые, извилистость, разрывы)"


import shutil as _sh  # noqa: E402
_shutil_rmtree = _sh.rmtree
patch()                                              # при импорте: и в главном процессе, и в фоновых (spawn)


def _thr(js):
    import json
    j = json.loads(Path(js).read_text(encoding="utf-8"))
    return A4.A2C.logit_of(min(j["порог"]["линия"], 1 - 1e-7)), j["utsjoki"]["низ logit"]


def _cov(net_path, js, feat_path, extra_path, log, tag):
    """Покрытие каждой врезки: карта сети по признакам врезок Утсйоки → линии по гребню (пороги своей сети) →
    S1.recall_of_insertions (направление извилистых — по следу, _dirs)."""
    import pickle
    hi, lo = _thr(js)
    ex = pickle.loads(Path(extra_path).read_bytes())
    plan, truth = ex["plan"], ex["truth"]
    net = A4.load_net4(net_path)
    import torch
    net = net.to("cuda" if torch.cuda.is_available() else "cpu")
    valid = A4.S1.load_site("utsjoki")[3]
    mi = A4.predict4(net, np.load(feat_path, mmap_mode="r"))
    Li, _p, _s = A4.A2C.lines_crest(mi[0], valid, hi, lo, log, f"utsjoki + врезки ({tag})")
    cells, dirs = A4.A1.line_dirs(Li)
    cov = A4.S1.recall_of_insertions(cells, dirs, truth, plan, A4.CONF_TOL_M, A4.TAU)
    return cov, plan


def paired6(log):
    """У2 (а6): новые врезки ANZ6 — сети ANZ6 и ANZ4; У3 (а): прежние врезки ANZ4 — сети ANZ6 и ANZ4. Парно."""
    import json
    a4 = OUT / "anz4"
    sets = {"(а6) новые врезки ANZ6": (OUT_DIR / "_tmp" / "utsjoki_uts_ins_X.npy", OUT_DIR / "_tmp" / "utsjoki_uts_ins_extra.pkl"),
            "(а) прежние врезки ANZ4": (a4 / "_tmp_сохр" / "utsjoki_uts_ins_X.npy", a4 / "_tmp_сохр" / "utsjoki_uts_ins_extra.pkl")}
    nets = {"ANZ6": (OUT_DIR / "anz6_net.pt", OUT_DIR / "anz6_итог.json"), "ANZ4": (a4 / "anz4_net.pt", a4 / "anz4_итог.json")}
    out = {}
    for name, (fx, fe) in sets.items():
        flags, plan = {}, None
        for tag, (npth, js) in nets.items():
            cov, plan = _cov(npth, js, fx, fe, log, f"{tag}, {name}")
            flags[tag] = np.isfinite(cov) & (cov >= A4.S1.FOUND_FRAC)
            ok = np.isfinite(cov)
        amps = np.array([p["amp"] for p in plan])
        thin = np.array([A4.A2._is_thin(p) for p in plan])
        rows = []
        for grp, gm in (("10 м", thin), ("остальные ширины", ~thin)):
            for lo_, hi_ in zip(A4.S1.AMP_BINS[:-1], A4.S1.AMP_BINS[1:]):
                sel = gm & (amps >= lo_) & (amps < hi_) & ok
                a6, a4f = flags["ANZ6"][sel], flags["ANZ4"][sel]
                r = {"группа": grp, "корзина": f"{lo_:g}–{hi_:g}σ", "врезок": int(sel.sum()),
                     "ANZ6": float(a6.mean()) if sel.any() else float("nan"),
                     "ANZ4": float(a4f.mean()) if sel.any() else float("nan"),
                     "только ANZ6": int((a6 & ~a4f).sum()), "только ANZ4": int((~a6 & a4f).sum())}
                rows.append(r)
                log(f"  {name} {grp} {r['корзина']}: врезок {r['врезок']}; ANZ6 {r['ANZ6']:.3f}, ANZ4 {r['ANZ4']:.3f}; "
                    f"только ANZ6 {r['только ANZ6']}, только ANZ4 {r['только ANZ4']}")
        tot = {k: int(v[ok].sum()) for k, v in flags.items()}
        log(f"  {name}: всего найдено ANZ6 {tot['ANZ6']}, ANZ4 {tot['ANZ4']} из {int(ok.sum())}")
        out[name] = {"корзины": rows, "всего": tot, "врезок": int(ok.sum())}
    (OUT_DIR / "anz6_парно.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def windows6(log):
    """Окна как A4.windows (сетка, проверка 8 окон геолога, верный контур), подписи ANZ6, папки anz6_<лист>."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for site, win_km in (("utsjoki", 6), ("anabar", 8)):
        img, _d, _r, valid, meta = A4.S1.load_site(site)
        z = np.load(OUT_DIR / f"anz1_{site}.npz")
        zz = np.load(OUT_DIR / f"anz4_{site}_зоны.npz")
        sc, L, Z = z["score"].astype("float32"), z["lines"], zz["zones"]
        zs = zz["zone_score"].astype("float32")
        dst = OUT_DIR / f"anz6_{site}"
        dst.mkdir(exist_ok=True)
        H, Wd = img.shape
        wp = int(win_km * 1000 / A4.RES10)
        boxes = A4._markup_boxes_cells(meta) if site == "anabar" else []
        k = 0
        for i in range(3):
            for j in range(3):
                k += 1
                r0, c0 = int((i + 0.5) * H / 3 - wp / 2), int((j + 0.5) * Wd / 3 - wp / 2)
                for (a0, b0, a1, b1) in boxes:
                    assert r0 + wp <= a0 or a1 <= r0 or c0 + wp <= b0 or b1 <= c0, f"окно {k} пересекает окно геолога"
                sl = (slice(r0, r0 + wp), slice(c0, c0 + wp))
                fig, axs = plt.subplots(1, 4, figsize=(36, 9.4))
                b = img[sl]
                lo, hi = np.nanpercentile(b, [2, 98])
                ext = (0, win_km, win_km, 0)
                for ax in axs:
                    ax.imshow(b, cmap="gray", vmin=lo, vmax=hi, extent=ext)
                axs[0].set_title("зимний S2, 10 м", fontsize=14)
                axs[1].imshow(sc[sl], cmap="magma", alpha=0.55, extent=ext, vmin=0, vmax=1)
                axs[1].set_title("карта «линия»", fontsize=14)
                axs[2].imshow(zs[sl], cmap="viridis", alpha=0.5, extent=ext, vmin=0, vmax=1)
                axs[2].contour(Z[sl], levels=[0.5], colors="cyan", extent=(0, win_km, win_km, 0), origin="upper")
                axs[2].set_title("карта «зона» (зоны не оцениваются)", fontsize=14)
                rr, cc = np.nonzero(L[sl])
                axs[3].plot(cc * A4.RES10 / 1000, rr * A4.RES10 / 1000, ".", ms=1.0, color="red")
                axs[3].set_title("линии (гребень)", fontsize=14)
                for ax in axs:
                    ax.set_xlim(0, win_km); ax.set_ylim(win_km, 0)
                fig.suptitle(f"ANZ6 (10 м, новые врезки) {site}, окно {k}; описательная карта, без меры точности"
                             + ("; лист обучения" if site != "utsjoki" else ""), fontsize=12)
                fig.tight_layout()
                p_ = dst / f"окно_{k}.png"
                fig.savefig(p_, dpi=70)
                plt.close(fig)
                log(f"  {p_}")


def compare6(log):
    """Линии ANZ4 и ANZ6 рядом на окнах Анабара (для глаза Артура)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img, _d, _r, valid, meta = A4.S1.load_site("anabar")
    L4 = np.load(OUT / "anz4" / "anz1_anabar.npz")["lines"]
    L6 = np.load(OUT_DIR / "anz1_anabar.npz")["lines"]
    H, W = img.shape
    wp = 800
    dst = OUT_DIR / "сравнение_ANZ4_ANZ6"
    dst.mkdir(exist_ok=True)
    k = 0
    for i in range(3):
        for j in range(3):
            k += 1
            r0, c0 = int((i + 0.5) * H / 3 - wp / 2), int((j + 0.5) * W / 3 - wp / 2)
            sl = (slice(r0, r0 + wp), slice(c0, c0 + wp))
            b = img[sl]
            lo, hi = np.nanpercentile(b, [2, 98])
            fig, axs = plt.subplots(1, 3, figsize=(27, 9.4))
            for ax in axs:
                ax.imshow(b, cmap="gray", vmin=lo, vmax=hi, extent=(0, 8, 8, 0)); ax.set_xlim(0, 8); ax.set_ylim(8, 0)
            axs[0].set_title("зимний S2, 10 м", fontsize=15)
            for ax, L, c, t in ((axs[1], L4, "deepskyblue", "ANZ4 (прежние врезки)"), (axs[2], L6, "red", "ANZ6 (новые врезки)")):
                rr, cc = np.nonzero(L[sl])
                ax.plot(cc * 0.01, rr * 0.01, ".", ms=1.0, color=c)
                ax.set_title(t, fontsize=15)
            fig.suptitle(f"Анабар, окно {k}: линии ANZ4 и ANZ6 (лист обучения; описательно)", fontsize=13)
            fig.tight_layout()
            fig.savefig(dst / f"окно_{k}.png", dpi=70)
            plt.close(fig)
    log(f"  {dst}")


def validate6(log):
    """У6 (36 отметок 24.11, обращение 4) — ANZ6 и ANZ4 парно, мера A4.validate; У5 (20 пометок 27.11, обращение 3) —
    мера ANZ4M с сетью ANZ6. Один раз, после аудитора."""
    import hashlib
    import json
    from scipy import ndimage as ndi
    h = hashlib.sha256(open(A4.A3.MARKS, "rb").read()).hexdigest()
    assert h == A4.A3.MARKS_SHA, f"хэш отметок изменился: {h}"
    mk = np.load(A4.A3.MARKS)
    valid = A4.S1.load_site("anabar")[3]
    H, W = valid.shape
    H2, W2 = H // 2, W // 2
    wp2 = int(8 * 1000 / 20)
    box = {k: (2 * int(((k - 1) // 3 + 0.5) * H2 / 3 - wp2 / 2), 2 * int(((k - 1) % 3 + 0.5) * W2 / 3 - wp2 / 2))
           for k in range(1, 7)}
    wp = 2 * wp2
    lc, ll, lw = mk["line_cells"], mk["line_len"], mk["line_win"]
    ids = np.repeat(np.arange(len(ll)), ll)
    rng_s = np.random.default_rng(A4.A1.SEED_RANDOM)
    shifts = [(int(rng_s.integers(wp)), int(rng_s.integers(wp))) for _ in range(A4.A1.N_SHIFTS)]

    def share(L, sh=None):
        f = np.zeros(len(ll))
        for k in np.unique(lw):
            r0, c0 = box[int(k)]
            Lw = L[r0:r0 + wp, c0:c0 + wp]
            if sh is not None:
                Lw = np.roll(Lw, sh, (0, 1))
            d = ndi.distance_transform_edt(~Lw) * A4.RES10
            for i in np.nonzero(lw == k)[0]:
                c = (2 * lc[ids == i] + 0.5) - np.array([r0, c0])
                ok = (c[:, 0] >= 0) & (c[:, 0] <= wp - 1) & (c[:, 1] >= 0) & (c[:, 1] <= wp - 1)
                if not ok.any():
                    f[i] = np.nan
                    continue
                f[i] = float((ndi.map_coordinates(d, c[ok].T, order=1, mode="nearest") <= A4.CONF_TOL_M).mean())
        return float(np.nanmean(f >= A4.S1.FOUND_FRAC)), f
    res, found = {"хэш": h, "обращение": 4}, {}
    for tag, path in (("ANZ6", OUT_DIR / "anz1_anabar.npz"), ("ANZ4", OUT / "anz4" / "anz1_anabar.npz")):
        L = np.load(path)["lines"]
        s_, f = share(L)
        rnd = [share(L, sh)[0] for sh in shifts]
        found[tag] = f >= A4.S1.FOUND_FRAC
        res[tag] = {"найдено": s_, "сдвиги мин–макс": [min(rnd), max(rnd)], "сдвиги среднее": float(np.mean(rnd))}
        log(f"  У6 {tag}: найдено {s_:.3f} из {len(ll)}; сдвиги {min(rnd):.3f}–{max(rnd):.3f} (среднее {np.mean(rnd):.3f})")
    res["парно"] = {"только ANZ6": int((found["ANZ6"] & ~found["ANZ4"]).sum()),
                    "только ANZ4": int((~found["ANZ6"] & found["ANZ4"]).sum()),
                    "обе": int((found["ANZ6"] & found["ANZ4"]).sum())}
    log(f"  У6 парно: {res['парно']} (ANZ3 — 5 из 36)")
    (OUT_DIR / "anz6_заверка.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    from experiments import openlin_anz4m as M
    M.RUN_DIR, M.NET, M.RUN_JSON = OUT_DIR, OUT_DIR / "anz6_net.pt", OUT_DIR / "anz6_итог.json"
    M.DST, M.FEAT = OUT_DIR / "пропуски_Артура", OUT_DIR / "_tmp" / "anabar_real_X.npy"
    log("  У5: мера ANZ4M с сетью ANZ6 (вывод в пропуски_Артура/)")
    M.main()


def main():
    global OUT_DIR
    from experiments.openlin_fam import log_to
    if "--crop" in sys.argv:
        A4.A1.CROP = A4.S1.CROP = int(sys.argv[sys.argv.index("--crop") + 1])
        OUT_DIR = OUT / f"anz6_crop{A4.A1.CROP}"
        A4.OUT_DIR = A4.A3.OUT_DIR = OUT_DIR
    epochs = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else A4.A1.EPOCHS
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if "--run" in sys.argv:
        _sh.rmtree = _keep_tmp
        log = log_to(OUT_DIR / "_anz6.log")
        az = {s: round(sun_az_of(s), 1) for s in A4.S1.SITES}
        log(f"ANZ6; audit/ANZ6_DECLARATION.md; кусок {A4.A1.CROP or 'нет'}; эпох {epochs}; врезки ANZ6: виды {I.KINDS6}, "
            f"хорда/дуга {I.BEND_MIN6}–1, извилистость σ {I.WIG_SD_M} м / корреляция {I.WIG_CORR_M} м, разрывов "
            f"{I.GAP_N}, длина разрыва {I.GAP_M} м, ширины рельефа {I.DEM_W6} м (в ЦМР — от {I.DEM_RES_M} м); азимут "
            f"солнца по листам {az}")
        # главный процесс тоже рисует врезки (Утсйоки (а)) — азимут ставится перед каждым листом через _job6/ниже
        _state["sun_az"] = sun_az_of("utsjoki")
        A4.run(log, epochs)
        for a, b in (("anz4_net.pt", "anz6_net.pt"), ("anz4_итог.json", "anz6_итог.json")):
            if (OUT_DIR / a).exists():
                (OUT_DIR / a).replace(OUT_DIR / b)
        import json
        from experiments.openlin_len1 import sha
        j = json.loads((OUT_DIR / "anz6_итог.json").read_text(encoding="utf-8"))
        j["объявление"] = "audit/ANZ6_DECLARATION.md"
        j["ANZ6_N_TESTS"], j["ANZ6_N_TESTS_PRIOR"] = ANZ6_N_TESTS, ANZ6_N_TESTS_PRIOR
        j["азимут солнца"] = az
        j.setdefault("код", {}).update({"anz6": sha(__file__), "anz6_insert": sha(I.__file__)})
        (OUT_DIR / "anz6_итог.json").write_text(json.dumps(j, ensure_ascii=False, indent=1, default=float),
                                               encoding="utf-8")
        log(f"  {OUT_DIR / 'anz6_итог.json'}; сеть {OUT_DIR / 'anz6_net.pt'}; _tmp сохранён")
    elif "--paired" in sys.argv:
        paired6(log_to(OUT_DIR / "_anz6_парно.log"))
    elif "--windows" in sys.argv:
        log = log_to(OUT_DIR / "_anz6_окна.log")
        windows6(log)
        compare6(log)
    elif "--validate" in sys.argv:             # У5 и У6 — один раз, после аудитора
        validate6(log_to(OUT_DIR / "_anz6_заверка.log"))


if __name__ == "__main__":
    main()
