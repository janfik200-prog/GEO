"""LIN1: линии из карты Анфисы — починка «рвутся / видно, но нет линии / лишние и кривые» (Артур 08.12.2026).

Объявление audit/LIN1_DECLARATION.md. Сеть не переобучается: сырой выход ANZ6 (logit) по готовым признакам
outputs/fam/anz6/_tmp. Счётчик +0.

    python -m experiments.openlin_lin1 --logits     # сырой выход ANZ6 на листах (видеокарта), один раз
    python -m experiments.openlin_lin1 --run
"""
from __future__ import annotations

import experiments.openlin_anz6 as A6                       # шаг 10 м, подмены ANZ6

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

A4 = A6.A4
A2C, B2, A1, S1 = A4.A2C, A4.A2C.B2, A4.A1, A4.S1
LIN1_N_TESTS = 0
OUT_DIR = Path("outputs/fam/lin1")
LG_DIR = OUT_DIR / "logits"
TMP = Path("outputs/fam/anz6/_tmp")
NET = Path("outputs/fam/anz6/anz6_net.pt")
JS = Path("outputs/fam/anz6/anz6_итог.json")
TRAIN = ("fam_r1", "fam_r2", "fam_r3", "anabar")
KEYS = [f"{s}_fakeB" for s in TRAIN] + ["utsjoki_real", "utsjoki_fakeB", "utsjoki_uts_ins", "anabar_real"]


def log(msg):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(msg, flush=True)
    with open(OUT_DIR / "_lin1.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def logits():
    LG_DIR.mkdir(parents=True, exist_ok=True)
    net = A4.load_net4(NET)
    for k in KEYS:
        p = LG_DIR / f"{k}.npy"
        if p.exists():
            continue
        t = time.time()
        X = np.load(TMP / f"{k}_X.npy", mmap_mode="r")
        L = A4.predict4(net, X)[0].astype("float32")
        np.save(p, L)
        log(f"  logit {k}: {X.shape}, {time.time() - t:.0f} с; устройство {A1.device()}")


BEND_K_M = 200.0                                  # LINK_MIN_LEN_M — отрезки по 200 м по обе стороны точки
BEND_DEG = 20.0                                   # DIR_TOL_DEG ветки
Q_SEED = 0.99                                     # 1 % ложных частей гребня проходит затравку
CONFIGS = {"опора": (), "только 1": (1,), "только 2": (2,), "только 3": (3,), "LIN1": (1, 2, 3)}


def _load(k):
    return np.load(LG_DIR / f"{k}.npy")


def _valid(site):
    return S1.load_site(site)[3]


def prep(lg, valid, lo):
    """Гребень опоры: клетки гребня ≥ низ → скелет → части и max logit каждой части."""
    from skimage.morphology import skeletonize
    lg = np.where(valid, lg, -50.0).astype("float32")
    c = skeletonize(A2C.crest(lg, valid) & (lg >= lo))
    lab, n = ndi.label(c, structure=np.ones((3, 3), bool))
    mx = ndi.maximum(lg, lab, index=np.arange(1, n + 1)) if n else np.zeros(0)
    sz = ndi.sum(np.ones(lab.shape, "float32"), lab, index=np.arange(1, n + 1)) if n else np.zeros(0)
    return lg, lab, np.asarray(mx), np.asarray(sz)


def paths(lab, mx, seed):
    keep = np.flatnonzero(mx >= seed) + 1
    raw = B2.long_paths(np.isin(lab, keep))
    return [p for p in raw if B2.plen_m(p) >= A2C.LINK_MIN_LEN_M]


def split_bends(polys):
    """Разрез пути в точках, где направления отрезков 200 м до и после расходятся > 20° (локальный максимум угла)."""
    k = int(round(BEND_K_M / A4.RES10))
    cos_t = math.cos(math.radians(BEND_DEG))
    out = []
    for p in polys:
        n = len(p)
        if n < 2 * k + 1:
            out.append(p)
            continue
        a, b = p[k:n - k] - p[:n - 2 * k], p[2 * k:] - p[k:n - k]
        cs = (a * b).sum(1) / np.maximum(np.hypot(*a.T) * np.hypot(*b.T), 1e-9)
        bad = cs < cos_t
        cuts = []
        if bad.any():
            lab, m = ndi.label(bad)
            for j in range(1, m + 1):
                idx = np.flatnonzero(lab == j)
                cuts.append(int(idx[np.argmin(cs[idx])]) + k)
        prev = 0
        for ci in cuts + [n - 1]:
            seg = p[prev:ci + 1]
            if len(seg) > 1:
                out.append(seg)
            prev = ci
    return [q for q in out if B2.plen_m(q) >= A2C.LINK_MIN_LEN_M]


def stitch(polys, lg, lo):
    """Сшивка LIRA: B2.bridges по сдвинутой карте (≥ 1 ⇔ logit ≥ низ; вне годных ≤ 0 — закрыто), B2.merge."""
    if not polys:
        return polys, 0, 0.0
    sc = (lg - lo + 1.0).astype("float32")
    ends, acc = B2.bridges(polys, sc, 1.0)
    merged, kmb = B2.merge(polys, ends, acc)
    return [m[0] for m in merged], len(acc), kmb


def stats(polys):
    if not polys:
        return {"линий": 0, "км": 0.0}
    ln = np.array([B2.plen_m(p) for p in polys])
    tort = np.array([B2.plen_m(p) / max(np.hypot(*(p[-1] - p[0])) * A4.RES10, 1e-9) for p in polys])
    return {"линий": len(polys), "км": float(ln.sum() / 1000), "медиана м": float(np.median(ln)),
            "среднее м": float(ln.mean()), "доля км в линиях ≥ 1 км": float(ln[ln >= 1000].sum() / ln.sum()),
            "извилистость медиана": float(np.median(tort)), "извилистость 90 %": float(np.quantile(tort, 0.9))}


def tract(cfg, lab, mx, lg, lo, hi, h1, cache):  # noqa: C901
    seed = min(hi, h1) if 1 in cfg else hi
    if seed not in cache:
        cache[seed] = paths(lab, mx, seed)
    polys = list(cache[seed])
    nb, kmb, nout = 0, 0.0, 0
    if 3 in cfg:                                   # сшивка ДО разреза: разрез не может быть отменён мостиком (регистратор п. 2)
        sc = (lg - lo + 1.0).astype("float32")
        if polys:
            ends, acc = B2.bridges(polys, sc, 1.0)
            nout = B2.bridges_out(ends, acc, sc, 1.0)
            merged, kmb = B2.merge(polys, ends, acc)
            polys, nb = [m[0] for m in merged], len(acc)
        polys = [p for p in polys if B2.plen_m(p) >= A2C.LINK_MIN_LEN_M]
    if 2 in cfg:
        polys = split_bends(polys)
    return polys, {"мостиков": nb, "км мостиков": kmb, "мостиков не целиком ≥ низ": nout}


def run():
    import pickle
    t0 = time.time()
    hi, _lo_u = A6._thr(JS)
    j6 = json.loads(JS.read_text(encoding="utf-8"))
    lo_of = {s: j6[s]["низ logit"] for s in TRAIN + ("utsjoki",)}
    log(f"LIN1 {time.strftime('%d.%m.%Y %H:%M')}: верх logit {hi:.2f}; низ по листам {lo_of}")
    pool = []
    pre = {}
    for s in TRAIN:
        v = _valid(s)
        lg, lab, mx, sz = prep(_load(f"{s}_fakeB"), v, lo_of[s])
        pool.append(mx[sz >= A2C.LINK_MIN_LEN_M / A4.RES10])      # только части ≥ 20 клеток (регистратор п. 1)
        pre[f"{s}_fakeB"] = (lg, lab, mx, lo_of[s])
    allmx = np.concatenate(pool)
    h1 = float(np.quantile(allmx, Q_SEED))
    log(f"  h₁ = Q{Q_SEED} max logit частей гребня ≥ 20 клеток подделки Б листов обучения = {h1:.2f} (частей {len(allmx)}); "
        f"затравка LIN1 = min(верх {hi:.2f}, h₁) = {min(hi, h1):.2f}")
    vu = _valid("utsjoki")
    for k in ("utsjoki_real", "utsjoki_fakeB", "utsjoki_uts_ins"):
        pre[k] = (*prep(_load(k), vu, lo_of["utsjoki"])[:3], lo_of["utsjoki"])
    va = _valid("anabar")
    pre["anabar_real"] = (*prep(_load("anabar_real"), va, lo_of["anabar"])[:3], lo_of["anabar"])
    log(f"  гребни готовы, {time.time() - t0:.0f} с")
    ex = pickle.loads((TMP / "utsjoki_uts_ins_extra.pkl").read_bytes())
    plan, truth = ex["plan"], ex["truth"]
    amps = np.array([p["amp"] for p in plan])
    rng_s = np.random.default_rng(A1.SEED_RANDOM)
    shifts = [(int(rng_s.integers(vu.shape[0])), int(rng_s.integers(vu.shape[1]))) for _ in range(A1.N_SHIFTS)]
    res = {"верх": hi, "h1": h1, "низ": lo_of}
    caches = {k: {} for k in pre}
    for name, cfg in CONFIGS.items():
        r = {}
        for k, (lg, lab, mx, lo) in pre.items():
            polys, extra = tract(cfg, lab, mx, lg, lo, hi, h1, caches[k])
            r[k] = {**stats(polys), **extra}
            if k == "utsjoki_real":
                keep_u = polys
            if k == "utsjoki_uts_ins":
                L = B2.rasterize(polys, lg.shape)
                cells, dirs = A1.line_dirs(L)
                cov = S1.recall_of_insertions(cells, dirs, truth, plan, A4.CONF_TOL_M, A4.TAU)
                covs = [S1.recall_of_insertions((cells + np.array(sh)) % np.array(vu.shape), dirs, truth, plan,
                                                A4.CONF_TOL_M, A4.TAU) for sh in shifts]
                rows = []
                for a_, b_ in zip(S1.AMP_BINS[:-1], S1.AMP_BINS[1:]):
                    sel = (amps >= a_) & (amps < b_) & np.isfinite(cov)
                    rows.append({"корзина": f"{a_:g}–{b_:g}σ", "врезок": int(sel.sum()),
                                 "найдено": int((cov[sel] >= S1.FOUND_FRAC).sum()),
                                 "доля": float(np.mean(cov[sel] >= S1.FOUND_FRAC)) if sel.any() else float("nan"),
                                 "сдвиги": float(np.mean([np.mean(c[sel] >= S1.FOUND_FRAC) for c in covs])) if sel.any() else float("nan")})
                sel = (amps >= 1.0) & np.isfinite(cov)
                r["(а)"] = rows
                r["(а) 1–8σ"] = {"врезок": int(sel.sum()), "найдено": int((cov[sel] >= S1.FOUND_FRAC).sum())}
        if name == "опора":                        # контроль: опора воспроизводит ANZ6 (регистратор)
            ku, kb = r["utsjoki_real"]["км"], r["utsjoki_fakeB"]["км"]
            ok = abs(ku - j6["utsjoki"]["снимок"]["км"]) <= 1.0 and abs(kb - j6["utsjoki"]["подделка Б"]["км"]) <= 0.1
            log(f"  контроль опоры: Утсйоки {ku:.1f} км (ANZ6 {j6['utsjoki']['снимок']['км']:.1f}), Б {kb:.2f} "
                f"(ANZ6 {j6['utsjoki']['подделка Б']['км']:.2f}) → {'совпадает' if ok else 'НЕ СОВПАДАЕТ — стоп'}")
            if not ok:
                raise SystemExit("опора не воспроизводит ANZ6")
        fb = sum(r[f"{s}_fakeB"]["км"] for s in TRAIN)
        r["доля шума Утсйоки"] = r["utsjoki_fakeB"]["км"] / max(r["utsjoki_real"]["км"], 1e-9)
        r["Б листов обучения, км"] = fb
        res[name] = r
        u = r["utsjoki_real"]
        log(f"\n{name}: Утсйоки {u['линий']} линий, {u['км']:.0f} км; длина медиана {u.get('медиана м', 0):.0f} м, "
            f"среднее {u.get('среднее м', 0):.0f} м; в линиях ≥ 1 км {u.get('доля км в линиях ≥ 1 км', 0):.2f}; "
            f"извилистость мед {u.get('извилистость медиана', 0):.2f}, 90 % {u.get('извилистость 90 %', 0):.2f}; "
            f"мостиков {u['мостиков']} (не целиком ≥ низ {u['мостиков не целиком ≥ низ']})")
        log(f"  шум: Утсйоки Б {r['utsjoki_fakeB']['км']:.1f} км, доля {r['доля шума Утсйоки']:.4f}; Б листов обучения "
            f"{fb:.1f} км; Анабар {r['anabar_real']['км']:.0f} км")
        log(f"  (а) 1–8σ: найдено {r['(а) 1–8σ']['найдено']} из {r['(а) 1–8σ']['врезок']}; по корзинам "
            + "; ".join(f"{x['корзина']} {x['найдено']}/{x['врезок']} ({x['доля']:.2f}, сдвиги {x['сдвиги']:.3f})" for x in r["(а)"]))
        np.save(OUT_DIR / f"линии_utsjoki_{name}.npy", np.array(keep_u, dtype=object), allow_pickle=True)
        (OUT_DIR / "lin1_итог.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"LIN1 готово за {(time.time() - t0) / 60:.0f} мин")


if __name__ == "__main__":
    if "--logits" in sys.argv:
        logits()
    elif "--run" in sys.argv:
        run()
