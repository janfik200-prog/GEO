"""Проверочный (не тракт): приборные и ложные прямые в наборах LIN1 и ANZ8 (сетка 10 м).

Слои (всё вне входа тракта): шов снимка (смена count внутри данных), граница плиток ЦМР (целые градусы),
рамка листа / дыры композита, полосы у рамки 500 м и 1 км. Мера — доля точек линий (шаг ~10 м) в 60 м от слоя
против сдвигового нуля по тору; куски = полилинии набора. Мостики LIN1 = звенья с шагом > 1,5 клетки.
Запуск:  python -m experiments.openlin_hunt_lin1_anz8 lin1|anz8
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from experiments.openlin_artifact_battery import dem_tile_edges

RES = 10.0
NEAR = 6            # 60 м = CONF_TOL_M
N_SHIFT = 200
COMP = Path("datacache/s2_lowsun/composite")


def log_to(path):
    def f(m=""):
        print(m, flush=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(m + "\n")
    return f


def dilate(m, k=NEAR):
    return ndi.binary_dilation(m, np.ones((3, 3), bool), iterations=k)


def site_layers(site):
    z = np.load(COMP / f"winter_{site}_10m_лист_родн.npz")
    cnt, sh = z["count"], z["shade"]
    valid = (cnt > 0) & np.isfinite(sh)
    H, W = valid.shape
    seam = np.zeros(valid.shape, bool)
    seam[:, :-1] |= (cnt[:, :-1] != cnt[:, 1:]) & valid[:, :-1] & valid[:, 1:]
    seam[:-1, :] |= (cnt[:-1, :] != cnt[1:, :]) & valid[:-1, :] & valid[1:, :]
    edges, _ = dem_tile_edges((H, W), RES, float(z["x0"]), float(z["y_top"]), int(z["epsg"]))
    frame = np.zeros(valid.shape, bool)
    frame[:NEAR], frame[-NEAR:], frame[:, :NEAR], frame[:, -NEAR:] = True, True, True, True
    frame |= dilate(~valid) & valid
    b500 = np.zeros(valid.shape, bool); b1k = np.zeros(valid.shape, bool)
    for a, n in ((b500, 50), (b1k, 100)):
        a[:n], a[-n:], a[:, :n], a[:, -n:] = True, True, True, True
    L = {"шов снимка": dilate(seam), "граница ЦМР": dilate(edges), "рамка/дыры": frame,
         "полоса 500 м у рамки": b500, "полоса 1 км у рамки": b1k}
    meta = dict(x0=float(z["x0"]), yt=float(z["y_top"]), shape=(H, W), sun=float(np.mean(z["azimuth"])),
                valid=float(valid.mean()), seam=float(seam.mean()))
    return L, meta


def densify(p):
    """Вершины (строка, столбец) -> точки через ~1 клетку."""
    d = np.hypot(*np.diff(p, axis=0).T)
    out = [p[:1]]
    for i, s in enumerate(d):
        n = max(int(np.ceil(s)), 1)
        t = (np.arange(1, n + 1) / n)[:, None]
        out.append(p[i] + t * (p[i + 1] - p[i]))
    return np.concatenate(out)


def load_polys(path, meta):
    path = Path(path)
    if path.suffix == ".npy":
        return [np.asarray(p, float) for p in np.load(path, allow_pickle=True)]
    import geopandas as gpd
    out = []
    for g in gpd.read_file(path).geometry:
        for part in (g.geoms if g.geom_type.startswith("Multi") else [g]):
            xy = np.asarray(part.coords)
            out.append(np.stack([(meta["yt"] - xy[:, 1]) / RES - 0.5, (xy[:, 0] - meta["x0"]) / RES - 0.5], 1))
    return out


def az_of(dr, dc):
    return np.degrees(np.arctan2(dc, -dr)) % 180.0


class Set:
    def __init__(self, polys, shape):
        self.polys = polys
        dens = [densify(p) for p in polys]
        self.n = np.array([len(d) for d in dens])
        self.comp = np.repeat(np.arange(len(dens)), self.n)
        P = np.concatenate(dens)
        self.r = np.clip(np.round(P[:, 0]).astype(int), 0, shape[0] - 1)
        self.c = np.clip(np.round(P[:, 1]).astype(int), 0, shape[1] - 1)
        N = len(dens)
        az = np.zeros(N); curv = np.full(N, np.nan); ln = np.zeros(N)
        for i, d in enumerate(dens):
            if len(d) < 3:
                continue
            q = d - d.mean(0)
            vt = np.linalg.svd(q, full_matrices=False)[2]
            t = q @ vt[0]
            L = t.max() - t.min()
            az[i] = az_of(vt[0][0], vt[0][1])
            ln[i] = L * RES / 1000
            curv[i] = np.abs(q @ vt[1]).mean() / max(L, 1e-9)
        self.az, self.curv, self.len_km = az, curv, ln
        self.path_km = self.n * RES / 1000     # длина пути (клетки ~ 10 м; диагональ занижена до 1.41)
        p = [np.hypot(*np.diff(q, axis=0).T).sum() * RES / 1000 for q in polys]
        self.path_km = np.array(p)

    def near_frac(self, layer, dr=0, dc=0):
        H, W = layer.shape
        return layer[(self.r + dr) % H, (self.c + dc) % W]


def az_stats(az, w, lab=""):
    t = np.radians(2 * az)
    R = np.hypot((np.sin(t) * w).sum(), (np.cos(t) * w).sum()) / max(w.sum(), 1e-9)
    h = np.histogram(az, bins=12, range=(0, 180), weights=w)[0]
    ax = np.minimum.reduce([np.abs(az - 0), np.abs(az - 180), np.abs(az - 90)]) <= 2.0
    diag = (np.abs(az - 45) <= 2) | (np.abs(az - 135) <= 2)
    return R, 100 * h / max(h.sum(), 1e-9), w[ax].sum() / max(w.sum(), 1e-9), w[diag].sum() / max(w.sum(), 1e-9)


def analyse(name, S, layers, log, base_mask=None):
    H, W = layers["шов снимка"].shape
    rng = np.random.default_rng(23)
    shifts = [(int(rng.integers(300, H - 300)), int(rng.integers(300, W - 300))) for _ in range(N_SHIFT)]
    log(f"\n--- {name}: {len(S.polys)} линий, путь {S.path_km.sum():.0f} км, точек {len(S.r)}, медиана линии "
        f"{np.median(S.path_km) * 1000:.0f} м")
    res = {"линий": len(S.polys), "км": float(S.path_km.sum())}
    log(f"{'слой':24s} {'площадь':>8s} {'доля точек':>10s} {'нуль':>7s} {'95-й':>7s} {'x':>5s} {'p':>7s} | {'длина кусков>=50% у слоя':>26s} {'нуль':>6s}")
    for k, Ly in layers.items():
        v = S.near_frac(Ly).mean()
        nu = np.array([S.near_frac(Ly, a, b).mean() for a, b in shifts])
        fr = np.bincount(S.comp, S.near_frac(Ly), minlength=len(S.polys)) / S.n >= 0.5
        lv = S.path_km[fr].sum() / S.path_km.sum()
        ln = []
        for a, b in shifts[:60]:
            f2 = np.bincount(S.comp, S.near_frac(Ly, a, b), minlength=len(S.polys)) / S.n >= 0.5
            ln.append(S.path_km[f2].sum() / S.path_km.sum())
        p = (1 + (nu >= v).sum()) / (1 + N_SHIFT)
        log(f"{k:24s} {100 * Ly.mean():7.2f}% {100 * v:9.2f}% {100 * nu.mean():6.2f}% {100 * np.quantile(nu, .95):6.2f}% "
            f"{v / Ly.mean():5.2f} {p:7.4f} | {100 * lv:25.2f}% {100 * np.mean(ln):5.2f}%")
        res[k] = {"доля": float(v), "нуль": float(nu.mean()), "p": float(p), "куски_у_слоя": float(lv)}
    k = S.curv; ok = np.isfinite(k) & (S.len_km > 0)
    big = ok & (S.len_km >= 1.0)
    q = np.percentile(k[big], [1, 10, 50, 90]) if big.any() else [np.nan] * 4
    ult = ok & (k < 0.005) & (S.len_km >= 3.0)
    ult1 = big & (k < 0.005)
    log(f"кривизна кусков >= 1 км ({int(big.sum())}): 1/10/50/90 % = " + "/".join(f"{100 * x:.2f}" for x in q) +
        f" %; ультрапрямых (<0.5 %, >=3 км): {int(ult.sum())}; (<0.5 %, >=1 км): {int(ult1.sum())}; "
        f"макс. длина куска {S.len_km.max():.1f} км")
    res["ультрапрямых_3км"] = int(ult.sum()); res["ультрапрямых_1км"] = int(ult1.sum())
    # прямые >=1 км у шва/ЦМР/рамки
    anyl = layers["шов снимка"] | layers["граница ЦМР"] | layers["рамка/дыры"]
    fa = np.bincount(S.comp, S.near_frac(anyl), minlength=len(S.polys)) / S.n >= 0.5
    st = ok & (S.len_km >= 1.0) & (k < 0.01) & fa
    log(f"куски >= 1 км, кривизна < 1 %, >= 50 % в 60 м от шва/ЦМР/рамки: {int(st.sum())} ({S.path_km[st].sum():.1f} км); "
        f"всех кусков у шва/ЦМР/рамки {int(fa.sum())} ({100 * S.path_km[fa].sum() / S.path_km.sum():.2f} % длины)")
    res["прямые_у_слоёв"] = int(st.sum())
    R, h, ax, dg = az_stats(S.az[ok], S.path_km[ok])
    log(f"азимуты (0=С, 90=В), R = {R:.2f}; сектора 15°: " + " ".join(f"{x:.0f}" for x in h) +
        f"; доля длины в ±2° от 0/90/180: {100 * ax:.1f} % (случайно 6.7 %), от 45/135: {100 * dg:.1f} % (4.4 %)")
    res["R"] = float(R); res["сектора"] = h.tolist(); res["ось_0_90"] = float(ax)
    # новые относительно базы
    if base_mask is not None:
        newp = ~base_mask[S.r, S.c]
        fn = newp.mean()
        log(f"новых точек (дальше 60 м от базы): {100 * fn:.1f} % ({fn * S.path_km.sum():.0f} км)")
        row = {}
        for kk in ("шов снимка", "граница ЦМР", "рамка/дыры", "полоса 500 м у рамки", "полоса 1 км у рамки"):
            nl = layers[kk][S.r, S.c]
            row[kk] = (float(nl[newp].mean()), float(nl[~newp].mean()), float(layers[kk].mean()))
        log("у слоёв: новые / старые / площадь: " + "; ".join(f"{a} {100 * x[0]:.2f}/{100 * x[1]:.2f}/{100 * x[2]:.2f}%" for a, x in row.items()))
        nc = np.bincount(S.comp, newp, minlength=len(S.polys)) / S.n >= 0.8
        okn = ok & nc
        R2, h2, ax2, dg2 = az_stats(S.az[okn], S.path_km[okn])
        log(f"азимуты целиком новых кусков ({int(okn.sum())}, {S.path_km[okn].sum():.0f} км): R = {R2:.2f}; "
            + " ".join(f"{x:.0f}" for x in h2) + f"; ось 0/90 {100 * ax2:.1f} %")
        res["новые"] = {"доля": float(fn), "слои": row, "R": float(R2), "сектора": h2.tolist()}
    return res


def bridges(S, layers, log):
    """Звенья с шагом > 1,5 клетки в исходных полилиниях LIN1."""
    segs = []
    for p in S.polys:
        d = np.diff(p, axis=0)
        s = np.hypot(*d.T)
        for i in np.flatnonzero(s > 1.5):
            segs.append((p[i], p[i + 1], s[i]))
    if not segs:
        log("мостиков нет"); return {}
    a = np.array([x[0] for x in segs]); b = np.array([x[1] for x in segs]); L = np.array([x[2] for x in segs])
    log(f"\nзвенья с шагом > 1.5 клетки (мостики): {len(L)}, длина м: мед {np.median(L) * RES:.0f}, "
        f"90 % {np.percentile(L, 90) * RES:.0f}, макс {L.max() * RES:.0f}, сумма {L.sum() * RES / 1000:.1f} км")
    az = az_of(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])
    w = L
    R, h, ax, dg = az_stats(az, w)
    log(f"азимуты мостиков: R = {R:.2f}; " + " ".join(f"{x:.0f}" for x in h) + f"; ось 0/90 {100 * ax:.1f} %, 45/135 {100 * dg:.1f} %")
    H, W = layers["шов снимка"].shape
    out = {"мостиков": len(L), "км": float(L.sum() * RES / 1000), "ось_0_90": float(ax), "R": float(R)}
    pts, comp = [], []
    for i, (u, v, l) in enumerate(segs):
        n = max(int(np.ceil(l)), 1)
        t = (np.arange(n + 1) / n)[:, None]
        q = u + t * (v - u); pts.append(q); comp.append(np.full(len(q), i))
    P = np.concatenate(pts); comp = np.concatenate(comp)
    r = np.clip(np.round(P[:, 0]).astype(int), 0, H - 1); c = np.clip(np.round(P[:, 1]).astype(int), 0, W - 1)
    rng = np.random.default_rng(23)
    shifts = [(int(rng.integers(300, H - 300)), int(rng.integers(300, W - 300))) for _ in range(N_SHIFT)]
    for k in ("шов снимка", "граница ЦМР", "рамка/дыры", "полоса 500 м у рамки", "полоса 1 км у рамки"):
        Ly = layers[k]
        v = Ly[r, c].mean()
        nu = np.array([Ly[(r + x) % H, (c + y) % W].mean() for x, y in shifts])
        fr = np.bincount(comp, Ly[r, c], minlength=len(L)) / np.bincount(comp, minlength=len(L)) >= 0.5
        log(f"  мостики у слоя «{k}»: точек {100 * v:.2f} % (нуль {100 * nu.mean():.2f}, 95-й {100 * np.quantile(nu, .95):.2f}, "
            f"площадь {100 * Ly.mean():.2f}), мостиков >=50 % у слоя: {int(fr.sum())} из {len(L)}")
        out[k] = {"доля": float(v), "нуль": float(nu.mean()), "мостиков_у": int(fr.sum())}
    long_ = L * RES >= 500
    log(f"  мостиков >= 500 м: {int(long_.sum())}; из них у шва/ЦМР/рамки ≥50 %: " +
        str(int((np.bincount(comp, (layers['шов снимка'] | layers['граница ЦМР'] | layers['рамка/дыры'])[r, c], minlength=len(L))
                 / np.bincount(comp, minlength=len(L)) >= 0.5)[long_].sum())))
    return out


def main():
    which = sys.argv[1]
    t0 = time.time()
    if which == "lin1":
        out = Path("outputs/fam/lin1"); log = log_to(out / "_охотник_LIN1.log")
        L, meta = site_layers("utsjoki")
        log(f"Утсйоки: сетка {meta['shape']}, годных {100 * meta['valid']:.2f} %, шов {100 * meta['seam']:.2f} % ячеек, "
            f"солнце ~{meta['sun']:.0f}°; слои готовы {time.time() - t0:.0f} с")
        sets = {"опора": "линии_utsjoki_опора.npy", "только 1": "линии_utsjoki_только 1.npy",
                "только 2": "линии_utsjoki_только 2.npy", "только 3": "линии_utsjoki_только 3.npy",
                "LIN1": "линии_utsjoki_LIN1.npy"}
        S = {k: Set(load_polys(out / f, meta), meta["shape"]) for k, f in sets.items()}
        from skimage.draw import line as dline
        base = np.zeros(meta["shape"], bool)
        for p in S["опора"].polys:
            q = np.round(p).astype(int)
            for (a, b), (c_, d) in zip(q[:-1], q[1:]):
                rr, cc = dline(a, b, c_, d); ok = (rr >= 0) & (rr < base.shape[0]) & (cc >= 0) & (cc < base.shape[1]); base[rr[ok], cc[ok]] = True
        base = dilate(base)
        res = {}
        for k in S:
            res[k] = analyse(k, S[k], L, log, None if k == "опора" else base)
        res["мостики_3"] = bridges(S["только 3"], L, log)
        res["мостики_LIN1"] = bridges(S["LIN1"], L, log)
        (out / "_охотник_LIN1.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        out = Path("outputs/fam/anz8"); log = log_to(out / "_охотник_ANZ8.log")
        for site in ("utsjoki", "anabar"):
            L, meta = site_layers(site)
            log(f"\n===== {site}: сетка {meta['shape']}, годных {100 * meta['valid']:.2f} %, шов {100 * meta['seam']:.2f} %, "
                f"солнце ~{meta['sun']:.0f}°")
            from skimage.draw import line as dline
            Sx = {}
            for tag, d in (("ANZ6", "outputs/fam/anz6"), ("ANZ8", "outputs/fam/anz8")):
                Sx[tag] = Set(load_polys(f"{d}/anz1_{site}.gpkg", meta), meta["shape"])
            base = np.load("outputs/fam/anz6/anz1_%s.npz" % site)["lines"]
            base = dilate(base)
            res = {}
            for tag in ("ANZ6", "ANZ8"):
                res[tag] = analyse(f"{site} {tag}", Sx[tag], L, log, None if tag == "ANZ6" else base)
            # решётка 40 м
            for tag, d in (("ANZ6", "outputs/fam/anz6"), ("ANZ8", "outputs/fam/anz8")):
                z = np.load(f"{d}/anz1_{site}.npz"); m = z["lines"]; r, c = np.nonzero(m)
                hr = np.bincount(r % 4, minlength=4) / len(r); hc = np.bincount(c % 4, minlength=4) / len(c)
                hr8 = np.bincount(r % 8, minlength=8) / len(r); hc8 = np.bincount(c % 8, minlength=8) / len(c)
                sc = z["score"][2000:5000, 2500:6000].astype("float32")
                out_f = []
                for ax in (0, 1):
                    prof = sc.mean(ax) if ax == 0 else sc.mean(1)
                    prof = prof - ndi.uniform_filter1d(prof, 41)
                    P = np.abs(np.fft.rfft(prof * np.hanning(len(prof)))) ** 2
                    f = np.fft.rfftfreq(len(prof))
                    sel = lambda f0: P[(np.abs(f - f0) < 0.004)].max()
                    bg = np.median(P[(f > 0.05) & (f < 0.45)])
                    out_f.append({f"f={f0}": float(sel(f0) / bg) for f0 in (0.25, 0.125)})
                log(f"{site} {tag} решётка 40 м: линий-клеток {len(r)}; доли r mod 4 {np.round(hr, 3).tolist()} c mod 4 {np.round(hc, 3).tolist()} "
                    f"(равномерно 0.25); max откл. mod 8 r {abs(hr8 - .125).max():.4f} c {abs(hc8 - .125).max():.4f}; "
                    f"пики профиля score / медиана спектра: строки {out_f[0]}, столбцы {out_f[1]}")
                res[tag]["решётка"] = {"r4": hr.tolist(), "c4": hc.tolist(), "пики": out_f}
            (out / f"_охотник_ANZ8_{site}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"готово {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
