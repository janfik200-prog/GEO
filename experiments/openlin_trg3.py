"""TRG3: видят ли «широкие линейные карты» широкую ложбину как линию — проба входных карт без сети (Артур 08.12.2026).

Объявление audit/TRG3_DECLARATION.md. Описательно, в счётчик не входит. Карты строятся тем же кодом, что нынешние
линейные каналы сети (ridge_dir, local_norm_nz, направленные интегралы), но на широких масштабах.
Мера: медиана по полосам 60 м max карты в ±(w/2+60 м) вокруг оси = v; та же фигура в 40 местах куска без врезки = v₀;
P = доля v₀ ≥ v (0 — ложбина выделяется из фона).

    python -m experiments.openlin_trg3 --run
"""
from __future__ import annotations

from experiments import openlin_trg1 as T1                    # первым: шаг 10 м, I.WIG_SD_M = 0

import collections  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

A4, I, S = T1.A4, T1.I, T1.S
A3 = A4.A3
TRG3_N_TESTS = 0
OUT_DIR = Path("outputs/fam/trg3")
RES, P, P3, OFF = T1.RES, T1.P, T1.P3, T1.OFF
LEN_M, END_M, TOL_M, BIN_M = 3000.0, 200.0, 60.0, 60.0
WIDTHS = (50.0, 100.0, 250.0, 500.0, 1000.0)
ANG = {"поперёк солнца": 1.0, "вдоль солнца": 0.0}
AMPS = (1.0, 3.0)
IMG_SIG = (125.0, 250.0)
DEM_SIG = (250.0, 500.0)
WIDE_L_M = 2000.0
N_NULL = 40
NULL_EDGE_M = 1600.0
REF_IDX = {8: "ALOS_тёмн", 9: "ALOS_светл", 10: "снимок_тёмн20", 11: "снимок_светл20",
           12: "ориент_тёмн200", 13: "ориент_тёмн1000", 14: "ориент_светл200", 15: "ориент_светл1000"}


def log(msg):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(msg, flush=True)
    with open(OUT_DIR / "_trg3.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def oriented(r, L_m):
    """max − медиана по 32 направлениям интеграла по длине L (как A3.oriented_maps)."""
    import torch
    import torch.nn.functional as F
    dev = A3.A1.device()
    x = torch.from_numpy(r.astype("float32"))[None, None].to(dev)
    k = torch.from_numpy(A3._line_kernels(L_m)).to(dev)
    p = k.shape[-1] // 2
    xp = F.pad(x, [p] * 4, mode="reflect")
    H = r.shape[0]
    parts = []
    for a in range(0, H, 256):
        y = F.conv2d(xp[:, :, a:min(a + 256, H) + 2 * p], k)[0]
        parts.append((y.max(0).values - y.median(0).values).cpu().numpy())
    return np.concatenate(parts, 0)


def wide_maps(img, dem, valid):
    out = {}
    base = {}
    for s_m in IMG_SIG:
        for sg, nm in ((+1, "тёмн"), (-1, "светл")):
            r = A3.C1.ridge_dir(img, (s_m,), sg)[0]
            base[f"снимок_{nm}_σ{s_m:.0f}"] = A3.C2.local_norm_nz(r, valid, RES, max(2000.0, 8 * s_m))
    d = np.where(np.isfinite(dem), dem, np.nanmedian(dem))
    for s_m in DEM_SIG:
        r = A3.C1.ridge_dir(d, (s_m,), +1)[0]
        base[f"рельеф_ложб_σ{s_m:.0f}"] = A3.C2.local_norm_nz(r, valid, RES, max(2000.0, 8 * s_m))
    for k, m in base.items():
        m = np.where(valid & np.isfinite(m), m, np.nanmin(m[valid]))
        out[k] = m
        out[f"ориент2000_{k}"] = oriented(m, WIDE_L_M)
    return out


def band_v(M, center, az, w):
    """Медиана по полосам 60 м max M в ±(w/2+60 м)."""
    u, n = S._frame(az)
    h = LEN_M / 2 - END_M
    half = w / 2 + TOL_M
    r0, r1 = int(max(center[0] - (h + half) / RES - 2, 0)), int(min(center[0] + (h + half) / RES + 3, M.shape[0]))
    c0, c1 = int(max(center[1] - (h + half) / RES - 2, 0)), int(min(center[1] + (h + half) / RES + 3, M.shape[1]))
    rr, cc = np.mgrid[r0:r1, c0:c1]
    dr, dc = (rr - center[0]) * RES, (cc - center[1]) * RES
    s, t = dr * u[0] + dc * u[1], dr * n[0] + dc * n[1]
    m = (np.abs(s) <= h) & (np.abs(t) <= half)
    b = np.floor((s[m] + h) / BIN_M).astype(int)
    mx = np.full(b.max() + 1, -np.inf)
    np.maximum.at(mx, b, M[r0:r1, c0:c1][m])
    return float(np.median(mx[np.isfinite(mx)]))


def run():
    from src.detection_limit import robust_sigma
    t0 = time.time()
    img, dem, raw, valid, meta = A4.load_site10("anabar")
    sig = (robust_sigma(img[valid]), S.relief_sigma(dem, valid))
    pl = T1.places(img, valid, meta, np.random.default_rng(T1.SEED))
    az = {k: T1.az_for(v) for k, v in ANG.items()}
    log(f"TRG3 {time.strftime('%d.%m.%Y %H:%M')}: σ {sig}; куски {pl}; азимуты {az}; устройство {A3.A1.device()}")
    rows = []
    rng = np.random.default_rng(8120)
    cen = (P / 2 - OFF, P / 2 - OFF)
    e = NULL_EDGE_M / RES

    def maps(i, d, a, v):
        X = A4.feats(i, d, a, v).astype("float32")
        out = {nm: X[j] for j, nm in REF_IDX.items()}
        out.update(wide_maps(np.asarray(i, "float64"), np.asarray(d, "float64"), v))
        return out

    for k, (r, c) in enumerate(pl):
        sl = (slice(r, r + P), slice(c, c + P))
        ci, cd, cr, cv = img[sl].copy(), dem[sl].copy(), raw[sl].copy(), valid[sl].copy()
        mid = (slice(OFF, OFF + P3), slice(OFF, OFF + P3))
        t1 = time.time()
        M0 = maps(ci[mid], cd[mid], cr[mid], cv[mid])
        nulls = [(float(rng.uniform(e, P3 - e)), float(rng.uniform(e, P3 - e))) for _ in range(N_NULL)]
        null_v = {(nm, ang, w): np.array([band_v(M, q, az[ang], w) for q in nulls])
                  for nm, M in M0.items() for ang in ANG for w in WIDTHS}
        log(f"  кусок {k}: фон и нуль {time.time() - t1:.0f} с")
        for ang in ANG:
            for w in WIDTHS:
                for amp in AMPS:
                    ins = T1.trough(az[ang], w, amp)
                    i2, d2, a2, _t = I.apply_plan6(ci, cd, cr, [ins], *sig, RES, cv, sun_az=T1.SUN_AZ)
                    a2[~np.isfinite(cr)] = np.nan
                    M = maps(i2[mid], d2[mid], a2[mid], cv[mid])
                    for nm, Mm in M.items():
                        v = band_v(Mm, cen, az[ang], w)
                        v0 = null_v[(nm, ang, w)]
                        rows.append(dict(кусок=k, карта=nm, опорная=nm in REF_IDX.values(), угол=ang, ширина=w,
                                         контраст=amp, P=float(np.mean(v0 >= v)),
                                         z=float((v - np.median(v0)) / max(robust_sigma(v0), 1e-9))))
            log(f"  кусок {k}, {ang}: {time.time() - t1:.0f} с")
        (OUT_DIR / "trg3_строки.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    summary(rows)
    log(f"TRG3 готово за {(time.time() - t0) / 60:.0f} мин")


def summary(rows):
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["карта"], r["опорная"], r["угол"], r["ширина"], r["контраст"])].append((r["P"], r["z"]))
    agg = {k: (float(np.mean([x[0] for x in v])), float(np.median([x[1] for x in v]))) for k, v in g.items()}
    ref = {k: v for k, v in agg.items() if k[1] and k[2] == "поперёк солнца" and k[3] == 250.0 and k[4] == 3.0}
    p_star = min(v[0] for v in ref.values())
    log(f"\nОриентир P* = {p_star:.3f} — наименьшее P опорных карт, 250 м поперёк солнца 3σ "
        f"({min(ref, key=lambda k: ref[k][0])[0]})")
    names = list(dict.fromkeys(k[0] for k in agg))
    for ang in ANG:
        for amp in AMPS:
            log(f"\nP (среднее по кускам; z медиана), {ang}, {amp:.0f}σ")
            log("  " + "карта".ljust(34) + "".join(f"{w:>14.0f}" for w in WIDTHS))
            for nm in names:
                ref_ = next(k[1] for k in agg if k[0] == nm)
                cells = "".join(f"{agg[(nm, ref_, ang, w, amp)][0]:7.3f} ({agg[(nm, ref_, ang, w, amp)][1]:4.1f})" for w in WIDTHS)
                log("  " + (("· " if ref_ else "  ") + nm).ljust(34) + cells)
    wide = [nm for nm in names if not next(k[1] for k in agg if k[0] == nm)]
    ok = {w: [nm for nm in wide if agg[(nm, False, "поперёк солнца", w, 3.0)][0] <= p_star] for w in (500.0, 1000.0)}
    both = [nm for nm in ok[500.0] if nm in ok[1000.0]]                      # одна и та же карта на обеих ширинах (регистратор п. 3)
    log(f"\nШирокие карты с P ≤ P* (поперёк, 3σ): 500 м — {ok[500.0] or 'нет'}; 1000 м — {ok[1000.0] or 'нет'}; "
        f"на обеих — {both or 'нет'}")
    per = collections.defaultdict(dict)
    for r in rows:
        if r["угол"] == "поперёк солнца" and r["контраст"] == 3.0:
            per[(r["карта"], r["ширина"])][r["кусок"]] = r["P"]
    log("P по кускам (поперёк, 3σ): опорные на 250 м; широкие на 500 и 1000 м")
    for (nm, w), d in sorted(per.items(), key=str):
        if (w == 250.0 and nm in REF_IDX.values()) or (w in (500.0, 1000.0) and nm not in REF_IDX.values()):
            log(f"  {nm} {w:.0f} м: " + " ".join(f"{d[k]:.3f}" for k in sorted(d)))
    (OUT_DIR / "trg3_итог.json").write_text(json.dumps(
        {"P*": p_star, "P_z": {" | ".join(map(str, k)): v for k, v in agg.items()}, "прошли": ok, "на_обеих": both},
        ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if "--run" in sys.argv:
        run()
