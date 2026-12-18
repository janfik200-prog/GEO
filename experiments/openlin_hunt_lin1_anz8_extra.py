"""Дополнение к охотнику LIN1/ANZ8: пик 80 м в карте score; состав 55 почти прямых кусков LIN1."""
import numpy as np
from scipy import ndimage as ndi
from experiments import openlin_hunt_lin1_anz8 as H

log = H.log_to("outputs/fam/anz8/_охотник_ANZ8_доп.log")
for site in ("utsjoki", "anabar"):
    for tag in ("anz6", "anz8"):
        z = np.load(f"outputs/fam/{tag}/anz1_{site}.npz")["score"]
        res = []
        for r0, c0 in ((1500, 1500), (3000, 4500), (5000, 6000), (2000, 5500)):
            sc = z[r0:r0 + 1500, c0:c0 + 1500].astype("float32")
            for ax in (0, 1):
                prof = sc.mean(ax) - 0
                prof = prof - ndi.uniform_filter1d(prof, 41)
                P = np.abs(np.fft.rfft(prof * np.hanning(len(prof)))) ** 2; f = np.fft.rfftfreq(len(prof))
                pk = P[np.abs(f - 0.125) < 0.003].max()
                nb = np.median(P[((f > 0.10) & (f < 0.115)) | ((f > 0.135) & (f < 0.15))])
                pk4 = P[np.abs(f - 0.25) < 0.003].max(); nb4 = np.median(P[((f > 0.22) & (f < 0.24)) | ((f > 0.26) & (f < 0.28))])
                res.append((pk / nb, pk4 / nb4))
        a = np.array(res)
        log(f"{site} {tag}: пик 80 м (0.125) / соседи: медиана {np.median(a[:, 0]):.1f}, макс {a[:, 0].max():.1f}; пик 40 м (0.25): медиана {np.median(a[:, 1]):.1f}, макс {a[:, 1].max():.1f}")

# 55 почти прямых кусков LIN1
L, meta = H.site_layers("utsjoki")
polys = H.load_polys("outputs/fam/lin1/линии_utsjoki_LIN1.npy", meta)
S = H.Set(polys, meta["shape"])
sel = np.flatnonzero(np.isfinite(S.curv) & (S.len_km >= 1) & (S.curv < 0.005))
bshare, azs, lens = [], [], []
for i in sel:
    p = polys[i]; s = np.hypot(*np.diff(p, axis=0).T)
    bshare.append(s[s > 1.5].sum() / s.sum()); azs.append(S.az[i]); lens.append(S.len_km[i])
bshare = np.array(bshare)
log(f"\nLIN1 почти прямые куски (>=1 км, кривизна <0.5 %): {len(sel)}, км {sum(lens):.0f}; доля пути в мостиках: "
    f"медиана {np.median(bshare):.2f}; кусков с мостиками >= 30 % пути: {(bshare >= .3).sum()}; без мостиков: {(bshare == 0).sum()}; "
    f"азимуты: {np.round(np.sort(azs)).astype(int).tolist()}")
anyl = L["шов снимка"] | L["граница ЦМР"] | L["рамка/дыры"]
fa = np.bincount(S.comp, S.near_frac(anyl), minlength=len(polys)) / S.n
log(f"из них >= 50 % в 60 м от шва/ЦМР/рамки: {(fa[sel] >= .5).sum()}; >=10 %: {(fa[sel] >= .1).sum()}")
# нуль для мостиков у шва (число мостиков >=50 % у шва)
b = []
for p in polys:
    s = np.hypot(*np.diff(p, axis=0).T)
    for i in np.flatnonzero(s > 1.5):
        b.append((p[i], p[i + 1]))
a_ = np.array([x[0] for x in b]); b_ = np.array([x[1] for x in b])
Hh, Ww = meta["shape"]; rng = np.random.default_rng(5)
def cnt(dr, dc):
    k = 0
    for u, v in zip(a_, b_):
        n = max(int(np.ceil(np.hypot(*(v - u)))), 1); t = np.linspace(0, 1, n + 1)[:, None]; q = u + t * (v - u)
        r = np.clip(np.round(q[:, 0]).astype(int), 0, Hh - 1); c = np.clip(np.round(q[:, 1]).astype(int), 0, Ww - 1)
        k += L["шов снимка"][(r + dr) % Hh, (c + dc) % Ww].mean() >= .5
    return k
o = cnt(0, 0); nu = [cnt(int(rng.integers(300, Hh - 300)), int(rng.integers(300, Ww - 300))) for _ in range(40)]
log(f"мостиков LIN1 >=50 % у шва: {o}; сдвиговый нуль {np.mean(nu):.1f} (макс {max(nu)}) из {len(b)}")
