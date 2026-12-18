"""Правила Анфисы-сети ANZ4: что каждое из 42 правил делает на настоящем снимке (описательно, для доклада).

Слой AZConv в режиме local_hyperbolic: в каждой клетке x для правила r
  μ_r(x) = softmax_r(gate_conv(x))             — нечёткая принадлежность клетки правилу («ЕСЛИ»),
  θ_r(x), масштаб b_r(x), вытянутость h_r(x)   — из geometry_conv(x) («ТО»: вытянутое окно под углом θ),
  окно exp(−u²/σu² − s²/σs²), σu = b·e^h, σs = b·e^−h, вытянутость σu/σs = e^{2h} ≤ e² ≈ 7.4.
Мера согласия направления: угол между θ_r и направлением структуры снимка (тензор структуры shade) в клетках, где
правило главное; случайное направление дало бы медиану 45°.
Запуск: python -m experiments.openlin_anz4_rules
"""
import json
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

import experiments.openlin_anz4 as A4

DST = A4.OUT / "anz4" / "правила"
FEAT = A4.OUT / "anz4" / "_tmp_сохр" / "anabar_real_X.npy"
WIN = 3                                   # окно Анабара 3 по сетке окон ANZ4 (не окна геолога)


def main():
    DST.mkdir(exist_ok=True)
    net = A4.load_net4(A4.OUT / "anz4" / "anz4_net.pt").cpu().eval()
    X = np.load(FEAT, mmap_mode="r")
    _c, H, W = X.shape
    wp = 800
    i, j = (WIN - 1) // 3, (WIN - 1) % 3
    r0, c0 = int((i + 0.5) * H / 3 - wp / 2), int((j + 0.5) * W / 3 - wp / 2)
    x = torch.from_numpy(np.ascontiguousarray(X[:, r0:r0 + wp, c0:c0 + wp]).astype("float32"))[None]
    img = A4.S1.load_site("anabar")[0][r0:r0 + wp, c0:c0 + wp].astype("float64")
    # направление структуры снимка: тензор структуры (σ 1 клетка производные, σ 3 клетки окно)
    gx, gy = ndi.gaussian_filter(img, 1, order=(0, 1)), ndi.gaussian_filter(img, 1, order=(1, 0))
    jxx, jyy, jxy = (ndi.gaussian_filter(a, 3) for a in (gx * gx, gy * gy, gx * gy))
    edge_dir = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2       # вдоль края (перпендикуляр к градиенту)
    coher = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-12)
    from experiments.ext_anza.azconv import AZConv2d
    layers, captured = [], {}
    for name, mod in net.named_modules():
        if isinstance(mod, AZConv2d):
            layers.append((name, mod))
            mod.register_forward_pre_hook(lambda m, inp, n=name: captured.__setitem__(n, inp[0].detach()))
    with torch.no_grad():
        pad = (-wp) % A4.POOL
        net(F.pad(x, [0, pad, 0, pad]))
    rows = []
    for name, m in layers:
        xi = captured[name]
        with torch.no_grad():
            mu = torch.softmax(m.gate_conv(xi) / m.cfg.fuzzy_temperature, 1)[0].numpy()
            th, rb, rh = torch.chunk(m.geometry_conv(xi), 3, 1)
            th, base = th[0].numpy(), (F.softplus(rb) + 1e-4)[0].numpy()
            hyp = F.softplus(rh).clamp_max(m.cfg.max_hyperbolicity)[0].numpy()
        Hh, Ww = mu.shape[1:]
        scale = wp / Hh if Hh < wp else 1.0                   # грубая ветвь: клетка = POOL клеток снимка
        dom = mu.argmax(0)
        ed = ndi.zoom(edge_dir, (Hh / wp, Ww / wp), order=0)[:Hh, :Ww] if scale > 1 else edge_dir[:Hh, :Ww]
        co = ndi.zoom(coher, (Hh / wp, Ww / wp), order=1)[:Hh, :Ww] if scale > 1 else coher[:Hh, :Ww]
        for r in range(m.R):
            sel = dom == r
            share = float(sel.mean())
            if sel.sum() < 20:
                rows.append({"слой": name, "правило": r + 1, "доля клеток, где главное": share})
                continue
            el = np.exp(2 * hyp[r][sel])
            d = np.abs(((th[r][sel] - ed[sel]) + np.pi / 2) % np.pi - np.pi / 2)
            strong = co[sel] > np.median(coher)
            rows.append({"слой": name, "правило": r + 1, "доля клеток, где главное": share,
                         "средняя принадлежность": float(mu[r].mean()),
                         "вытянутость σu/σs медиана": float(np.median(el)),
                         "масштаб окна, м": float(np.median(base[r][sel]) * 10 * scale),
                         "угол к структуре снимка, медиана °": float(np.degrees(np.median(d))),
                         "то же на чётких краях, °": float(np.degrees(np.median(d[strong]))) if strong.any() else None})
    (DST / "правила_ANZ4.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
