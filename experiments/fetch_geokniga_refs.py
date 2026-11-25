"""Литература из записки ГГК-1000/3 R-48, найденная на geokniga, — скачать.

Вход — `datacache/geokniga/R-48_литература_ссылки.tsv`: работы из списка
литературы записки (отбор по теме, 25.11.2026) и страницы geokniga, найденные
внешним поисковиком (колонки номер, автор, год, название, найдено, ссылка, …).
Внутренний поиск сайта не используется: `/search/` закрыт в его robots.txt, а на
частые запросы сайт отвечает 403/503.

Правила сайта: между запросами не меньше `Crawl-delay` (10 с) — здесь 15 с;
после 403/503 — долгое ожидание (в `fetch_geokniga_anabar.get`). Скачанное не
перекачивается, повторный запуск продолжает с места.

Результат — файлы в `datacache/geokniga/литература/` и опись
`datacache/geokniga/R-48_литература_скачано.tsv`.

Запуск из корня: ``python -m experiments.fetch_geokniga_refs``.
"""
from __future__ import annotations

import csv
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import fetch_geokniga_anabar as fg  # noqa: E402

SRC = fg.OUT / "R-48_литература_ссылки.tsv"
RES = fg.OUT / "R-48_литература_скачано.tsv"
DL = fg.OUT / "литература"
PAUSE_S = 15


def resolve(list_url: str, title: str) -> str | None:
    """Поисковик дал страницу метки или автора — найти на ней ссылку на книгу
    по словам названия (метки и авторы robots.txt не закрывает)."""
    page = fg.get(list_url)
    words = {w for w in re.findall(r"\w{5,}", title.lower().replace("ё", "е"))}
    best, score = None, 0.0
    for h, x in re.findall(r'<a href="(?:https://www\.geokniga\.org)?/(books/\d+)"[^>]*>(.*?)</a>', page, re.S):
        xw = set(re.findall(r"\w{5,}", re.sub("<[^>]+>", "", x).lower().replace("ё", "е")))
        s = len(words & xw) / max(1, len(words))
        if s > score:
            best, score = h, s
    return best if score >= 0.6 else None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    rows = [r for r in csv.DictReader(SRC.open(encoding="utf-8"), delimiter="\t")
            if r["найдено"].strip() in ("да", "сборник") and r["ссылка"].strip()]
    DL.mkdir(parents=True, exist_ok=True)
    out, pages = [], {}
    for i, r in enumerate(rows, 1):
        m = re.search(r"geokniga\.org/((?:books|maps)/\d+)", r["ссылка"])
        path = m.group(1) if m else resolve(r["ссылка"], r.get("название_на_сайте") or r["название"])
        time.sleep(0 if m else PAUSE_S)
        if not path:
            print(f"[{i}/{len(rows)}] [{r['номер']}] страница книги в списке не найдена: {r['ссылка']}")
            continue
        if path not in pages:
            _, files = fg.page_files(path)
            time.sleep(PAUSE_S)
            got = []
            for label, url in files:
                dest = DL / url.rsplit("/", 1)[-1]
                if fg.ok_file(fg.OUT / "книги" / dest.name):   # уже скачано с книгами по Анабару
                    got.append("книги/" + dest.name)
                    continue
                fresh = not fg.ok_file(dest)
                if fg.download(url, dest):
                    got.append(dest.name)
                if fresh:
                    time.sleep(PAUSE_S)
            pages[path] = got
        got = pages[path]
        print(f"[{i}/{len(rows)}] [{r['номер']}] {r['автор'][:20]} {r['год']} — {len(got)} ф.: "
              f"{'; '.join(got)[:90]}", flush=True)
        out.append({**{k: r[k] for k in ("номер", "автор", "год", "название", "найдено", "ссылка")},
                    "файлы": "; ".join(got)})
        with RES.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(out[0]), delimiter="\t")
            w.writeheader()
            w.writerows(out)
    print(f"\nСтраниц {len(pages)}, со скачанными файлами {sum(bool(v) for v in pages.values())}; "
          f"опись: {RES}")


if __name__ == "__main__":
    main()
