"""Скачивание материалов по листу R-48 и Анабарскому щиту с geokniga.

Что качается (25.11.2026):

- комплект Госгеолкарты-1000/3 R-48 (Хатанга): карты дочетвертичных и
  четвертичных образований, полезных ископаемых, закономерностей размещения и
  прогноза, прогноза на нефть и газ, со всеми врезками и приложениями;
- книги по геологии Анабарского щита и северного склона Анабарского поднятия.

Объяснительная записка к R-48 уже есть (прислана в Telegram), здесь не качается.
Листы ГГК-200 — отдельно, `experiments/fetch_ggk200.py`.

Сайт отвечает 403 на частые запросы, поэтому между запросами пауза. Скачанное не
перекачивается; HTML-заглушки вместо файла удаляются.

Запуск из корня: ``python -m experiments.fetch_geokniga_anabar``.
"""
from __future__ import annotations

import html
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datacache" / "geokniga"
BASE = "https://www.geokniga.org"
PAUSE_S = 20

# страница → папка
PAGES = {
    "maps/17445": "R-48_1000_дочетвертичные",
    "maps/17448": "R-48_1000_четвертичные",
    "maps/17446": "R-48_1000_полезные_ископаемые",
    "maps/17449": "R-48_1000_закономерности_и_прогноз",
    "maps/17447": "R-48_1000_нефть_и_газ",
    "books/11051": "книги",   # Архей Анабарского щита
    "books/11052": "книги",   # Строение земной коры Анабарского щита
    "books/35374": "книги",   # Путеводитель конференции по геологии Анабарского щита
    "books/37991": "книги",   # Материалы по геологии и петрографии Анабарского массива
    "books/38445": "книги",   # Карбонатно-гнейсовый комплекс Анабарского щита
    "books/38514": "книги",   # Металлогения урана Алданского и Анабарского щитов
    "books/6906": "книги",    # Позднепротерозойский магматизм северного склона Анабарского поднятия
    "books/17399": "книги",   # Структура линеаментных зон стресс-метаморфизма
    "books/28072": "книги",   # Докембрий по акцессорным минералам
}

LINK_RE = re.compile(r'href="(https://www\.geokniga\.org/sites/geokniga/[^"]+)"[^>]*>(.{0,150}?)</a>',
                     re.S)
SIGS = (b"\xff\xd8\xff", b"II*\x00", b"MM\x00*", b"%PDF", b"AT&TFORM", b"PK\x03\x04",
        b"Rar!", b"7z\xbc\xaf")


def get(url: str) -> str:
    for k in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001 — 403 от частых запросов: ждём и повторяем
            print(f"    повтор {k + 1}: {e}", flush=True)
            time.sleep(60 * (k + 1))
    return ""


def page_files(path: str) -> tuple[str, list[tuple[str, str]]]:
    page = get(f"{BASE}/{path}")
    m = re.search(r"<title>(.*?)\|", page, re.S)
    title = html.unescape(m.group(1)).strip() if m else path
    out, seen = [], set()
    for url, raw in LINK_RE.findall(page):
        if "imagecache" in url or "/bookcovers/" in url:
            continue
        url = url.replace("/sites/geokniga/../../", "/")
        if url in seen:
            continue
        seen.add(url)
        out.append((re.sub(r"<[^>]+>", "", html.unescape(raw)).strip(), url))
    return title, out


def ok_file(p: Path) -> bool:
    if not p.exists() or p.stat().st_size < 10_000:
        return False
    with p.open("rb") as f:
        head = f.read(8)
    return any(head.startswith(s) for s in SIGS)


def download(url: str, dest: Path) -> bool:
    if ok_file(dest):
        return True
    dest.unlink(missing_ok=True)
    subprocess.run(["curl", "-sS", "-L", "-A", "Mozilla/5.0", "--connect-timeout", "20",
                    "--max-time", "3600", "--retry", "5", "--retry-delay", "60",
                    "--retry-all-errors", "-o", str(dest), url],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not ok_file(dest):
        dest.unlink(missing_ok=True)
        return False
    return True


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    rows = []
    for path, folder in PAGES.items():
        d = OUT / folder
        d.mkdir(parents=True, exist_ok=True)
        title, files = page_files(path)
        time.sleep(PAUSE_S)
        print(f"=== {path}: {title} — файлов {len(files)}")
        for label, url in files:
            dest = d / url.rsplit("/", 1)[-1]
            fresh = not ok_file(dest)
            good = download(url, dest)
            mb = dest.stat().st_size / 1e6 if good else 0.0
            print(f"    {'ok ' if good else 'ОШИБКА'} {mb:7.1f} МБ  {label[:40]:40s} {dest.name}")
            rows.append(f"{path}\t{title}\t{label}\t{url}\t{folder}/{dest.name}\t{mb:.1f}\t{good}")
            if fresh:
                time.sleep(PAUSE_S)
    (OUT / "manifest.tsv").write_text(
        "страница\tназвание\tподпись\tссылка\tфайл\tМБ\tскачан\n" + "\n".join(rows) + "\n",
        encoding="utf-8")
    good = sum(r.endswith("True") for r in rows)
    print(f"\nСкачано {good} из {len(rows)}; опись: {OUT / 'manifest.tsv'}")


if __name__ == "__main__":
    main()
