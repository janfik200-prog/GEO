# Как воспроизвести центральные числа

Корень — `C:\projects\GEO`. Окружение — `environment.txt`. Запуск всегда
модулем из корня. GPU не используется.

## 0. Входы (в архив не входят)

| Вход | Где | Откуда |
|---|---|---|
| Зимние композиты S2, 12 сцен на лист, и половины А / Б | `datacache/s2_lowsun/composite/winter_{site}_20m_лист*.npz` | Sentinel-2 L2A, открытые; список сцен — `audit/scenes_*.csv` |
| GLO-30, ALOS AW3D30 (Анабар) | `datacache/anabar_dem/` | Copernicus DEM, JAXA, открытые |
| ArcticDEM 2 м v4.1 → 10 м | `datacache/arcticdem/{site}_10m.npy` | PGC, CC BY 4.0, doi 10.7910/DVN/3VDC4W |
| GTK 292 | `datacache/gtk_lineaments/*lin500k_292.gpkg` | GTK ArcGIS REST, слой 292; общая лицензия GTK CC BY 4.0 — для этого слоя подтвердить |
| OSM: вода, дороги | `outputs/k1/reference/{site}_osm.gpkg` | Overpass (зеркало maps.mail.ru) |
| Гидросеть Анабара | `data/` | **ВНИГНИ, закрыто; не передаётся** |

Хэши входов — `audit/data_manifest.csv`.

## 1. Линии (каждый прогон перезаписывает свой файл)
```bash
python -m experiments.openlin_zone_lines_v3 --site anabar                 # TWIN, ≈ 40 мин
python -m experiments.openlin_dem_lines --site anabar --одна-линия        # DEM1
python -m experiments.openlin_zone_lines_v3 --site lapland --перенос      # XFER
python -m experiments.openlin_zone_lines_v3 --site finland65 --перенос    # XFER2
python -m experiments.openlin_export_vectors                              # GPKG
```

## 2. Оценка (только читают линии)
```bash
python -m experiments.openlin_auto_reference --site anabar --версия 2     # эталон v2
python -m experiments.openlin_baselines --site anabar                     # Пакет 04
python -m experiments.openlin_d09_audit --site anabar                     # D09: таблица по участкам
python -m experiments.openlin_release_baselines --site anabar             # кривые длина -> F1
python -m experiments.openlin_transfer_check --site lapland               # GTK-159 (семья 2)
python -m experiments.openlin_gtk_null --site lapland                     # GTK-5000 и условные (семьи 3-4)
python -m experiments.openlin_ablation --site anabar                      # Пакет 07
python -m experiments.openlin_null_diag --site anabar                     # Пакет 08
python -m experiments.openlin_kora_xai --site anabar                      # Пакет 10
```
Для Лапландии и Finland65 — те же команды с `--site lapland` и
`--site finland65`. Сравнение с простыми методами есть только для Анабара и
Лапландии.

## 3. Сводка, рисунки, архив
```bash
python -m experiments.openlin_release_nulls
python -m experiments.openlin_release_figures
python -m experiments.openlin_release_pack tables
python -m experiments.openlin_release_pack check
python -m experiments.openlin_release_pack pack
python -m experiments.md_to_docx release/manuscript/ARTICLE_IPUZ_FINAL.md
```

## Что считается повтором
- **Линии:** маски C, C_all и A_all бит в бит. Перегон 26.10 на Python 3.12
  совпал для Лапландии, DEM1 и набора «в зонах» Анабара. Весь лист Анабара —
  минус 1 линия (D08).
- **Метрики:** до 1e-3. Бутстрэп детерминирован: зерно 2510.
- `release/CLAIMS_CHECK.csv`: «58 VERIFIED, проблем 0 из 62».

## Тесты
```bash
python -m pytest tests/ -q --deselect tests/test_s2_composite.py::test_median_ignores_outlier_scene_and_min_obs_cuts_thin_pixels
```
26.10: 436 passed, 9 skipped. Исключённый тест падал и раньше, к ветке
линеаментов он не относится.
