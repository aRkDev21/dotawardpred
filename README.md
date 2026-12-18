# DotaWardPrediction

ML-пайплайн на Python для прогнозирования зоны установки вражеского Observer Ward в Dota 2 на основе контекста последних 7 минут (420 с). Карта `[-8200, +8200]²` разбивается на сетку 8×8 (64 ячейки), после чего `CatBoostRanker` с функцией потерь `QuerySoftMax` (или ансамбль из 3 моделей `SpatialWardEnsemble`) ранжирует пары `(снэпшот, клетка c)`. Вероятности переводятся в сглаженную тепловую карту 8×8.

## Структура

```text
wardpred/
  config.py      — WardConfig: окна, сетка 8×8, координаты башен и landmarks (patch 7.41)
  loader.py      — чтение JSONL-логов в MatchEvents
  gem_loader.py  — адаптер реплеев (.dem/.json/.json.gz) через gem-dota (2 перспективы на матч)
  features.py    — 54 live-совместимых признака, build_snapshots и build_match_features
  cache.py       — инкрементальный per-match кэш признаков (data/match_cache/<sig>/)
  evaluation.py  — координаты ячеек, softmax, ECE, ранжирующие метрики и 8 бейзлайнов
  model.py       — Spatial QuerySoftMax (Newton), SpatialWardEnsemble, multiclass, тепловая карта
train.py         — CLI обучения модели (--model-type spatial|multiclass, --ensemble)
predict.py       — CLI инференса на произвольный момент времени T и слот врага S
collect_dataset.py — сбор матчей с OpenDota API и сжатие .dem -> .json.gz
cache_parse.py   — пакетный парсинг локальных .dem в .json.gz
experiments.py   — сравнение бейзлайнов (--baselines), k-fold GroupKFold CV (--cv 5, --cv-out)
analyze_errors.py — разбор ошибок по фазам игры и времени невидимости
extract_buildings.py — извлечение координат башен и landmarks из .dem при смене патча
check_gem_adapter.py — проверка адаптера на реальном реплее
probe_fog.py     — проверка authoritative-видимости тумана войны
tests/           — синтетические тесты (test_smoke.py, test_model.py)
```

## Установка

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Пакет `gem-dota>=0.14` нужен только для парсинга реплеев `.dem`/`.json`; JSONL-путь работает без него. Зафиксированные версии окружения — в `requirements-lock.txt`.

## Основные команды

Сбор реплеев (OpenDota API → `.json.gz`, с защитой от дублей и удалением `.dem`):

```bash
.venv\Scripts\python.exe collect_dataset.py --source explorer --since 2026-10-01 --until 2026-11-15 --min-rank-tier 70 --max-rank-tier 79 --game-mode 22 --lobby-type 7 --limit 500 --out-dir replays/741f
```

Обучение финального ансамбля:

```bash
.venv\Scripts\python.exe train.py "replays/741f/*.json.gz" --workers 4 --ensemble
```

Предсказание тепловой карты 8×8 на произвольный момент `T`:

```bash
.venv\Scripts\python.exe predict.py replays/741f/<match_id>.json.gz --time 900 --slot 9 --top-k 3
```

Кросс-валидация и бейзлайны:

```bash
.venv\Scripts\python.exe experiments.py "replays/741f/*.json.gz" --workers 4 --skip-matrix --baselines --cv 5 --cv-out cv_metrics.json
.venv\Scripts\python.exe analyze_errors.py "replays/741f/*.json.gz" --workers 4 --model ward_model.cbm --meta ward_model_meta.json
```

Перекалибровка геометрии карты после смены патча:

```bash
.venv\Scripts\python.exe extract_buildings.py <replay.dem>
```

## Тесты

```bash
.venv\Scripts\python.exe -X utf8 tests/test_smoke.py   # SMOKE OK
.venv\Scripts\python.exe -X utf8 tests/test_model.py   # MODEL SMOKE OK
```

## Правила без утечек

1. В снимок момента `T` входят только события с `time <= T`.
2. Целевой поток вражеских `obs` изолирован от признаков; наши варды лежат в `our_obs`.
3. `last_x`, `last_y`, `proj_x`, `proj_y` и `time_unseen` считаются только по видимым срезам (`visible = True`).
4. Разбиения train/val/test и CV выполняются строго по `match_id`; обе перспективы одного матча сохраняют общий `match_id`.
5. Replay-only покупки врага из combatlog исключены — все 54 признака совместимы с live-интеграцией.

## Результаты (898 матчей patch 7.41f, 31 063 снэпшота, Divine 5–6k MMR)

| Оценка (`SpatialWardEnsemble`) | Top-1 | Top-3 | Top-5 | Near (≤1) | MRR | NDCG@5 | NLL | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Holdout (`n=6219`, `seed=2026`) | 0.411 | 0.648 | 0.750 | 0.734 | 0.561 | 0.591 | 1.986 | 0.0099 |
| 3-way Untouched Test (`n=4672`) | 0.407 | 0.646 | 0.753 | 0.734 | 0.560 | 0.591 | 2.001 | 0.0103 |
| 5-fold `GroupKFold` CV | 0.412 ± 0.005 | 0.654 ± 0.003 | 0.757 | 0.738 | 0.565 | 0.596 | 1.965 | 0.0088 |
