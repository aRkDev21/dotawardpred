"""Post-hoc разбор ошибок модели на отложенных матчах.

Поддерживает как обучение на лету (--model-type spatial|multiclass, --ensemble),
так и оценку уже сохранённой модели (--model + --meta).

Примеры:
    python analyze_errors.py "replays/*.json.gz" --workers 4
    python analyze_errors.py "replays/*.json.gz" --model ward_model.cbm --meta ward_model_meta.json
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from wardpred.cache import load_or_build_dataset
from wardpred.config import DEFAULT_CONFIG
from wardpred.evaluation import GRID, compute_ranking_metrics
from wardpred.features import xy_to_cell
from wardpred.model import (GAME_PHASES, fit_spatial_priors, is_spatial_model,
                            load_model, predict_proba_matrix,
                            train_ward_classifier)


def main() -> int:
    parser = argparse.ArgumentParser(description="Разбор ошибок модели")
    parser.add_argument("matches", nargs="*", help="json/dem/json.gz-файлы или glob")
    parser.add_argument("--cache", default=None, help="готовый pickle-кэш признаков")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--model-type", choices=("spatial", "multiclass"), default="spatial")
    parser.add_argument("--ensemble", action="store_true")
    parser.add_argument("--model", default=None, help="путь к готовой .cbm модели")
    parser.add_argument("--meta", default=None, help="путь к JSON-метаданным готовой модели")
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG
    if args.cache:
        dataset = pd.read_pickle(args.cache)
    else:
        if not args.matches:
            raise SystemExit("Укажите matches или --cache")
        dataset = load_or_build_dataset(
            args.matches, cfg, workers=args.workers, rebuild=args.rebuild_cache, verbose=True)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=2026)
    y = dataset["cell"].astype(int)
    train_idx, val_idx = next(splitter.split(dataset, y, groups=dataset["match_id"]))
    tr_df = dataset.iloc[train_idx].reset_index(drop=True)

    if args.model and args.meta:
        with open(args.meta, encoding="utf-8") as fh:
            meta = json.load(fh)
        model = load_model(args.model, meta)
    else:
        model, meta = train_ward_classifier(
            dataset, model_type=args.model_type,
            ensemble=args.ensemble, cfg=cfg)

    if is_spatial_model(model, meta):
        local_meta = dict(meta)
        if "priors" not in local_meta:
            local_meta["priors"] = fit_spatial_priors(tr_df, "cell")
        val = dataset.iloc[val_idx].reset_index(drop=True)
    else:
        local_meta = meta
        classes_set = set(np.asarray(model.classes_).tolist())
        seen = y.iloc[val_idx].isin(classes_set).to_numpy()
        val = dataset.iloc[val_idx][seen].reset_index(drop=True)

    proba, classes = predict_proba_matrix(model, val, meta=local_meta, cfg=cfg)
    yt = val["cell"].to_numpy(np.int64)
    summary = compute_ranking_metrics(proba, classes, yt, val_rows=val, cfg=cfg)

    order = np.argsort(-proba, axis=1)
    pred = classes[order[:, 0]]
    top3 = classes[order[:, :min(3, proba.shape[1])]]
    hit1 = pred == yt
    hit3 = (top3 == yt[:, None]).any(axis=1)
    cheb = np.maximum(np.abs(pred // GRID - yt // GRID), np.abs(pred % GRID - yt % GRID))
    near = cheb <= 1

    lx = val["last_x"].to_numpy(np.float64)
    ly = val["last_y"].to_numpy(np.float64)
    known = (lx != -1.0) & (ly != -1.0)
    lp_top1 = float((xy_to_cell(lx[known], ly[known], cfg) == yt[known]).mean()) if known.any() else float("nan")

    print(f"\n=== Ошибки модели (n={len(val)}, type={meta.get('model_type', 'multiclass')}) ===")
    print(f"Top-1: {summary['top1']:.3f} | Top-3: {summary['top3']:.3f} | Top-5: {summary['top5']:.3f} | "
          f"Near(<=1): {summary['near']:.3f} | MRR: {summary['mrr']:.3f} | NDCG@5: {summary['ndcg5']:.3f}")
    print(f"NLL: {summary['nll']:.3f} | Brier: {summary['brier']:.3f} | "
          f"ECE: {summary['ece']:.4f} | last_pos: {lp_top1:.3f}")
    if (~hit1).any():
        dist_info = (f" ({summary['mean_dist_units']:.0f} u в среднем)"
                     if "mean_dist_units" in summary else "")
        print(f"Среднее Chebyshev-расстояние: по всем {summary['mean_cheb_err']:.2f}, "
              f"по промахам {summary['mean_cheb_err_miss']:.2f} кл.{dist_info}")

    print("\nПо времени невидимости вардера:")
    bins = [0, 5, 15, 30, 60, 120, 601]
    labels = ["0-5с", "5-15с", "15-30с", "30-60с", "60-120с", "120с+"]
    tu = val["time_unseen"].to_numpy()
    for lo, hi, lab in zip(bins[:-1], bins[1:], labels):
        mask = (tu >= lo) & (tu < hi)
        if mask.any():
            print(f"  {lab:7s} n={int(mask.sum()):4d} | Top-1 {hit1[mask].mean():.3f} | "
                  f"Top-3 {hit3[mask].mean():.3f} | near {near[mask].mean():.3f}")

    print("\nПо фазам игры:")
    gt = val["game_time"].to_numpy()
    for name, lo, hi in GAME_PHASES:
        mask = (gt >= lo) & (gt < hi)
        if mask.any():
            mk = mask & known
            lp_ph = float((xy_to_cell(lx[mk], ly[mk], cfg) == yt[mk]).mean()) if mk.any() else float("nan")
            print(f"  {name:5s} n={int(mask.sum()):4d} | Top-1 {hit1[mask].mean():.3f} | "
                  f"Top-3 {hit3[mask].mean():.3f} | near {near[mask].mean():.3f} | last_pos {lp_ph:.3f}")

    print("\nТоп-10 промахов (истина -> предсказание):")
    misses = pd.DataFrame({"true": yt[~hit1], "pred": pred[~hit1]})
    for (t, p), cnt in misses.value_counts().head(10).items():
        print(f"  {int(t):2d} -> {int(p):2d}: {cnt} раз (Chebyshev "
              f"{max(abs(t // GRID - p // GRID), abs(t % GRID - p % GRID))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
