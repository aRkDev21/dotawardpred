"""A/B-эксперименты качества модели (multiclass vs Spatial QuerySoftMax, 5-fold CV, бейзлайны).

Датасет признаков кэшируется по матчам в data/match_cache/<sig>/.

Примеры:
    python experiments.py "replays/741f/*.json.gz" --workers 4
    python experiments.py "replays/741f/*.json.gz" --workers 4 --skip-matrix --baselines --cv 5 --cv-out reports/cv_metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from wardpred.cache import load_or_build_dataset
from wardpred.config import DEFAULT_CONFIG, WardConfig
from wardpred.evaluation import (N_CELLS, compute_ranking_metrics,
                                 fit_and_eval_baselines, softmax_rows)
from wardpred.model import (ENSEMBLE_CONFIGS, SPATIAL_PARAMS,
                            _apply_spatial_priors, _compute_oof_priors,
                            _fit_single_ranker, build_candidate_table,
                            evaluate_quality, fit_spatial_priors,
                            train_ward_classifier)

MULTICLASS_VARIANTS = [
    ("MC: OneVsAll + sqrt-веса", {}),
    ("MC: OneVsAll без весов", {"class_weights": None}),
    ("MC: MultiClass + sqrt-веса", {"loss_function": "MultiClass",
                                    "eval_metric": "MultiClass"}),
    ("MC: MultiClass без весов", {"loss_function": "MultiClass",
                                  "eval_metric": "MultiClass",
                                  "class_weights": None}),
]

FAST_MC_PARAMS = {"iterations": 1500, "metric_period": 500, "thread_count": 4}


def run_matrix(dataset: pd.DataFrame, cfg: WardConfig, title: str,
               include_multiclass: bool = True) -> list:
    print(f"\n=== {title} (n={len(dataset)}, матчей={dataset['match_id'].nunique()}) ===")
    rows = []

    if include_multiclass:
        for name, override in MULTICLASS_VARIANTS:
            t0 = time.monotonic()
            model, meta = train_ward_classifier(
                dataset, model_type="multiclass",
                params_override={**FAST_MC_PARAMS, **override}, cfg=cfg)
            m = evaluate_quality(model, dataset, cfg=cfg, meta=meta)
            rows.append((name, m))
            print(f"  {name:30s} Top-1 {m.get('top1', float('nan')):.3f} | "
                  f"Top-3 {m.get('top3', float('nan')):.3f} | "
                  f"Near {m.get('near_miss', float('nan')):.3f} | "
                  f"last_pos {m.get('last_position_top1', float('nan')):.3f} | "
                  f"{time.monotonic() - t0:.0f} с")

    for name, ensemble in (("Spatial QuerySoftMax", False), ("Spatial Ensemble3", True)):
        t0 = time.monotonic()
        model, meta = train_ward_classifier(
            dataset, model_type="spatial", ensemble=ensemble, cfg=cfg)
        m = evaluate_quality(model, dataset, cfg=cfg, meta=meta)
        rows.append((name, m))
        print(f"  {name:30s} Top-1 {m.get('top1', float('nan')):.3f} | "
              f"Top-3 {m.get('top3', float('nan')):.3f} | "
              f"Near {m.get('near_miss', float('nan')):.3f} | "
              f"NLL {m.get('nll', float('nan')):.3f} | "
              f"{time.monotonic() - t0:.0f} с")
    return rows


def run_simple_baselines(dataset: pd.DataFrame, cfg: WardConfig, seed: int = 2026) -> List[dict]:
    """Сравнение базовых и классических ML-моделей на едином сплите."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, va_idx = next(splitter.split(dataset, dataset["cell"], groups=dataset["match_id"]))
    tr_df = dataset.iloc[tr_idx].reset_index(drop=True)
    va_df = dataset.iloc[va_idx].reset_index(drop=True)

    priors = fit_spatial_priors(tr_df, "cell")
    oof_mats = _compute_oof_priors(tr_df, "cell", "match_id", n_splits=5)
    val_mats = _apply_spatial_priors(va_df, priors)

    X_tr = build_candidate_table(tr_df, oof_mats, cfg=cfg)
    X_va = build_candidate_table(va_df, val_mats, cfg=cfg)

    print(f"\n=== Сравнение базовых моделей (holdout seed={seed}, n_val={len(va_df)}) ===")
    rows, _ = fit_and_eval_baselines(
        tr_df, va_df, X_tr, X_va, val_mats,
        seed=seed, include_heuristics=True, cfg=cfg, verbose=True,
    )
    return rows


def run_spatial_cv(dataset: pd.DataFrame, cfg: WardConfig, n_splits: int = 5,
                   folds: Optional[List[int]] = None,
                   cv_out: Optional[str] = None) -> dict:
    """Честная k-fold GroupKFold оценка одиночной Spatial-модели и 3-модельного ансамбля."""
    gkf = GroupKFold(n_splits=n_splits)
    selected = set(folds) if folds is not None else None
    single_res, ens_res, fold_rows = [], [], []
    classes = np.arange(N_CELLS, dtype=np.int64)
    t_cv = time.monotonic()

    print(f"\n=== {n_splits}-fold GroupKFold (Spatial, n={len(dataset)}"
          f"{f', folds={sorted(selected)}' if selected is not None else ''}) ===")

    for fold, (ti, vi) in enumerate(gkf.split(dataset, dataset["cell"], groups=dataset["match_id"])):
        if selected is not None and fold not in selected:
            continue
        t0 = time.monotonic()
        tdf = dataset.iloc[ti].reset_index(drop=True)
        vdf = dataset.iloc[vi].reset_index(drop=True)
        oof_pr = _compute_oof_priors(tdf, "cell", "match_id", n_splits=5)
        val_pr = _apply_spatial_priors(vdf, fit_spatial_priors(tdf, "cell"))

        Xt = build_candidate_table(tdf, oof_pr, cfg=cfg)
        yt = (np.tile(np.arange(N_CELLS), len(tdf))
              == np.repeat(tdf["cell"].to_numpy(np.int64), N_CELLS)).astype(np.float32)
        gt = np.repeat(np.arange(len(tdf), dtype=np.int32), N_CELLS)

        Xv = build_candidate_table(vdf, val_pr, cfg=cfg)
        yv = (np.tile(np.arange(N_CELLS), len(vdf))
              == np.repeat(vdf["cell"].to_numpy(np.int64), N_CELLS)).astype(np.float32)
        gv = np.repeat(np.arange(len(vdf), dtype=np.int32), N_CELLS)

        tr_pool, va_pool = Pool(Xt, yt, group_id=gt), Pool(Xv, yv, group_id=gv)
        scores_list = []
        for idx, cfg_ov in enumerate(ENSEMBLE_CONFIGS):
            params = {**SPATIAL_PARAMS, **cfg_ov, "verbose": False,
                      "random_seed": SPATIAL_PARAMS["random_seed"] + fold * 10 + idx}
            m = _fit_single_ranker(tr_pool, va_pool, params)
            scores_list.append(np.asarray(m.predict(Xv), dtype=np.float64).reshape(len(vdf), N_CELLS))

        yt_v = vdf["cell"].to_numpy(np.int64)
        s = compute_ranking_metrics(softmax_rows(scores_list[0]), classes, yt_v, val_rows=vdf, cfg=cfg)
        e = compute_ranking_metrics(softmax_rows(np.mean(scores_list, axis=0)), classes, yt_v, val_rows=vdf, cfg=cfg)
        dt = time.monotonic() - t0
        single_res.append(s)
        ens_res.append(e)
        fold_rows.append({"fold": fold, "n_val": int(len(vdf)), "seconds": round(dt, 1),
                          "single": s, "ensemble3": e})

        print(f"  Fold {fold} ({dt:.0f}с) | single: T1={s['top1']:.3f} T3={s['top3']:.3f} "
              f"Near={s['near']:.3f} MRR={s['mrr']:.3f} N5={s['ndcg5']:.3f} NLL={s['nll']:.3f} ECE={s['ece']:.4f} | "
              f"ens3: T1={e['top1']:.3f} T3={e['top3']:.3f} Near={e['near']:.3f} MRR={e['mrr']:.3f} N5={e['ndcg5']:.3f} "
              f"NLL={e['nll']:.3f} ECE={e['ece']:.4f}", flush=True)

    if not single_res:
        print("  Нет выбранных фолдов для расчёта")
        return {}

    total_sec = round(time.monotonic() - t_cv, 1)

    def _agg(items: List[dict]) -> dict:
        keys = ("top1", "top3", "top5", "near", "mrr", "ndcg3", "ndcg5", "nll", "brier", "ece", "mean_cheb_err")
        summary = {}
        for k in keys:
            vals = np.array([it[k] for it in items], dtype=np.float64)
            summary[f"{k}_mean"] = round(float(vals.mean()), 4)
            summary[f"{k}_std"] = round(float(vals.std()), 4)
        return summary

    s_agg, e_agg = _agg(single_res), _agg(ens_res)
    print(f"  Общее время CV: {total_sec:.1f} с", flush=True)
    print(f"  MEAN SINGLE: Top-1 {s_agg['top1_mean']:.3f}±{s_agg['top1_std']:.3f} | "
          f"Top-3 {s_agg['top3_mean']:.3f}±{s_agg['top3_std']:.3f} | Top-5 {s_agg['top5_mean']:.3f} | "
          f"Near {s_agg['near_mean']:.3f} | MRR {s_agg['mrr_mean']:.3f} | NDCG@5 {s_agg['ndcg5_mean']:.3f} | "
          f"NLL {s_agg['nll_mean']:.3f} | ECE {s_agg['ece_mean']:.4f}", flush=True)
    print(f"  MEAN ENS-3 : Top-1 {e_agg['top1_mean']:.3f}±{e_agg['top1_std']:.3f} | "
          f"Top-3 {e_agg['top3_mean']:.3f}±{e_agg['top3_std']:.3f} | Top-5 {e_agg['top5_mean']:.3f} | "
          f"Near {e_agg['near_mean']:.3f} | MRR {e_agg['mrr_mean']:.3f} | NDCG@5 {e_agg['ndcg5_mean']:.3f} | "
          f"NLL {e_agg['nll_mean']:.3f} | ECE {e_agg['ece_mean']:.4f}", flush=True)

    payload = {
        "n_matches": int(dataset["match_id"].nunique()),
        "n_snapshots": int(len(dataset)),
        "n_splits": int(n_splits),
        "cv_seconds": total_sec,
        "folds": fold_rows,
        "single": s_agg,
        "ensemble3": e_agg,
    }
    if cv_out:
        out_p = Path(cv_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Метрики CV сохранены в {out_p}", flush=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="A/B-эксперименты качества модели")
    parser.add_argument("matches", nargs="+", help="json/dem/json.gz-файлы или glob")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rebuild", action="store_true",
                        help="пересобрать per-match кэш признаков")
    parser.add_argument("--skip-matrix", action="store_true",
                        help="пропустить A/B-матрицу и запустить только --baselines/--cv")
    parser.add_argument("--baselines", action="store_true",
                        help="сравнить 8 базовых моделей (от Uniform до HistGradientBoosting/MLP)")
    parser.add_argument("--cv", type=int, default=0,
                        help="дополнительно запустить k-fold GroupKFold для Spatial (например 5)")
    parser.add_argument("--folds", type=int, nargs="+", default=None,
                        help="подмножество фолдов для --cv (например --folds 0 1 2)")
    parser.add_argument("--cv-out", default=None,
                        help="путь JSON для сохранения сводки кросс-валидации (например reports/cv_metrics.json)")
    args = parser.parse_args()

    cfg = DEFAULT_CONFIG
    ds = load_or_build_dataset(args.matches, cfg=cfg, workers=args.workers, rebuild=args.rebuild)

    if not args.skip_matrix:
        run_matrix(ds, cfg, f"A/B-матрица (±{cfg.map_max_x:.0f})")

    if args.baselines:
        run_simple_baselines(ds, cfg)

    if args.cv >= 2:
        run_spatial_cv(ds, cfg, n_splits=args.cv, folds=args.folds, cv_out=args.cv_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
