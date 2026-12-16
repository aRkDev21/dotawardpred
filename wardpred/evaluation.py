"""Единый расчёт метрик ранжирования/калибровки и бенчмарк базовых моделей.

Собирает в одном месте геометрию сетки 8x8, метрики качества (Top-K, Near,
MRR, NDCG@3/5, NLL, Brier score, ECE, ошибки по Чебышёву и в мировых единицах)
и обучение/оценку 8 базовых и классических ML-моделей на candidate-таблице,
исключая дублирование между model.py, experiments.py, analyze_errors.py,
и predict.py.
"""

from __future__ import annotations

import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import DEFAULT_CONFIG, WardConfig
from .features import xy_to_cell

GRID = 8
N_CELLS = GRID * GRID


def cell_centers(cfg: WardConfig = DEFAULT_CONFIG) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Координаты центров и индексы строк/столбцов всех ячеек сетки (обычно 64)."""
    n = cfg.n_cells
    n_cells = n * n
    rows = np.arange(n_cells) // n
    cols = np.arange(n_cells) % n
    w = (cfg.map_max_x - cfg.map_min_x) / n
    h = (cfg.map_max_y - cfg.map_min_y) / n
    cx = cfg.map_min_x + (cols + 0.5) * w
    cy = cfg.map_min_y + (rows + 0.5) * h
    return rows.astype(np.int16), cols.astype(np.int16), cx.astype(np.float32), cy.astype(np.float32)


def cell_center(cell: int, cfg: WardConfig = DEFAULT_CONFIG) -> Tuple[float, float]:
    """Центр конкретной клетки 0..63 в мировых координатах (x, y)."""
    row, col = divmod(int(cell), cfg.n_cells)
    w = (cfg.map_max_x - cfg.map_min_x) / cfg.n_cells
    h = (cfg.map_max_y - cfg.map_min_y) / cfg.n_cells
    return cfg.map_min_x + (col + 0.5) * w, cfg.map_min_y + (row + 0.5) * h


def softmax_rows(scores_2d: np.ndarray) -> np.ndarray:
    """Построчный численно устойчивый softmax по 64 клеткам."""
    s = scores_2d - scores_2d.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


def expected_calibration_error(proba: np.ndarray, true_idx: np.ndarray,
                               n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) по максимальной предсказанной вероятности."""
    if len(proba) == 0:
        return 0.0
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    acc = (pred == true_idx).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_ranking_metrics(proba: np.ndarray, classes: np.ndarray, yt: np.ndarray,
                            val_rows: Optional[pd.DataFrame] = None,
                            cfg: WardConfig = DEFAULT_CONFIG) -> Dict[str, float]:
    """Единый расчёт Top-1/3/5, Near(<=1), MRR, NDCG@3/5, NLL, Brier, ECE и дистанций."""
    proba = np.clip(np.asarray(proba, dtype=np.float64), 1e-12, 1.0)
    proba = proba / proba.sum(axis=1, keepdims=True)
    yt = np.asarray(yt, dtype=np.int64)
    classes = np.asarray(classes, dtype=np.int64)

    order = np.argsort(-proba, axis=1)
    ranked = classes[order]

    class_to_pos = {int(c): i for i, c in enumerate(classes)}
    pos_idx = np.array([class_to_pos[int(c)] for c in yt], dtype=np.int64)
    ranks = np.where(order == pos_idx[:, None])[1] + 1

    pred1 = ranked[:, 0]
    n = cfg.n_cells
    cheb = np.maximum(np.abs(pred1 // n - yt // n), np.abs(pred1 % n - yt % n))
    misses = pred1 != yt

    p_true = np.clip(proba[np.arange(len(yt)), pos_idx], 1e-9, 1.0)
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(yt)), pos_idx] = 1.0

    k3 = min(3, ranked.shape[1])
    k5 = min(5, ranked.shape[1])

    out: Dict[str, float] = {
        "top1": float((pred1 == yt).mean()),
        "top3": float((ranked[:, :k3] == yt[:, None]).any(axis=1).mean()),
        "top5": float((ranked[:, :k5] == yt[:, None]).any(axis=1).mean()),
        "near": float((cheb <= 1).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "ndcg3": float(np.where(ranks <= 3, 1.0 / np.log2(ranks + 1.0), 0.0).mean()),
        "ndcg5": float(np.where(ranks <= 5, 1.0 / np.log2(ranks + 1.0), 0.0).mean()),
        "nll": float(-np.log(p_true).mean()),
        "brier": float(np.sum((proba - onehot) ** 2, axis=1).mean()),
        "ece": expected_calibration_error(proba, pos_idx),
        "mean_cheb_err": float(cheb.mean()),
        "mean_cheb_err_miss": float(cheb[misses].mean()) if misses.any() else 0.0,
    }
    if val_rows is not None and "ward_x" in val_rows.columns and "ward_y" in val_rows.columns:
        _, _, cx, cy = cell_centers(cfg)
        wx = val_rows["ward_x"].to_numpy(np.float64)
        wy = val_rows["ward_y"].to_numpy(np.float64)
        out["mean_dist_units"] = float(np.hypot(cx[pred1] - wx, cy[pred1] - wy).mean())
    return out


def _temp_scale(logits_tr: np.ndarray, logits_va: np.ndarray,
                yt_tr: np.ndarray) -> Tuple[np.ndarray, float]:
    """Подобрать температуру по train NLL и вернуть отмасштабированный softmax на val."""
    res = minimize_scalar(
        lambda T: -np.log(
            np.clip(softmax_rows(logits_tr / T)[np.arange(len(yt_tr)), yt_tr], 1e-9, 1.0)
        ).mean(),
        bounds=(0.1, 10.0),
        method="bounded",
    )
    temp = float(res.x)
    return softmax_rows(logits_va / temp), temp


def fit_and_eval_baselines(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    val_mats,
    seed: int = 2026,
    include_heuristics: bool = True,
    cfg: WardConfig = DEFAULT_CONFIG,
    verbose: bool = False,
) -> Tuple[List[dict], Dict[str, np.ndarray]]:
    """Обучить и оценить 8 базовых и классических ML-моделей на едином сплите."""
    yt_tr = tr_df["cell"].to_numpy(np.int64)
    yt_va = va_df["cell"].to_numpy(np.int64)
    n_cells = cfg.n_cells * cfg.n_cells
    classes = np.arange(n_cells, dtype=np.int64)
    n_va = len(va_df)

    X_tr_np = np.asarray(X_tr, dtype=np.float32)
    X_va_np = np.asarray(X_va, dtype=np.float32)
    y_tr_bin = (np.tile(np.arange(n_cells), len(tr_df)) == np.repeat(yt_tr, n_cells)).astype(np.int8)

    rows: List[dict] = []
    probs_for_calib: Dict[str, np.ndarray] = {}

    def _record(name: str, proba: np.ndarray, dt: float) -> dict:
        m = compute_ranking_metrics(proba, classes, yt_va, val_rows=va_df, cfg=cfg)
        row = {"model": name, **m, "time_s": round(float(dt), 1)}
        rows.append(row)
        if verbose:
            print(
                f"  {name:30s} Top-1 {row['top1']:.3f} | Top-3 {row['top3']:.3f} | "
                f"Top-5 {row['top5']:.3f} | Near {row['near']:.3f} | MRR {row['mrr']:.3f} | "
                f"NDCG@5 {row['ndcg5']:.3f} | NLL {row['nll']:.3f} | Brier {row['brier']:.3f} | "
                f"ECE {row['ece']:.4f} | {dt:4.1f} с",
                flush=True,
            )
        return row

    if include_heuristics:
        p_uni = np.full((n_va, n_cells), 1.0 / n_cells, dtype=np.float64)
        _record("Uniform (1/64)", p_uni, 0.0)

        counts = np.bincount(yt_tr, minlength=n_cells).astype(np.float64)
        p_freq_vec = (counts + 1e-3) / (counts.sum() + n_cells * 1e-3)
        p_freq = np.broadcast_to(p_freq_vec[None, :], (n_va, n_cells)).copy()
        _record("Frequency (train)", p_freq, 0.0)

        lx = va_df["last_x"].to_numpy(np.float64)
        ly = va_df["last_y"].to_numpy(np.float64)
        known = (lx != -1.0) & (ly != -1.0)
        p_last = p_freq.copy()
        if known.any():
            lc_va = xy_to_cell(lx[known], ly[known], cfg)
            p_last[known] = 1e-4
            p_last[np.flatnonzero(known), lc_va] = 1.0
            p_last[known] /= p_last[known].sum(axis=1, keepdims=True)
        _record("Last Position (heuristic)", p_last, 0.0)

    _record("Prior Trans (stats)", val_mats[3], 0.0)

    # LogisticRegression (с температурным масштабированием по train)
    t0 = time.monotonic()
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=200))
    lr.fit(X_tr_np, y_tr_bin)
    lr_tr = lr.decision_function(X_tr_np).reshape(len(tr_df), n_cells)
    lr_va = lr.decision_function(X_va_np).reshape(n_va, n_cells)
    p_lr, _ = _temp_scale(lr_tr, lr_va, yt_tr)
    _record("LogisticRegression", p_lr, time.monotonic() - t0)
    probs_for_calib["LogisticRegression"] = p_lr

    # DecisionTreeClassifier (depth=7)
    t0 = time.monotonic()
    dt_clf = DecisionTreeClassifier(max_depth=7, min_samples_leaf=50, random_state=seed)
    dt_clf.fit(X_tr_np, y_tr_bin)
    p_dt = dt_clf.predict_proba(X_va_np)[:, 1].reshape(n_va, n_cells)
    p_dt = np.clip(p_dt, 1e-9, 1.0)
    p_dt /= p_dt.sum(axis=1, keepdims=True)
    _record("DecisionTree (d=7)", p_dt, time.monotonic() - t0)

    # MLP (64, 32)
    t0 = time.monotonic()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        mlp = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=20,
                          batch_size=2048, early_stopping=True, random_state=seed),
        )
        mlp.fit(X_tr_np, y_tr_bin)
    mlp_tr_p = np.clip(mlp.predict_proba(X_tr_np)[:, 1], 1e-9, 1.0 - 1e-9)
    mlp_tr_sc = np.log(mlp_tr_p / (1.0 - mlp_tr_p)).reshape(len(tr_df), n_cells)
    mlp_va_p = np.clip(mlp.predict_proba(X_va_np)[:, 1], 1e-9, 1.0 - 1e-9)
    mlp_va_sc = np.log(mlp_va_p / (1.0 - mlp_va_p)).reshape(n_va, n_cells)
    p_mlp, _ = _temp_scale(mlp_tr_sc, mlp_va_sc, yt_tr)
    _record("MLP (64,32) NeuralNet", p_mlp, time.monotonic() - t0)
    probs_for_calib["MLP (64,32)"] = p_mlp

    # HistGradientBoostingClassifier
    t0 = time.monotonic()
    hgb = HistGradientBoostingClassifier(
        max_iter=300, max_depth=6, learning_rate=0.06,
        l2_regularization=10.0, random_state=seed)
    hgb.fit(X_tr_np, y_tr_bin)
    hgb_sc = hgb.decision_function(X_va_np).reshape(n_va, n_cells)
    p_hgb = softmax_rows(hgb_sc)
    _record("HistGradientBoosting", p_hgb, time.monotonic() - t0)
    probs_for_calib["HistGradientBoosting"] = p_hgb

    return rows, probs_for_calib
