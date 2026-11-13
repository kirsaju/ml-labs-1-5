"""Общие утилиты для лабораторных: метрики, проверка гипотез, сохранение результатов."""
from __future__ import annotations

import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def clf_metrics(y_true, y_pred, y_score=None) -> dict:
    """Метрики классификации: accuracy, precision, recall, F1 и ROC-AUC (если есть вероятности)."""
    res = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_score is not None:
        res["roc_auc"] = roc_auc_score(y_true, y_score)
    return res


def reg_metrics(y_true, y_pred) -> dict:
    """Метрики регрессии: MAE, RMSE и R²."""
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2_score(y_true, y_pred),
    }


def fit_evaluate(model, X_train, y_train, X_test, y_test, task: str) -> dict:
    """Обучает модель, считает метрики на тесте и время обучения."""
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_time = time.perf_counter() - t0
    if task == "clf":
        score = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        res = clf_metrics(y_test, y_pred, score)
    else:
        res = reg_metrics(y_test, y_pred)
    res["fit_time_s"] = fit_time
    res["predict_time_s"] = predict_time
    return {k: float(v) for k, v in res.items()}


def compare(results: dict, base: str | None = None) -> pd.DataFrame:
    """Таблица сравнения моделей; при заданном base добавляет строку изменения относительно него."""
    df = pd.DataFrame(results).T
    if base is not None and len(df) == 2:
        other = [i for i in df.index if i != base][0]
        df.loc["Δ (" + other + " − " + base + ")"] = df.loc[other] - df.loc[base]
    return df.round(4)


def apply_change(cfg: dict, change: dict) -> dict:
    """Возвращает копию конфигурации cfg с изменениями change ({'prep': {...}, 'model': {...}})."""
    new = deepcopy(cfg)
    for part, upd in change.items():
        new.setdefault(part, {}).update(upd)
    return new


def check_hypotheses(make_pipe, base_cfg, hypotheses, X, y, cv, scoring):
    """Жадная проверка гипотез на кросс-валидации.

    Каждая гипотеза применяется к текущей лучшей конфигурации; если средний скор
    на CV вырос — гипотеза принимается и становится частью конфигурации.
    Возвращает (таблица результатов, итоговая конфигурация, список принятых гипотез).
    """
    def cv_score(cfg):
        scores = cross_val_score(make_pipe(cfg), X, y, cv=cv, scoring=scoring, n_jobs=-1)
        return scores.mean(), scores.std()

    best_cfg = deepcopy(base_cfg)
    best, std = cv_score(best_cfg)
    rows = [{"гипотеза": "бейзлайн", "CV mean": best, "CV std": std, "Δ к лучшему": 0.0, "принята": "—"}]
    accepted = []
    for h in hypotheses:
        cfg = apply_change(best_cfg, h["change"])
        score, std = cv_score(cfg)
        ok = score > best + 1e-6
        rows.append({"гипотеза": h["name"], "CV mean": score, "CV std": std,
                     "Δ к лучшему": score - best, "принята": "да" if ok else "нет"})
        if ok:
            best_cfg, best = cfg, score
            accepted.append(h["name"])
    table = pd.DataFrame(rows).set_index("гипотеза").round(4)
    return table, best_cfg, accepted


def to_jsonable(obj):
    """Приводит numpy-типы и прочее к виду, пригодному для json."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if obj is None or isinstance(obj, (int, float, str, bool)):
        return obj
    return str(obj)


def save_results(lab: int, payload: dict) -> Path:
    """Сохраняет результаты лабораторной в results/labN.json (используются в summary.ipynb)."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"lab{lab}.json"
    path.write_text(json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_all_results() -> dict:
    """Загружает результаты всех выполненных лабораторных."""
    out = {}
    for p in sorted(RESULTS_DIR.glob("lab*.json")):
        out[int(p.stem[3:])] = json.loads(p.read_text(encoding="utf-8"))
    return out
