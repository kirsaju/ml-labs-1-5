"""Загрузка данных, разбиение на train/test, кросс-валидация и препроцессинг.

Классификация: Statlog (German Credit Data), UCI id=144 — предсказание дефолта заёмщика.
Регрессия: Bias correction of numerical prediction model temperature forecast, UCI id=514 —
коррекция прогноза максимальной температуры следующего дня (Next_Tmax) модели LDAPS, Сеул.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RANDOM_STATE = 42

TASK_NAMES = {
    "clf": "German Credit — дефолт заёмщика (классификация)",
    "reg": "Bias correction — Next_Tmax, °C (регрессия)",
}
# Основная метрика, по которой подбираются гипотезы и гиперпараметры на CV
SCORING = {"clf": "f1", "reg": "neg_root_mean_squared_error"}
# Основная метрика на тесте (для итоговых сравнений) и направление «лучше»
MAIN_METRIC = {"clf": ("f1", "max"), "reg": ("rmse", "min")}

# Флаги препроцессинга (используются как гипотезы); baseline — все False
PREP_FLAGS = {
    "clf": {
        "scale": "стандартизация числовых признаков (StandardScaler)",
        "log": "логарифмирование скошенных признаков (credit_amount, duration, age)",
        "fe": "новые признаки: ежемесячный платёж, кредит/возраст, флаги «молодой», «нет счёта»",
    },
    "reg": {
        "scale": "стандартизация числовых признаков (StandardScaler)",
        "fe": "новые признаки: сезонность (день года sin/cos), поправки LDAPS − Present, суммарные осадки и облачность",
        "station_ohe": "станция как категориальный признак (one-hot) вместо номера",
    },
}

LOG_COLS = ["credit_amount", "duration", "age"]


def load_clf():
    """German Credit: 1000 заёмщиков, 20 признаков, целевая default (1 = плохой заёмщик, 30%)."""
    df = pd.read_csv(DATA_DIR / "german_credit.csv")
    X, y = df.drop(columns=["default"]), df["default"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def load_reg():
    """Bias correction: 25 станций, лето 2013–2017. Тест — 2017 год (честная проверка «на будущем»)."""
    df = pd.read_csv(DATA_DIR / "bias_correction.csv", parse_dates=["Date"])
    df = df.dropna(subset=["Date", "Next_Tmax"]).drop(columns=["Next_Tmin"])  # Next_Tmin — утечка
    df = df.reset_index(drop=True)
    test = df["Date"].dt.year == 2017
    X, y = df.drop(columns=["Next_Tmax"]), df["Next_Tmax"]
    return X[~test].reset_index(drop=True), X[test].reset_index(drop=True), \
        y[~test].reset_index(drop=True), y[test].reset_index(drop=True)


def load(task):
    return load_clf() if task == "clf" else load_reg()


def get_cv(task, X_train):
    """Схема кросс-валидации: стратифицированный 5-fold для классификации,
    «оставь один год» (2013…2016) для регрессии — чтобы валидация была на другом сезоне."""
    if task == "clf":
        return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    years = X_train["Date"].dt.year.values
    return list(LeaveOneGroupOut().split(X_train, groups=years))


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Генерация признаков на DataFrame (работает до кодирования/масштабирования)."""

    def __init__(self, task="clf", fe=False, log=False, station_ohe=False):
        self.task = task
        self.fe = fe
        self.log = log
        self.station_ohe = station_ohe

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.task == "clf":
            if self.fe:
                X["monthly_payment"] = X["credit_amount"] / X["duration"]
                X["credit_per_age"] = X["credit_amount"] / X["age"]
                X["is_young"] = (X["age"] < 25).astype(int)
                X["no_checking"] = (X["checking_status"] == "A14").astype(int)
            if self.log:
                for c in LOG_COLS + (["monthly_payment", "credit_per_age"] if self.fe else []):
                    X[c] = np.log1p(X[c])
        else:
            if self.fe:
                doy = X["Date"].dt.dayofyear
                X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
                X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
                X["tmax_lapse_diff"] = X["LDAPS_Tmax_lapse"] - X["Present_Tmax"]
                X["tmin_lapse_diff"] = X["LDAPS_Tmin_lapse"] - X["Present_Tmin"]
                X["present_range"] = X["Present_Tmax"] - X["Present_Tmin"]
                X["cc_mean"] = X[[f"LDAPS_CC{i}" for i in range(1, 5)]].mean(axis=1)
                X["ppt_sum"] = X[[f"LDAPS_PPT{i}" for i in range(1, 5)]].sum(axis=1)
            if self.station_ohe:
                X["station"] = X["station"].astype("Int64").astype(str)
        return X


def numeric_columns(X):
    return [c for c in X.columns if is_numeric_dtype(X[c]) and not is_datetime64_any_dtype(X[c])]


def categorical_columns(X):
    return [c for c in X.columns if not is_numeric_dtype(X[c]) and not is_datetime64_any_dtype(X[c])]


def make_preprocessor(task, scale=False, fe=False, log=False, station_ohe=False):
    """Полный препроцессинг: генерация признаков → пропуски → (масштабирование) → one-hot.

    Все флаги False = бейзлайн (только минимально необходимое: заполнение пропусков
    и one-hot кодирование категорий, иначе модели sklearn не обучатся)."""
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler() if scale else "passthrough"),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    ct = ColumnTransformer([("num", num, numeric_columns), ("cat", cat, categorical_columns)],
                           remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("fe", FeatureEngineer(task, fe=fe, log=log, station_ohe=station_ohe)), ("ct", ct)])
