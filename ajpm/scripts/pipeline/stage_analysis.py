#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm


HEAT_SEASON_WEEK_MIN = 18
HEAT_SEASON_WEEK_MAX = 39

OUTCOME_ID = "X30_rate_per_100000"
AGE_GROUP = "65plus"

FEATURES = [
    "heat_index_pwmean",
    "cdd90_pw",
    "non_cooling_nights_pw",
    "nws_advisory_days_pw",
]

ALPHA_GRID = [0.1, 1.0, 10.0]


@dataclass
class HorizonEval:
    horizon: int
    n_pred: int
    block_length: int
    mae_ridge: float
    rmse_ridge: float
    mae_baseline: float
    rmse_baseline: float
    mae_improvement: float
    ci_lower: float
    ci_upper: float
    y_true: np.ndarray
    pred_ridge: np.ndarray
    pred_baseline: np.ndarray
    hip_score: np.ndarray
    policy_thresholds: pd.DataFrame | None = None
    policy_alerts: pd.DataFrame | None = None
    hyperparams: pd.DataFrame | None = None


@dataclass
class RidgeModel:
    mean_x: np.ndarray
    std_x: np.ndarray
    y_mean: float
    beta: np.ndarray


def ensure_dirs() -> None:
    for path in [
        "results/benchmarks",
        "results/benchmarks_reporting_lag",
        "results/replication",
        "results/effect_sizes",
        "results/analysis",
    ]:
        Path(path).mkdir(parents=True, exist_ok=True)


def seasonal_terms(mmwr_week: np.ndarray) -> np.ndarray:
    week = np.asarray(mmwr_week, dtype=float)
    omega = 2.0 * np.pi * week / 52.0
    return np.column_stack([np.sin(omega), np.cos(omega)])


def harmonic_fit(mmwr_week: np.ndarray, y: np.ndarray) -> np.ndarray:
    s = seasonal_terms(mmwr_week)
    x = np.column_stack([np.ones(len(s)), s])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return beta


def harmonic_predict(beta: np.ndarray, mmwr_week: np.ndarray) -> np.ndarray:
    s = seasonal_terms(mmwr_week)
    x = np.column_stack([np.ones(len(s)), s])
    return x @ beta


def ridge_fit(x_train: np.ndarray, y_train: np.ndarray, alpha: float) -> RidgeModel:
    mean_x = x_train.mean(axis=0)
    std_x = x_train.std(axis=0)
    std_x[std_x == 0] = 1.0

    x_train_z = (x_train - mean_x) / std_x
    y_mean = float(y_train.mean())
    y_center = y_train - y_mean

    xtx = x_train_z.T @ x_train_z
    beta = np.linalg.solve(xtx + alpha * np.eye(x_train_z.shape[1]), x_train_z.T @ y_center)
    return RidgeModel(mean_x=mean_x, std_x=std_x, y_mean=y_mean, beta=beta)


def ridge_predict(model: RidgeModel, x: np.ndarray) -> np.ndarray:
    x_z = (x - model.mean_x) / model.std_x
    return model.y_mean + (x_z @ model.beta)


def select_ridge_alpha_time_series(
    x_train: np.ndarray,
    y_train: np.ndarray,
    alpha_grid: list[float] | None = None,
    min_inner_train: int = 24,
    max_inner_predictions: int = 22,
) -> tuple[float, float, int]:
    grid = alpha_grid or ALPHA_GRID
    if len(y_train) <= min_inner_train + 1:
        return 1.0, np.nan, 0

    scores: list[tuple[float, float, int]] = []
    first_validation_idx = max(min_inner_train, len(y_train) - max_inner_predictions)
    for candidate_alpha in grid:
        errors: list[float] = []
        for j in range(first_validation_idx, len(y_train)):
            try:
                model = ridge_fit(x_train[:j], y_train[:j], alpha=float(candidate_alpha))
                pred = float(ridge_predict(model, x_train[j : j + 1])[0])
                errors.append(abs(float(y_train[j]) - pred))
            except np.linalg.LinAlgError:
                continue
        if errors:
            scores.append((float(np.mean(errors)), float(candidate_alpha), int(len(errors))))

    if not scores:
        return 1.0, np.nan, 0
    best_score, best_alpha, n_inner = sorted(scores, key=lambda item: (item[0], item[1]))[0]
    return float(best_alpha), float(best_score), int(n_inner)


def select_block_length(n: int) -> int:
    if n <= 2:
        return max(1, n)
    # Practical rule-of-thumb: O(n^(1/3)) growth for dependent bootstraps.
    return int(min(max(2, round(1.75 * (n ** (1.0 / 3.0)))), n))


def moving_block_bootstrap_ci(values: np.ndarray, block_length: int, n_boot: int = 600, seed: int = 42) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    n = int(len(v))
    if n == 0:
        return (np.nan, np.nan)

    block_length = int(min(max(1, block_length), n))
    rng = np.random.default_rng(seed)
    stats: list[float] = []
    max_start = max(1, n - block_length + 1)
    for _ in range(n_boot):
        sample: list[float] = []
        while len(sample) < n:
            start = int(rng.integers(0, max_start))
            sample.extend(v[start : start + block_length].tolist())
        stats.append(float(np.mean(sample[:n])))
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def build_horizon_frame(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """
    Operational framing: predictors at week t forecast outcome at week t+h.
    Keep only within-season contiguous week pairs (same MMWR year and week+h).
    """
    d = df.copy()
    d["origin_outcome"] = d["outcome_rate_per_100000"]
    d["origin_outcome_lag1"] = d["outcome_rate_per_100000"].shift(1)
    d["origin_outcome_lag2"] = d["outcome_rate_per_100000"].shift(2)
    for feature in FEATURES:
        d[f"{feature}_lag1"] = d[feature].shift(1)
        d[f"{feature}_lag2"] = d[feature].shift(2)
    d["target_outcome"] = d["outcome_rate_per_100000"].shift(-horizon)
    d["target_mmwr_year"] = d["mmwr_year"].shift(-horizon)
    d["target_mmwr_week"] = d["mmwr_week"].shift(-horizon)
    d["target_week_start"] = d["week_start"].shift(-horizon)
    if "deaths" in d.columns:
        d["target_deaths"] = d["deaths"].shift(-horizon)
    if "pop_100k" in d.columns:
        d["target_pop_100k"] = d["pop_100k"].shift(-horizon)

    keep = [
        "week_start",
        "mmwr_year",
        "mmwr_week",
        "target_week_start",
        "target_mmwr_year",
        "target_mmwr_week",
        "target_outcome",
        "origin_outcome",
        "origin_outcome_lag1",
        "origin_outcome_lag2",
        *FEATURES,
    ]
    keep.extend([f"{feature}_lag1" for feature in FEATURES])
    keep.extend([f"{feature}_lag2" for feature in FEATURES])
    keep.extend([c for c in ["target_deaths", "target_pop_100k"] if c in d.columns])
    d = d[keep]
    required_nonmissing = [
        "mmwr_year",
        "mmwr_week",
        "target_mmwr_year",
        "target_mmwr_week",
        "target_outcome",
        *FEATURES,
    ]
    d = d.dropna(subset=required_nonmissing).reset_index(drop=True)

    same_year = d["target_mmwr_year"].astype(int) == d["mmwr_year"].astype(int)
    contiguous_week = d["target_mmwr_week"].astype(int) == (d["mmwr_week"].astype(int) + int(horizon))
    d = d[same_year & contiguous_week].reset_index(drop=True)
    return d


def merge_count_inputs_if_needed(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach weekly death counts and denominators when the current analysis table
    predates the count-scale sensitivity analysis.
    """
    if {"deaths", "pop_100k"}.issubset(df.columns):
        return df
    raw_path = Path("data/raw/wonder_x30_parsed.csv")
    if not raw_path.exists():
        return df
    raw = pd.read_csv(raw_path)
    needed = ["mmwr_year", "mmwr_week", "deaths", "pop_100k"]
    optional = [c for c in ["suppressed"] if c in raw.columns]
    if not set(needed).issubset(raw.columns):
        return df
    raw = raw[needed + optional].drop_duplicates(["mmwr_year", "mmwr_week"])
    return df.merge(raw, on=["mmwr_year", "mmwr_week"], how="left")


def rolling_origin_eval(
    df: pd.DataFrame,
    horizon: int,
    alpha: float | None = 1.0,
    min_train: int = 40,
    compute_policies: bool = True,
) -> HorizonEval:
    d = build_horizon_frame(df, horizon)
    if len(d) <= min_train:
        empty = np.array([], dtype=float)
        return HorizonEval(
            horizon=horizon,
            n_pred=0,
            block_length=0,
            mae_ridge=np.nan,
            rmse_ridge=np.nan,
            mae_baseline=np.nan,
            rmse_baseline=np.nan,
            mae_improvement=np.nan,
            ci_lower=np.nan,
            ci_upper=np.nan,
            y_true=empty,
            pred_ridge=empty,
            pred_baseline=empty,
            hip_score=empty,
        )

    y_true: list[float] = []
    pred_ridge: list[float] = []
    pred_baseline: list[float] = []
    hip_score: list[float] = []

    policy_threshold_rows: list[dict[str, float | int | str]] = []
    policy_alert_rows: list[dict[str, float | int | str]] = []
    hyperparam_rows: list[dict[str, float | int | str]] = []
    cost_ratios = [5, 10, 50, 100]
    event_quantiles = [0.85, 0.90, 0.95]

    for i in range(min_train, len(d)):
        train = d.iloc[:i]
        test = d.iloc[i]

        y_train = train["target_outcome"].to_numpy(dtype=float)
        y_test = float(test["target_outcome"])

        # Baseline: harmonic seasonal regression (no climate predictors)
        train_week = train["mmwr_week"].to_numpy(dtype=int)
        test_week = np.array([int(test["mmwr_week"])], dtype=int)
        base_beta = harmonic_fit(train_week, y_train)
        yhat_base_train = harmonic_predict(base_beta, train_week)
        yhat_baseline = float(harmonic_predict(base_beta, test_week)[0])

        # Ridge: seasonal terms + climate signals
        season_train = seasonal_terms(train_week)
        season_test = seasonal_terms(test_week)
        x_train = np.column_stack([season_train, train[FEATURES].to_numpy(dtype=float)])
        x_test = np.column_stack([season_test, test[FEATURES].to_numpy(dtype=float).reshape(1, -1)])
        inner_score = np.nan
        inner_n = 0
        if alpha is None:
            selected_alpha, inner_score, inner_n = select_ridge_alpha_time_series(x_train, y_train)
        else:
            selected_alpha = float(alpha)
        model = ridge_fit(x_train, y_train, alpha=selected_alpha)
        yhat_ridge_train = ridge_predict(model, x_train)
        yhat_ridge = float(ridge_predict(model, x_test)[0])

        hyperparam_rows.append(
            {
                "outcome": OUTCOME_ID,
                "age_group": AGE_GROUP,
                "horizon_weeks": int(horizon),
                "t_index": int(len(y_true)),
                "training_size": int(len(y_train)),
                "selection": "fixed" if alpha is not None else "nested_time_series_mae",
                "selected_alpha": float(selected_alpha),
                "alpha_grid": ",".join(str(x) for x in ALPHA_GRID),
                "inner_metric": "mae",
                "inner_metric_value": float(inner_score) if np.isfinite(inner_score) else np.nan,
                "inner_n_pred_weeks": int(inner_n),
            }
        )

        y_true.append(y_test)
        pred_baseline.append(yhat_baseline)
        pred_ridge.append(yhat_ridge)
        hip_score.append(float(test["heat_index_pwmean"]))

        if horizon == 1 and compute_policies:
            # Online policy calibration on the training window only (no leakage).
            hip_train = train["heat_index_pwmean"].to_numpy(dtype=float)
            hip_test = float(test["heat_index_pwmean"])
            excess_train = yhat_ridge_train - yhat_base_train
            excess_test = float(yhat_ridge - yhat_baseline)

            policies = [
                ("hazard_only", hip_train, hip_test),
                ("health_risk", excess_train, excess_test),
            ]

            for q in event_quantiles:
                event_thr = float(np.quantile(y_train, float(q)))
                y_event_train = (y_train >= event_thr).astype(int)
                y_event = int(y_test >= event_thr)

                for ratio in cost_ratios:
                    for policy_name, score_train, score_test in policies:
                        thr = choose_cost_optimal_threshold(score_train, y_event_train, cost_ratio=ratio)
                        alert = int(float(score_test) >= float(thr)) if not np.isnan(thr) else 0
                        policy_threshold_rows.append(
                            {
                                "outcome": OUTCOME_ID,
                                "age_group": AGE_GROUP,
                                "horizon_weeks": 1,
                                "policy": policy_name,
                                "cost_ratio": int(ratio),
                                "t_index": int(len(y_true) - 1),
                                "training_size": int(len(y_train)),
                                "event_quantile": float(q),
                                "event_threshold": float(event_thr),
                                "score_threshold": float(thr),
                            }
                        )
                        policy_alert_rows.append(
                            {
                                "outcome": OUTCOME_ID,
                                "age_group": AGE_GROUP,
                                "horizon_weeks": 1,
                                "policy": policy_name,
                                "cost_ratio": int(ratio),
                                "event_quantile": float(q),
                                "t_index": int(len(y_true) - 1),
                                "event": int(y_event),
                                "alert": int(alert),
                            }
                        )

    y_true_arr = np.array(y_true, dtype=float)
    pred_ridge_arr = np.array(pred_ridge, dtype=float)
    pred_base_arr = np.array(pred_baseline, dtype=float)
    hip_arr = np.array(hip_score, dtype=float)

    abs_err_ridge = np.abs(y_true_arr - pred_ridge_arr)
    abs_err_base = np.abs(y_true_arr - pred_base_arr)
    improvement = abs_err_base - abs_err_ridge

    block_len = select_block_length(len(improvement))
    ci_l, ci_u = moving_block_bootstrap_ci(improvement, block_length=block_len)

    policy_thresholds = pd.DataFrame(policy_threshold_rows) if policy_threshold_rows else None
    policy_alerts = pd.DataFrame(policy_alert_rows) if policy_alert_rows else None
    hyperparams = pd.DataFrame(hyperparam_rows) if hyperparam_rows else None

    return HorizonEval(
        horizon=horizon,
        n_pred=len(y_true_arr),
        block_length=block_len,
        mae_ridge=float(abs_err_ridge.mean()) if len(abs_err_ridge) else np.nan,
        rmse_ridge=float(np.sqrt(np.mean((y_true_arr - pred_ridge_arr) ** 2))) if len(y_true_arr) else np.nan,
        mae_baseline=float(abs_err_base.mean()) if len(abs_err_base) else np.nan,
        rmse_baseline=float(np.sqrt(np.mean((y_true_arr - pred_base_arr) ** 2))) if len(y_true_arr) else np.nan,
        mae_improvement=float(improvement.mean()) if len(improvement) else np.nan,
        ci_lower=ci_l,
        ci_upper=ci_u,
        y_true=y_true_arr,
        pred_ridge=pred_ridge_arr,
        pred_baseline=pred_base_arr,
        hip_score=hip_arr,
        policy_thresholds=policy_thresholds,
        policy_alerts=policy_alerts,
        hyperparams=hyperparams,
    )


def model_matrix(frame: pd.DataFrame, feature_set: str) -> np.ndarray:
    week = frame["mmwr_week"].to_numpy(dtype=int)
    parts = [seasonal_terms(week)]

    if feature_set == "ar_seasonal":
        parts.append(frame[["origin_outcome", "origin_outcome_lag1", "origin_outcome_lag2"]].to_numpy(dtype=float))
    elif feature_set == "ar_delay_1w":
        parts.append(frame[["origin_outcome_lag1", "origin_outcome_lag2"]].to_numpy(dtype=float))
    elif feature_set == "ar_delay_2w":
        parts.append(frame[["origin_outcome_lag2"]].to_numpy(dtype=float))
    elif feature_set == "nonlinear_distributed_lag":
        lagged_features: list[str] = []
        for feature in FEATURES:
            lagged_features.extend([feature, f"{feature}_lag1", f"{feature}_lag2"])
        x = frame[lagged_features].to_numpy(dtype=float)
        parts.extend([x, x ** 2])
    elif feature_set == "current_climate":
        parts.append(frame[FEATURES].to_numpy(dtype=float))
    else:
        raise ValueError(f"Unknown feature_set: {feature_set}")

    return np.column_stack(parts)


def rolling_ridge_comparator(
    df: pd.DataFrame,
    horizon: int,
    model_name: str,
    feature_set: str,
    alpha: float | None = 1.0,
    min_train: int = 40,
) -> dict[str, float | int | str]:
    d = build_horizon_frame(df, horizon)
    if feature_set == "ar_seasonal":
        d = d.dropna(subset=["origin_outcome", "origin_outcome_lag1", "origin_outcome_lag2"]).reset_index(drop=True)
    elif feature_set == "ar_delay_1w":
        d = d.dropna(subset=["origin_outcome_lag1", "origin_outcome_lag2"]).reset_index(drop=True)
    elif feature_set == "ar_delay_2w":
        d = d.dropna(subset=["origin_outcome_lag2"]).reset_index(drop=True)
    elif feature_set == "nonlinear_distributed_lag":
        lagged_features: list[str] = []
        for feature in FEATURES:
            lagged_features.extend([feature, f"{feature}_lag1", f"{feature}_lag2"])
        d = d.dropna(subset=lagged_features).reset_index(drop=True)
    y_true: list[float] = []
    pred_model: list[float] = []
    pred_base: list[float] = []

    for i in range(min_train, len(d)):
        train = d.iloc[:i].copy()
        test = d.iloc[[i]].copy()
        y_train = train["target_outcome"].to_numpy(dtype=float)
        y_test = float(test["target_outcome"].iloc[0])

        train_week = train["mmwr_week"].to_numpy(dtype=int)
        test_week = test["mmwr_week"].to_numpy(dtype=int)
        base_beta = harmonic_fit(train_week, y_train)
        yhat_baseline = float(harmonic_predict(base_beta, test_week)[0])

        x_train = model_matrix(train, feature_set=feature_set)
        x_test = model_matrix(test, feature_set=feature_set)
        selected_alpha = float(alpha) if alpha is not None else select_ridge_alpha_time_series(x_train, y_train)[0]
        model = ridge_fit(x_train, y_train, alpha=selected_alpha)
        yhat_model = float(ridge_predict(model, x_test)[0])

        y_true.append(y_test)
        pred_base.append(yhat_baseline)
        pred_model.append(yhat_model)

    return summarize_comparator(
        model_name=model_name,
        horizon=horizon,
        y_true=np.array(y_true, dtype=float),
        pred_model=np.array(pred_model, dtype=float),
        pred_baseline=np.array(pred_base, dtype=float),
    )


def rolling_simple_comparator(
    df: pd.DataFrame,
    horizon: int,
    model_name: str,
    min_train: int = 40,
) -> dict[str, float | int | str]:
    d = build_horizon_frame(df, horizon)
    y_true: list[float] = []
    pred_model: list[float] = []
    pred_base: list[float] = []

    for i in range(min_train, len(d)):
        train = d.iloc[:i].copy()
        test = d.iloc[[i]].copy()
        y_train = train["target_outcome"].to_numpy(dtype=float)
        y_test = float(test["target_outcome"].iloc[0])

        train_week = train["mmwr_week"].to_numpy(dtype=int)
        test_week = test["mmwr_week"].to_numpy(dtype=int)
        base_beta = harmonic_fit(train_week, y_train)
        yhat_baseline = float(harmonic_predict(base_beta, test_week)[0])

        if model_name == "same_season_historical_median":
            same_week = train[train["mmwr_week"].astype(int) == int(test_week[0])]["target_outcome"].to_numpy(dtype=float)
            yhat_model = float(np.median(same_week)) if len(same_week) else float(np.median(y_train))
        elif model_name == "persistence_origin_mortality":
            yhat_model = float(test["origin_outcome"].iloc[0])
        else:
            raise ValueError(f"Unknown simple comparator: {model_name}")

        y_true.append(y_test)
        pred_base.append(yhat_baseline)
        pred_model.append(yhat_model)

    return summarize_comparator(
        model_name=model_name,
        horizon=horizon,
        y_true=np.array(y_true, dtype=float),
        pred_model=np.array(pred_model, dtype=float),
        pred_baseline=np.array(pred_base, dtype=float),
    )


def rolling_poisson_offset_comparator(
    df: pd.DataFrame,
    horizon: int,
    min_train: int = 40,
) -> dict[str, float | int | str]:
    d = build_horizon_frame(df, horizon)
    required = {"target_deaths", "target_pop_100k"}
    if not required.issubset(d.columns):
        return empty_comparator("poisson_offset_climate", horizon)

    y_true: list[float] = []
    pred_model: list[float] = []
    pred_base: list[float] = []

    for i in range(min_train, len(d)):
        train = d.iloc[:i].copy()
        test = d.iloc[[i]].copy()

        y_train_counts = train["target_deaths"].to_numpy(dtype=float)
        pop_train = train["target_pop_100k"].to_numpy(dtype=float) * 1000.0
        pop_test = float(test["target_pop_100k"].iloc[0]) * 1000.0
        y_test_rate = float(test["target_outcome"].iloc[0])
        if np.any(pop_train <= 0) or pop_test <= 0:
            continue

        train_week = train["mmwr_week"].to_numpy(dtype=int)
        test_week = test["mmwr_week"].to_numpy(dtype=int)
        base_beta = harmonic_fit(train_week, train["target_outcome"].to_numpy(dtype=float))
        yhat_baseline = float(harmonic_predict(base_beta, test_week)[0])

        x_train = np.column_stack([seasonal_terms(train_week), train[FEATURES].to_numpy(dtype=float)])
        x_test = np.column_stack([seasonal_terms(test_week), test[FEATURES].to_numpy(dtype=float)])
        x_train = sm.add_constant(x_train, has_constant="add")
        x_test = sm.add_constant(x_test, has_constant="add")

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = sm.GLM(
                    y_train_counts,
                    x_train,
                    family=sm.families.Poisson(),
                    offset=np.log(pop_train),
                ).fit(maxiter=100, disp=0)
            mu = float(fit.predict(x_test, offset=np.log([pop_test]))[0])
            yhat_model = (mu / pop_test) * 100000.0
        except Exception:
            yhat_model = float(np.nan)

        if np.isfinite(yhat_model):
            y_true.append(y_test_rate)
            pred_base.append(yhat_baseline)
            pred_model.append(yhat_model)

    return summarize_comparator(
        model_name="poisson_offset_climate",
        horizon=horizon,
        y_true=np.array(y_true, dtype=float),
        pred_model=np.array(pred_model, dtype=float),
        pred_baseline=np.array(pred_base, dtype=float),
    )


def empty_comparator(model_name: str, horizon: int) -> dict[str, float | int | str]:
    return {
        "model": model_name,
        "horizon_weeks": int(horizon),
        "mae": np.nan,
        "rmse": np.nan,
        "baseline_mae": np.nan,
        "delta_vs_harmonic_baseline": np.nan,
        "ci_lower": np.nan,
        "ci_upper": np.nan,
        "n_pred_weeks": 0,
        "bootstrap": "moving_block",
        "block_length": 0,
    }


def summarize_comparator(
    model_name: str,
    horizon: int,
    y_true: np.ndarray,
    pred_model: np.ndarray,
    pred_baseline: np.ndarray,
) -> dict[str, float | int | str]:
    if len(y_true) == 0:
        return empty_comparator(model_name, horizon)

    abs_model = np.abs(y_true - pred_model)
    abs_base = np.abs(y_true - pred_baseline)
    improvement = abs_base - abs_model
    block_len = select_block_length(len(improvement))
    ci_l, ci_u = moving_block_bootstrap_ci(improvement, block_length=block_len)
    return {
        "model": model_name,
        "horizon_weeks": int(horizon),
        "mae": float(abs_model.mean()),
        "rmse": float(np.sqrt(np.mean((y_true - pred_model) ** 2))),
        "baseline_mae": float(abs_base.mean()),
        "delta_vs_harmonic_baseline": float(improvement.mean()),
        "ci_lower": ci_l,
        "ci_upper": ci_u,
        "n_pred_weeks": int(len(y_true)),
        "bootstrap": "moving_block",
        "block_length": int(block_len),
    }


def run_comparator_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for horizon in [1, 2, 3]:
        rows.append(rolling_simple_comparator(df, horizon=horizon, model_name="same_season_historical_median"))
        rows.append(rolling_simple_comparator(df, horizon=horizon, model_name="persistence_origin_mortality"))
        rows.append(
            rolling_ridge_comparator(
                df,
                horizon=horizon,
                model_name="autoregressive_seasonal_ridge",
                feature_set="ar_seasonal",
                alpha=1.0,
            )
        )
        rows.append(
            rolling_ridge_comparator(
                df,
                horizon=horizon,
                model_name="autoregressive_delayed_1w",
                feature_set="ar_delay_1w",
                alpha=1.0,
            )
        )
        rows.append(
            rolling_ridge_comparator(
                df,
                horizon=horizon,
                model_name="autoregressive_delayed_2w",
                feature_set="ar_delay_2w",
                alpha=1.0,
            )
        )
        rows.append(rolling_poisson_offset_comparator(df, horizon=horizon))
        rows.append(
            rolling_ridge_comparator(
                df,
                horizon=horizon,
                model_name="quadratic_distributed_lag_ridge",
                feature_set="nonlinear_distributed_lag",
                alpha=10.0,
            )
        )
    out = pd.DataFrame(rows)
    out.to_csv("results/benchmarks/comparator_sensitivity.tsv", sep="\t", index=False)
    return out


def auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan

    order = np.argsort(s)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(s) + 1)
    pos_ranks = ranks[pos].sum()
    return float((pos_ranks - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def choose_cost_optimal_threshold(score: np.ndarray, y_event: np.ndarray, cost_ratio: int) -> float:
    s = np.asarray(score, dtype=float)
    y = np.asarray(y_event, dtype=int)
    ok = ~np.isnan(s)
    s = s[ok]
    y = y[ok]
    if len(s) == 0:
        return float(np.nan)

    # Efficient threshold search: sort scores and evaluate cost at each unique score value.
    # For threshold thr, alert = 1{score >= thr}.
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    pos = (y_sorted == 1).astype(int)
    neg = (y_sorted == 0).astype(int)

    prefix_pos = np.cumsum(pos)
    prefix_neg = np.cumsum(neg)
    total_neg = int(prefix_neg[-1])

    # Evaluate cost at the first index of each unique score (i.e., threshold = that score).
    uniq_first_idx = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    best_thr = float(s_sorted[0])
    best_cost = np.inf
    for i in uniq_first_idx:
        fn = int(prefix_pos[i - 1]) if i > 0 else 0
        fp = int(total_neg - (int(prefix_neg[i - 1]) if i > 0 else 0))
        c = float(int(cost_ratio) * fn + 1.0 * fp)
        thr = float(s_sorted[i])
        if c < best_cost or (c == best_cost and thr > best_thr):
            best_cost = c
            best_thr = thr
    return float(best_thr)


def decision_tables(eval_h1: HorizonEval) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Decision layer (h=1): online threshold calibration (train-only).

    - Event definition for calibration: top-decile weeks in training outcomes.
    - Policies:
      1) hazard_only: HIP (heat_index_pwmean) exceeds threshold
      2) health_risk: predicted excess mortality (ridge - harmonic baseline) exceeds threshold
    """
    if eval_h1.policy_thresholds is None or eval_h1.policy_alerts is None:
        empty = pd.DataFrame()
        return (empty, empty, empty, empty, empty)
    policy_thresholds = eval_h1.policy_thresholds.copy()
    alerts = eval_h1.policy_alerts.copy()

    event_quantiles = sorted({float(x) for x in alerts["event_quantile"].unique()}) if "event_quantile" in alerts.columns else [0.90]
    cost_ratios = sorted({int(x) for x in alerts["cost_ratio"].unique()})
    policies = sorted({str(x) for x in alerts["policy"].unique()})

    util_rows: list[dict[str, float | int | str]] = []
    cost_rows: list[dict[str, float | int | str]] = []

    for q in event_quantiles:
        for policy_name in policies:
            for ratio in cost_ratios:
                sub = alerts[(alerts["policy"].astype(str) == policy_name) & (alerts["cost_ratio"].astype(int) == int(ratio))].copy()
                if "event_quantile" in sub.columns:
                    sub = sub[sub["event_quantile"].astype(float) == float(q)].copy()
                if sub.empty:
                    continue
                y_event = sub["event"].to_numpy(dtype=int)
                alert = sub["alert"].to_numpy(dtype=int)
                tp = int(np.sum((alert == 1) & (y_event == 1)))
                tn = int(np.sum((alert == 0) & (y_event == 0)))
                fp = int(np.sum((alert == 1) & (y_event == 0)))
                fn = int(np.sum((alert == 0) & (y_event == 1)))
                n = int(len(sub))
                sens = tp / (tp + fn) if (tp + fn) else np.nan
                spec = tn / (tn + fp) if (tn + fp) else np.nan
                ppv = tp / (tp + fp) if (tp + fp) else np.nan
                npv = tn / (tn + fn) if (tn + fn) else np.nan
                util_rows.append(
                    {
                        "outcome": OUTCOME_ID,
                        "age_group": AGE_GROUP,
                        "policy": policy_name,
                        "horizon_weeks": 1,
                        "threshold_type": "online_train_only_expected_cost",
                        "event_quantile": float(q),
                        "cost_ratio": int(ratio),
                        "sensitivity": sens,
                        "specificity": spec,
                        "ppv": ppv,
                        "npv": npv,
                        "alert_freq": float(alert.mean()) if n else np.nan,
                        "tp": tp,
                        "tn": tn,
                        "fp": fp,
                        "fn": fn,
                        "n_eval_weeks": n,
                    }
                )
                per_week_cost = int(ratio) * ((alert == 0) & (y_event == 1)).astype(float) + ((alert == 1) & (y_event == 0)).astype(float)
                block_len = select_block_length(len(per_week_cost))
                ci_l, ci_u = moving_block_bootstrap_ci(per_week_cost, block_length=block_len, seed=1000 + int(ratio) + int(q * 100))
                cost_rows.append(
                    {
                        "outcome": OUTCOME_ID,
                        "age_group": AGE_GROUP,
                        "policy": policy_name,
                        "horizon_weeks": 1,
                        "threshold_type": "online_train_only_expected_cost",
                        "event_quantile": float(q),
                        "cost_ratio": int(ratio),
                        "expected_cost": float(np.mean(per_week_cost)) if n else np.nan,
                        "ci_lower": ci_l,
                        "ci_upper": ci_u,
                        "bootstrap": "moving_block",
                        "block_length": int(block_len),
                    }
                )

    util = pd.DataFrame(util_rows)
    expected_cost = pd.DataFrame(cost_rows)

    # Episode table: use the health-risk policy at cost_ratio=10 and a fixed event threshold
    # defined on the initial training window (for interpretability only; not used for expected cost).
    y = eval_h1.y_true
    p_ridge = eval_h1.pred_ridge
    p_base = eval_h1.pred_baseline
    excess = p_ridge - p_base

    init_n = max(1, min(40, len(y)))
    init_thr = float(np.quantile(y[:init_n], 0.90))
    y_event_fixed = (y >= init_thr).astype(int)
    excess_thr = float(np.quantile(excess[:init_n], 0.90))
    alert_fixed = (excess >= excess_thr).astype(int)

    episodes = []
    in_event = False
    start = 0
    for i, ev in enumerate(y_event_fixed):
        if ev == 1 and not in_event:
            in_event = True
            start = i
        if ev == 0 and in_event:
            end = i - 1
            pre_alert_idx = np.where(alert_fixed[: start + 1] == 1)[0]
            lead = start - pre_alert_idx[-1] if len(pre_alert_idx) else np.nan
            episodes.append(
                {
                    "episode_id": f"E{len(episodes) + 1}",
                    "start_week": int(start),
                    "end_week": int(end),
                    "alert_triggered": int(not np.isnan(lead)),
                    "lead_weeks": lead,
                }
            )
            in_event = False
    if in_event:
        end = len(y_event_fixed) - 1
        pre_alert_idx = np.where(alert_fixed[: start + 1] == 1)[0]
        lead = start - pre_alert_idx[-1] if len(pre_alert_idx) else np.nan
        episodes.append(
            {
                "episode_id": f"E{len(episodes) + 1}",
                "start_week": int(start),
                "end_week": int(end),
                "alert_triggered": int(not np.isnan(lead)),
                "lead_weeks": lead,
            }
        )

    episode_df = pd.DataFrame(episodes)
    onset = pd.DataFrame(
        [
            {
                "outcome": OUTCOME_ID,
                "age_group": AGE_GROUP,
                "policy": "health_risk",
                "threshold_type": "fixed_initial_window_quantile",
                "threshold_value": 90,
                "median_lead_weeks": float(episode_df["lead_weeks"].median()) if not episode_df.empty else np.nan,
                "iqr_lead_weeks": float(episode_df["lead_weeks"].quantile(0.75) - episode_df["lead_weeks"].quantile(0.25)) if not episode_df.empty else np.nan,
                "n_events": int(len(episode_df)),
            }
        ]
    )

    return util, expected_cost, onset, episode_df, policy_thresholds


def write_correlation_and_vif(df: pd.DataFrame) -> None:
    feat = df[FEATURES].copy()
    corr_p = feat.corr(method="pearson")
    corr_s = feat.corr(method="spearman")

    rows = []
    for a in FEATURES:
        for b in FEATURES:
            if a >= b:
                continue
            rows.append(
                {
                    "signal_a": a,
                    "signal_b": b,
                    "pearson_r": corr_p.loc[a, b],
                    "spearman_r": corr_s.loc[a, b],
                }
            )
    pd.DataFrame(rows).to_csv("results/analysis/signal_correlation_matrix.tsv", sep="\t", index=False)

    x = feat.to_numpy(dtype=float)
    vif_rows = []
    for i, col in enumerate(FEATURES):
        y_i = x[:, i]
        x_others = np.delete(x, i, axis=1)
        x_others = np.column_stack([np.ones(len(x_others)), x_others])
        beta, *_ = np.linalg.lstsq(x_others, y_i, rcond=None)
        y_hat = x_others @ beta
        ss_res = np.sum((y_i - y_hat) ** 2)
        ss_tot = np.sum((y_i - y_i.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot else 0.0
        vif = 1 / (1 - r2) if r2 < 0.999999 else np.inf
        vif_rows.append({"signal": col, "vif": vif})
    pd.DataFrame(vif_rows).to_csv("results/analysis/signal_vif.tsv", sep="\t", index=False)


def write_count_distribution(df: pd.DataFrame) -> None:
    if "deaths" not in df.columns:
        pd.DataFrame([{"metric": "available", "value": 0}]).to_csv("results/analysis/weekly_count_distribution.tsv", sep="\t", index=False)
        return

    d = df.copy()
    rows: list[dict[str, float | int | str]] = [
        {"metric": "n_heat_season_weeks", "value": int(len(d))},
        {"metric": "death_count_min", "value": float(d["deaths"].min())},
        {"metric": "death_count_p25", "value": float(d["deaths"].quantile(0.25))},
        {"metric": "death_count_median", "value": float(d["deaths"].median())},
        {"metric": "death_count_p75", "value": float(d["deaths"].quantile(0.75))},
        {"metric": "death_count_max", "value": float(d["deaths"].max())},
        {"metric": "death_count_mean", "value": float(d["deaths"].mean())},
        {"metric": "rate_min_per_100000", "value": float(d["outcome_rate_per_100000"].min())},
        {"metric": "rate_median_per_100000", "value": float(d["outcome_rate_per_100000"].median())},
        {"metric": "rate_max_per_100000", "value": float(d["outcome_rate_per_100000"].max())},
    ]
    if "suppressed" in d.columns:
        rows.append({"metric": "suppressed_or_reconstructed_weeks", "value": int(d["suppressed"].fillna(False).astype(bool).sum())})
    if "pop_100k" in d.columns:
        rows.extend(
            [
                {"metric": "population_100k_min", "value": float(d["pop_100k"].min())},
                {"metric": "population_100k_max", "value": float(d["pop_100k"].max())},
            ]
        )
    pd.DataFrame(rows).to_csv("results/analysis/weekly_count_distribution.tsv", sep="\t", index=False)


def write_bootstrap_sensitivity(horizon_results: list[HorizonEval]) -> None:
    rows: list[dict[str, float | int | str]] = []
    for r in horizon_results:
        improvement = np.abs(r.y_true - r.pred_baseline) - np.abs(r.y_true - r.pred_ridge)
        default_block = select_block_length(len(improvement))
        candidate_blocks = sorted({max(1, default_block // 2), default_block, min(len(improvement), default_block * 2)})
        for block_len in candidate_blocks:
            seed = 42 if block_len == default_block else 2000 + int(r.horizon) + int(block_len)
            ci_l, ci_u = moving_block_bootstrap_ci(improvement, block_length=block_len, seed=seed)
            rows.append(
                {
                    "outcome": OUTCOME_ID,
                    "age_group": AGE_GROUP,
                    "horizon_weeks": int(r.horizon),
                    "metric": "mae_improvement",
                    "block_length": int(block_len),
                    "is_default": int(block_len == default_block),
                    "delta_vs_baseline": float(np.mean(improvement)) if len(improvement) else np.nan,
                    "ci_lower": ci_l,
                    "ci_upper": ci_u,
                    "n_pred_weeks": int(len(improvement)),
                    "bootstrap": "moving_block",
                }
            )
    pd.DataFrame(rows).to_csv("results/benchmarks/bootstrap_sensitivity.tsv", sep="\t", index=False)


def run_reporting_lag_sensitivity(df: pd.DataFrame) -> None:
    if len(df) <= 20:
        return
    d = df.iloc[:-8].copy()
    out = rolling_origin_eval(d, horizon=1, alpha=None, compute_policies=False)

    rows_eval = [
        {
            "outcome": OUTCOME_ID,
            "age_group": AGE_GROUP,
            "horizon_weeks": 1,
            "split_scheme": "rolling_origin_exclude_last_8w",
            "metric": "mae",
            "value": out.mae_ridge,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "model": "ridge",
            "n_pred_weeks": out.n_pred,
            "bootstrap": "moving_block",
            "block_length": out.block_length,
        },
        {
            "outcome": OUTCOME_ID,
            "age_group": AGE_GROUP,
            "horizon_weeks": 1,
            "split_scheme": "rolling_origin_exclude_last_8w",
            "metric": "mae",
            "value": out.mae_baseline,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "model": "seasonal_baseline_harmonic",
            "n_pred_weeks": out.n_pred,
            "bootstrap": "moving_block",
            "block_length": out.block_length,
        },
    ]
    pd.DataFrame(rows_eval).to_csv("results/benchmarks_reporting_lag/forecast_eval.tsv", sep="\t", index=False)

    rows_paired = [
        {
            "outcome": OUTCOME_ID,
            "age_group": AGE_GROUP,
            "horizon_weeks": 1,
            "split_scheme": "rolling_origin_exclude_last_8w",
            "metric": "mae_improvement",
            "delta_vs_baseline": out.mae_improvement,
            "ci_lower": out.ci_lower,
            "ci_upper": out.ci_upper,
            "n_pred_weeks": out.n_pred,
            "bootstrap": "moving_block",
            "block_length": out.block_length,
        }
    ]
    pd.DataFrame(rows_paired).to_csv("results/benchmarks_reporting_lag/forecast_eval_paired.tsv", sep="\t", index=False)


def run_source_restriction_sensitivity(df: pd.DataFrame, max_year: int = 2020) -> None:
    """
    Sensitivity: restrict the analysis to a consistent CDC WONDER finalized window
    (1999–max_year) to check for any structural break effects when later years are
    sourced from a different query endpoint.
    """
    d = df.copy()
    if "mmwr_year" not in d.columns:
        return
    d = d[d["mmwr_year"].astype(int) <= int(max_year)].copy()
    d = d.sort_values(["mmwr_year", "mmwr_week"]).reset_index(drop=True)
    if len(d) < 60:
        return

    out_dir = Path("results/benchmarks_source_restriction")
    out_dir.mkdir(parents=True, exist_ok=True)

    horizon_results = [rolling_origin_eval(d, h, alpha=None, compute_policies=False) for h in [1, 2, 3]]
    paired_rows = []
    forecast_rows = []
    for r in horizon_results:
        paired_rows.append(
            {
                "outcome": OUTCOME_ID,
                "age_group": AGE_GROUP,
                "horizon_weeks": r.horizon,
                "metric": "mae_improvement",
                "delta_vs_baseline": r.mae_improvement,
                "ci_lower": r.ci_lower,
                "ci_upper": r.ci_upper,
                "n_pred_weeks": r.n_pred,
                "bootstrap": "moving_block",
                "block_length": r.block_length,
                "split_scheme": f"rolling_origin_mmwr_year_le_{int(max_year)}",
            }
        )
        forecast_rows.append(
            {
                "outcome": OUTCOME_ID,
                "age_group": AGE_GROUP,
                "horizon_weeks": r.horizon,
                "split_scheme": f"rolling_origin_mmwr_year_le_{int(max_year)}",
                "metric": "mae",
                "value": r.mae_ridge,
                "ci_lower": r.ci_lower,
                "ci_upper": r.ci_upper,
                "model": "ridge",
                "n_pred_weeks": r.n_pred,
                "bootstrap": "moving_block",
                "block_length": r.block_length,
            }
        )
        forecast_rows.append(
            {
                "outcome": OUTCOME_ID,
                "age_group": AGE_GROUP,
                "horizon_weeks": r.horizon,
                "split_scheme": f"rolling_origin_mmwr_year_le_{int(max_year)}",
                "metric": "mae",
                "value": r.mae_baseline,
                "ci_lower": np.nan,
                "ci_upper": np.nan,
                "model": "seasonal_baseline_harmonic",
                "n_pred_weeks": r.n_pred,
                "bootstrap": "moving_block",
                "block_length": r.block_length,
            }
        )

    pd.DataFrame(paired_rows).to_csv(out_dir / "forecast_eval_paired.tsv", sep="\t", index=False)
    pd.DataFrame(forecast_rows).to_csv(out_dir / "forecast_eval.tsv", sep="\t", index=False)


def build_weekly_composite_from_stations(
    weekly_station: pd.DataFrame,
    exclude_station: str | None = None,
    weight_scheme: str = "population",
) -> pd.DataFrame:
    d = weekly_station.copy()
    if exclude_station is not None:
        d = d[d["STATION"].astype(str) != str(exclude_station)].copy()

    if weight_scheme == "equal":
        d["weight"] = 1.0
    elif weight_scheme != "population":
        raise ValueError(f"Unknown weight_scheme: {weight_scheme}")

    d = d.dropna(subset=["weight"]).copy()

    def _weighted(g: pd.DataFrame, col: str) -> float:
        w = g["weight"].to_numpy(dtype=float)
        x = g[col].to_numpy(dtype=float)
        w_sum = float(np.sum(w))
        if w_sum <= 0:
            return float(np.nan)
        return float(np.sum(w * x) / w_sum)

    out_rows = []
    for (y, w, ws), g in d.groupby(["mmwr_year", "mmwr_week", "week_start"], as_index=False):
        out_rows.append(
            {
                "mmwr_year": int(y),
                "mmwr_week": int(w),
                "week_start": ws,
                "heat_index_pwmean": _weighted(g, "heat_index_mean"),
                "cdd90_pw": _weighted(g, "cdd90"),
                "non_cooling_nights_pw": _weighted(g, "ncn"),
                "nws_advisory_days_pw": _weighted(g, "apd"),
                "n_stations": int(g["STATION"].nunique()),
            }
        )
    return pd.DataFrame(out_rows).sort_values(["mmwr_year", "mmwr_week"]).reset_index(drop=True)


def run_sensitivity_analyses(df_base: pd.DataFrame) -> None:
    station_path = Path("results/analysis/climate_weekly_by_station.tsv")
    if not station_path.exists():
        return

    weekly_station = pd.read_csv(station_path, sep="\t")
    stations = sorted({str(x) for x in weekly_station["STATION"].dropna().astype(str).unique()})

    outcomes = df_base[["mmwr_year", "mmwr_week", "week_start", "outcome_rate_per_100000", "outcome_source"]].copy()

    scenarios: list[dict[str, object]] = [
        {"scenario_id": "main_population_weight", "exclude_station": None, "weight_scheme": "population", "noise_sd_frac": 0.0},
        {"scenario_id": "equal_weight", "exclude_station": None, "weight_scheme": "equal", "noise_sd_frac": 0.0},
    ]
    for st in stations:
        scenarios.append({"scenario_id": f"loso_{st}", "exclude_station": st, "weight_scheme": "population", "noise_sd_frac": 0.0})
    for sd in [0.25, 0.50]:
        scenarios.append({"scenario_id": f"noise_{sd:g}sd", "exclude_station": None, "weight_scheme": "population", "noise_sd_frac": sd})

    sens_forecast_rows = []

    rng = np.random.default_rng(7)

    for sc in scenarios:
        scenario_id = str(sc["scenario_id"])
        exclude_station = sc["exclude_station"]
        weight_scheme = str(sc["weight_scheme"])
        noise_sd_frac = float(sc["noise_sd_frac"])

        comp = build_weekly_composite_from_stations(weekly_station, exclude_station=exclude_station, weight_scheme=weight_scheme)
        d = outcomes.merge(comp, on=["mmwr_year", "mmwr_week", "week_start"], how="inner")
        d = d.sort_values(["mmwr_year", "mmwr_week"]).reset_index(drop=True)

        if noise_sd_frac > 0:
            for col in FEATURES:
                sd = float(d[col].std(ddof=0)) if len(d) else 0.0
                if sd > 0:
                    d[col] = d[col] + rng.normal(0.0, noise_sd_frac * sd, size=len(d))

        heat_mask = d["mmwr_week"].between(HEAT_SEASON_WEEK_MIN, HEAT_SEASON_WEEK_MAX)
        real_mask = d["outcome_source"].str.startswith("CDC_WONDER") if "outcome_source" in d.columns else pd.Series(True, index=d.index)
        d = d[heat_mask & real_mask].reset_index(drop=True)

        h1 = rolling_origin_eval(d, horizon=1, alpha=None, compute_policies=False)
        sens_forecast_rows.append(
            {
                "scenario_id": scenario_id,
                "exclude_station": exclude_station or "",
                "weight_scheme": weight_scheme,
                "noise_sd_frac": noise_sd_frac,
                "horizon_weeks": 1,
                "mae_ridge": h1.mae_ridge,
                "mae_baseline": h1.mae_baseline,
                "mae_improvement": h1.mae_improvement,
                "ci_lower": h1.ci_lower,
                "ci_upper": h1.ci_upper,
                "n_pred_weeks": h1.n_pred,
                "bootstrap": "moving_block",
                "block_length": h1.block_length,
            }
        )

    if sens_forecast_rows:
        pd.DataFrame(sens_forecast_rows).to_csv("results/benchmarks/sensitivity_forecast_eval.tsv", sep="\t", index=False)
    stale_cost = Path("results/benchmarks/sensitivity_expected_cost.tsv")
    if stale_cost.exists():
        stale_cost.unlink()


def main() -> int:
    if os.environ.get("HEAT_REPRODUCE_LEGACY") != "1":
        raise SystemExit("Historical monthly-allocation analysis. Use make ajpm or make legacy-full-run.")
    ensure_dirs()
    src = Path("results/analysis/analysis_table.tsv")
    if not src.exists():
        raise FileNotFoundError("Missing results/analysis/analysis_table.tsv. Run preprocess first.")

    df = pd.read_csv(src, sep="\t")
    df = merge_count_inputs_if_needed(df)
    df = df.sort_values(["mmwr_year", "mmwr_week"]).reset_index(drop=True)

    heat_mask = df["mmwr_week"].between(HEAT_SEASON_WEEK_MIN, HEAT_SEASON_WEEK_MAX)
    real_mask = df["outcome_source"].str.startswith("CDC_WONDER") if "outcome_source" in df.columns else pd.Series(True, index=df.index)
    df = df[heat_mask & real_mask].reset_index(drop=True)
    print(f"Analysis restricted to {len(df)} real CDC heat-season weeks (MMWR {HEAT_SEASON_WEEK_MIN}-{HEAT_SEASON_WEEK_MAX}).")

    horizon_results = [rolling_origin_eval(df, h, alpha=None) for h in [1, 2, 3]]

    forecast_rows = []
    paired_rows = []
    method_rows = []
    claim_rows = []
    hyperparam_frames = []

    for r in horizon_results:
        if r.hyperparams is not None and not r.hyperparams.empty:
            hyperparam_frames.append(r.hyperparams)
        forecast_rows.append(
            {
                "outcome": OUTCOME_ID,
                "age_group": AGE_GROUP,
                "horizon_weeks": r.horizon,
                "split_scheme": "rolling_origin",
                "metric": "mae",
                "value": r.mae_ridge,
                "ci_lower": r.ci_lower,
                "ci_upper": r.ci_upper,
                "model": "ridge",
                "n_pred_weeks": r.n_pred,
                "bootstrap": "moving_block",
                "block_length": r.block_length,
            }
        )
        forecast_rows.append(
            {
                "outcome": OUTCOME_ID,
                "age_group": AGE_GROUP,
                "horizon_weeks": r.horizon,
                "split_scheme": "rolling_origin",
                "metric": "mae",
                "value": r.mae_baseline,
                "ci_lower": np.nan,
                "ci_upper": np.nan,
                "model": "seasonal_baseline_harmonic",
                "n_pred_weeks": r.n_pred,
                "bootstrap": "moving_block",
                "block_length": r.block_length,
            }
        )
        paired_rows.append(
            {
                "outcome": OUTCOME_ID,
                "age_group": AGE_GROUP,
                "horizon_weeks": r.horizon,
                "metric": "mae_improvement",
                "delta_vs_baseline": r.mae_improvement,
                "ci_lower": r.ci_lower,
                "ci_upper": r.ci_upper,
                "n_pred_weeks": r.n_pred,
                "bootstrap": "moving_block",
                "block_length": r.block_length,
            }
        )
        method_rows.extend(
            [
                {"method": "ridge", "metric": f"h{r.horizon}_mae", "value": r.mae_ridge},
                {"method": "seasonal_baseline_harmonic", "metric": f"h{r.horizon}_mae", "value": r.mae_baseline},
            ]
        )
        claim_rows.append(
            {
                "claim_id": "C1",
                "dataset_id": "NOAA_climate_proxy",
                "outcome": OUTCOME_ID,
                "model": "ridge",
                "effect_type": f"h{r.horizon}_mae_improvement",
                "effect": r.mae_improvement,
                "ci_lower": r.ci_lower,
                "ci_upper": r.ci_upper,
                "pvalue": np.nan,
                "fdr": np.nan,
                "n": r.n_pred,
            }
        )

    pd.DataFrame(forecast_rows).to_csv("results/benchmarks/forecast_eval.tsv", sep="\t", index=False)
    pd.DataFrame(paired_rows).to_csv("results/benchmarks/forecast_eval_paired.tsv", sep="\t", index=False)
    pd.DataFrame(method_rows).to_csv("results/benchmarks/method_benchmark.tsv", sep="\t", index=False)
    pd.DataFrame(claim_rows).to_csv("results/effect_sizes/claim_effects.tsv", sep="\t", index=False)
    if hyperparam_frames:
        pd.concat(hyperparam_frames, ignore_index=True).to_csv("results/benchmarks/hyperparams.tsv", sep="\t", index=False)
    write_bootstrap_sensitivity(horizon_results)

    h1 = horizon_results[0]
    alert_utility, expected_cost, onset, episode_log, policy_thresholds = decision_tables(h1)
    alert_utility.to_csv("results/benchmarks/alert_utility.tsv", sep="\t", index=False)
    expected_cost.to_csv("results/benchmarks/expected_cost.tsv", sep="\t", index=False)
    onset.to_csv("results/benchmarks/onset_lead_time.tsv", sep="\t", index=False)
    episode_log.to_csv("results/benchmarks/pseudo_prospective_episode_log.tsv", sep="\t", index=False)
    policy_thresholds.to_csv("results/benchmarks/policy_thresholds.tsv", sep="\t", index=False)

    # AUC (supplementary diagnostic only): fixed event threshold from initial window (leakage-safe)
    if len(h1.y_true):
        init_n = max(1, min(40, len(h1.y_true)))
        thr = float(np.quantile(h1.y_true[:init_n], 0.90))
        y_event = (h1.y_true >= thr).astype(int)
        auc = auc_binary(y_event, h1.pred_ridge)
        pred_eval = pd.DataFrame(
            [
                {
                    "dataset_id": "NOAA_climate_proxy",
                    "split_or_cohort": "rolling_origin",
                    "event_definition": "fixed_initial_window_top_decile",
                    "auc": auc,
                    "n": int(len(y_event)),
                }
            ]
        )
    else:
        pred_eval = pd.DataFrame([{"dataset_id": "NOAA_climate_proxy", "split_or_cohort": "rolling_origin", "auc": np.nan, "n": 0}])
    pred_eval.to_csv("results/benchmarks/prediction_eval.tsv", sep="\t", index=False)

    rep = pd.DataFrame(
        [
            {
                "dataset_id": "US_weighted_proxy",
                "horizon_weeks": r.horizon,
                "mae_ridge": r.mae_ridge,
                "mae_baseline": r.mae_baseline,
                "mae_improvement": r.mae_improvement,
                "ci_lower": r.ci_lower,
                "ci_upper": r.ci_upper,
                "bootstrap": "moving_block",
                "block_length": r.block_length,
            }
            for r in horizon_results
        ]
    )
    rep.to_csv("results/replication/combined_summary.tsv", sep="\t", index=False)
    rep.to_csv("results/replication/state_effects.tsv", sep="\t", index=False)

    write_correlation_and_vif(df)
    write_count_distribution(df)
    run_reporting_lag_sensitivity(df)
    run_source_restriction_sensitivity(df, max_year=2020)
    run_sensitivity_analyses(df)
    run_comparator_sensitivity(df)

    print("Analysis stage completed operational horizons + harmonic baseline + moving-block CI + online policies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
