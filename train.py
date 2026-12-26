from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.dummy import DummyRegressor
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=FutureWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_PATH = Path(__file__).with_name("dubai_taxi_fares.csv")
TARGET = "fare_aed"
ID_COLUMN = "trip_id"
CATEGORICAL_COLUMNS = ("pickup_area", "time_of_day", "booking_method")
BASE_FEATURES = [*CATEGORICAL_COLUMNS, "passengers"]
TIME_LABELS = ("Daytime", "Evening peak", "Morning peak", "Night", "Unknown")
BOOKING_LABELS = ("App", "Street", "Unknown")


def normalize_category(value: Any, column: str) -> str:
    if pd.isna(value) or not str(value).strip():
        return "Unknown"

    original = str(value).strip()
    key = original.casefold()
    labels = {
        "pickup_area": {
            "dubai marina": "Dubai Marina",
            "downtown": "Downtown Dubai",
            "downtown dubai": "Downtown Dubai",
            "deira": "Deira",
            "dubai airport": "Dubai Airport",
            "dxb airport": "Dubai Airport",
            "business bay": "Business Bay",
            "al barsha": "Al Barsha",
            "jumeirah village circle": "Jumeirah Village Circle",
            "jvc": "Jumeirah Village Circle",
        },
        "time_of_day": {
            "daytime": "Daytime",
            "evening peak": "Evening peak",
            "morning peak": "Morning peak",
            "night": "Night",
        },
        "booking_method": {
            "app": "App",
            "street": "Street",
            "street hail": "Street",
        },
    }
    return labels[column].get(key, original)


def clean_categories(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    for column in CATEGORICAL_COLUMNS:
        cleaned[column] = cleaned[column].map(
            lambda value: normalize_category(value, column)
        )
    return cleaned


def correct_duration_units(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    cleaned = frame.copy()
    duration = pd.to_numeric(cleaned["trip_duration_min"], errors="coerce")
    seconds_mask = duration.gt(180) & np.isclose(duration % 60, 0, equal_nan=False)
    cleaned["trip_duration_min"] = duration.where(~seconds_mask, duration / 60)
    return cleaned, int(seconds_mask.sum())


def correct_distance_units(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    cleaned = frame.copy()
    distance = pd.to_numeric(cleaned["distance_km"], errors="coerce")
    meters_mask = distance.gt(1000) & np.isclose(distance % 100, 0, equal_nan=False)
    cleaned["distance_km"] = distance.where(~meters_mask, distance / 1000)
    return cleaned, int(meters_mask.sum())


def correct_fare_units(fares: pd.Series) -> tuple[pd.Series, int]:
    numeric_fares = pd.to_numeric(fares, errors="coerce")
    cents_mask = numeric_fares.gt(1000) & np.isclose(
        numeric_fares % 50, 0, equal_nan=False
    )
    return numeric_fares.where(~cents_mask, numeric_fares / 100), int(cents_mask.sum())


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = clean_categories(frame)
    features, _ = correct_duration_units(features)
    features, _ = correct_distance_units(features)

    numeric_columns = (
        "distance_km",
        "trip_duration_min",
        "waiting_time_min",
        "toll_gates",
        "passengers",
    )
    for column in numeric_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    distance = features["distance_km"]
    duration = features["trip_duration_min"]
    features["average_speed_kmh"] = (distance / duration) * 60
    features.loc[duration.le(0) | distance.lt(0), "average_speed_kmh"] = np.nan
    features["waiting_time_missing"] = features["waiting_time_min"].isna().astype(float)
    features["airport_pickup"] = features["pickup_area"].eq("Dubai Airport").astype(float)
    features["toll_count"] = features["toll_gates"]

    for label in TIME_LABELS:
        features[f"distance_time_{label}"] = distance * features["time_of_day"].eq(label)
    for label in BOOKING_LABELS:
        features[f"distance_booking_{label}"] = (
            distance * features["booking_method"].eq(label)
        )

    features["short_trip_under_2km"] = distance.lt(2).astype(float)
    features["distance_after_2km"] = (distance - 2).clip(lower=0)
    return features


def write_eda_report(frame: pd.DataFrame, output_path: Path) -> None:
    lines = [
        f"Shape: {frame.shape}",
        "",
        "Dtypes:",
        frame.dtypes.to_string(),
        "",
        "Missing values:",
        frame.isna().sum().to_string(),
        "",
        f"Exact duplicate rows: {frame.duplicated().sum()}",
        f"Duplicate trip_id values: {frame[ID_COLUMN].duplicated().sum()}",
        "",
        "Unique categorical values:",
    ]
    for column in frame.select_dtypes(include=["object", "string", "category"]).columns:
        values = sorted(frame[column].dropna().astype(str).unique().tolist())
        lines.append(f"{column} ({len(values)} unique): {values}")

    lines.extend(["", "Numeric ranges:"])
    for column in frame.select_dtypes(include="number").columns:
        lines.append(
            f"{column}: min={frame[column].min()}, max={frame[column].max()}"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:18]))
    print(f"\nFull EDA (including every trip_id value): {output_path}")


def numeric_and_categorical_features(features: list[str]) -> tuple[list[str], list[str]]:
    categorical = [column for column in CATEGORICAL_COLUMNS if column in features]
    numeric = [column for column in features if column not in categorical]
    return numeric, categorical


def make_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    scale_numeric: bool,
) -> ColumnTransformer:
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", RobustScaler()))

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_features:
        transformers.append(
            ("numeric", Pipeline(numeric_steps), numeric_features)
        )
    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")


def make_regressor(
    name: str,
    features: list[str],
    params: dict[str, Any] | None = None,
) -> Any:
    params = {} if params is None else params.copy()
    numeric, categorical = numeric_and_categorical_features(features)
    linear_models = {"Linear Regression", "Ridge", "Huber"}
    scale_numeric = name in linear_models
    preprocessor = make_preprocessor(numeric, categorical, scale_numeric)

    if name == "Mean baseline":
        return DummyRegressor(strategy="mean")
    if name == "Linear Regression":
        estimator = LinearRegression()
    elif name == "Ridge":
        estimator = Ridge(alpha=params.pop("alpha", 10.0))
    elif name == "Huber":
        estimator = HuberRegressor(
            epsilon=params.pop("epsilon", 1.35),
            alpha=params.pop("alpha", 0.0001),
            max_iter=500,
        )
    elif name == "Random Forest":
        estimator = RandomForestRegressor(
            n_estimators=params.pop("n_estimators", 180),
            max_depth=params.pop("max_depth", None),
            min_samples_leaf=params.pop("min_samples_leaf", 2),
            max_features=params.pop("max_features", 1.0),
            n_jobs=1,
            random_state=42,
        )
    elif name in {"XGBoost", "Residual boosting"}:
        estimator = XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            n_estimators=params.pop("n_estimators", 250),
            max_depth=params.pop("max_depth", 5),
            learning_rate=params.pop("learning_rate", 0.05),
            subsample=params.pop("subsample", 0.85),
            colsample_bytree=params.pop("colsample_bytree", 0.85),
            min_child_weight=params.pop("min_child_weight", 2.0),
            reg_lambda=params.pop("reg_lambda", 2.0),
            n_jobs=1,
            random_state=42,
            verbosity=0,
        )
    elif name == "LightGBM":
        estimator = LGBMRegressor(
            n_estimators=params.pop("n_estimators", 250),
            num_leaves=params.pop("num_leaves", 31),
            learning_rate=params.pop("learning_rate", 0.05),
            min_child_samples=params.pop("min_child_samples", 20),
            reg_lambda=params.pop("reg_lambda", 1.0),
            verbosity=-1,
            n_jobs=1,
            random_state=42,
        )
    elif name == "CatBoost":
        estimator = CatBoostRegressor(
            iterations=params.pop("iterations", 250),
            depth=params.pop("depth", 6),
            learning_rate=params.pop("learning_rate", 0.05),
            l2_leaf_reg=params.pop("l2_leaf_reg", 3.0),
            loss_function="RMSE",
            verbose=False,
            thread_count=1,
            random_seed=42,
            allow_writing_files=False,
        )
    else:
        raise ValueError(f"Unknown model: {name}")

    if name == "Mean baseline":
        return estimator
    return Pipeline([("preprocessor", preprocessor), ("regressor", estimator)])


class ResidualBoostingRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        numeric_features: tuple[str, ...],
        categorical_features: tuple[str, ...],
        formula_alpha: float = 10.0,
        booster_params: dict[str, Any] | None = None,
    ) -> None:
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.formula_alpha = formula_alpha
        self.booster_params = booster_params

    def fit(self, X: pd.DataFrame, y: pd.Series) -> ResidualBoostingRegressor:
        features = [*self.categorical_features, *self.numeric_features]
        self.formula_model_ = make_regressor(
            "Ridge", features, {"alpha": self.formula_alpha}
        )
        self.formula_model_.fit(X, y)
        residuals = np.asarray(y) - self.formula_model_.predict(X)
        self.residual_model_ = make_regressor(
            "Residual boosting", features, self.booster_params
        )
        self.residual_model_.fit(X, residuals)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, ["formula_model_", "residual_model_"])
        return self.formula_model_.predict(X) + self.residual_model_.predict(X)


ResidualBoostingRegressor.__module__ = "train"


class TaxiFeatureBuilder(BaseEstimator, TransformerMixin):
    def __init__(self, feature_columns: tuple[str, ...]) -> None:
        self.feature_columns = feature_columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> TaxiFeatureBuilder:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        engineered = make_features(X)
        return engineered.loc[:, list(self.feature_columns)]


TaxiFeatureBuilder.__module__ = "train"


def cv_rmse(estimator: Any, X: pd.DataFrame, y: pd.Series, cv: KFold) -> float:
    scores = cross_val_score(
        estimator,
        X,
        y,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=1,
        error_score="raise",
    )
    return float(-scores.mean())


def select_features(
    X: pd.DataFrame, y: pd.Series, cv: KFold
) -> tuple[list[str], pd.DataFrame]:
    selected = BASE_FEATURES.copy()
    candidate_groups = [
        ("distance", ["distance_km"]),
        ("duration", ["trip_duration_min"]),
        ("estimated_wait", ["waiting_time_min", "waiting_time_missing"]),
        ("average_speed", ["average_speed_kmh"]),
        ("airport_pickup", ["airport_pickup"]),
        (
            "time_of_day_x_distance",
            [f"distance_time_{label}" for label in TIME_LABELS],
        ),
        (
            "booking_method_x_distance",
            [f"distance_booking_{label}" for label in BOOKING_LABELS],
        ),
        ("toll_count", ["toll_count"]),
        ("minimum_fare_effect", ["short_trip_under_2km", "distance_after_2km"]),
    ]
    records: list[dict[str, Any]] = []
    current_score = cv_rmse(make_regressor("Ridge", selected), X[selected], y, cv)
    records.append(
        {"feature_group": "base", "accepted": True, "cv_rmse": current_score}
    )
    print(f"Feature selection base CV RMSE: {current_score:.4f}")

    for group, columns in candidate_groups:
        proposed = selected + columns
        score = cv_rmse(make_regressor("Ridge", proposed), X[proposed], y, cv)
        accepted = score < current_score
        records.append(
            {"feature_group": group, "accepted": accepted, "cv_rmse": score}
        )
        print(
            f"Feature group {group}: CV RMSE={score:.4f} "
            f"({'kept' if accepted else 'rejected'})"
        )
        if accepted:
            selected = proposed
            current_score = score

    return selected, pd.DataFrame(records)


def score_models(
    X: pd.DataFrame,
    y: pd.Series,
    features: list[str],
    cv: KFold,
) -> tuple[dict[str, Any], pd.DataFrame]:
    names = [
        "Mean baseline",
        "Linear Regression",
        "Ridge",
        "Huber",
        "Random Forest",
        "XGBoost",
        "LightGBM",
        "CatBoost",
    ]
    models: dict[str, Any] = {}
    scores: list[dict[str, Any]] = []
    for name in names:
        model = make_regressor(name, features)
        score = cv_rmse(model, X[features], y, cv)
        models[name] = model
        scores.append({"model": name, "cv_rmse": score, "stage": "initial"})
        print(f"{name}: 5-fold CV RMSE={score:.4f}")

    numeric, categorical = numeric_and_categorical_features(features)
    residual = ResidualBoostingRegressor(
        numeric_features=tuple(numeric),
        categorical_features=tuple(categorical),
    )
    residual_score = cv_rmse(residual, X[features], y, cv)
    models["Linear + residual boosting"] = residual
    scores.append(
        {
            "model": "Linear + residual boosting",
            "cv_rmse": residual_score,
            "stage": "initial",
        }
    )
    print(f"Linear + residual boosting: 5-fold CV RMSE={residual_score:.4f}")
    return models, pd.DataFrame(scores)


def suggest_params(trial: optuna.Trial, name: str) -> dict[str, Any]:
    if name == "Ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}
    if name == "Huber":
        return {
            "alpha": trial.suggest_float("alpha", 1e-6, 1.0, log=True),
            "epsilon": trial.suggest_float("epsilon", 1.1, 2.5),
        }
    if name == "Random Forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 350, step=50),
            "max_depth": trial.suggest_categorical("max_depth", [None, 8, 14, 22]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_float("max_features", 0.5, 1.0),
        }
    if name in {"XGBoost", "Linear + residual boosting"}:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 450, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
            **(
                {"formula_alpha": trial.suggest_float("formula_alpha", 0.01, 300, log=True)}
                if name == "Linear + residual boosting"
                else {}
            ),
        }
    if name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 450, step=50),
            "num_leaves": trial.suggest_int("num_leaves", 8, 64),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
        }
    if name == "CatBoost":
        return {
            "iterations": trial.suggest_int("iterations", 100, 450, step=50),
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.1, 20.0, log=True),
        }
    raise ValueError(f"{name} does not have tunable hyperparameters")


def make_tuned_model(
    name: str,
    params: dict[str, Any],
    features: list[str],
) -> Any:
    if name == "Linear + residual boosting":
        numeric, categorical = numeric_and_categorical_features(features)
        booster_params = {
            key: value for key, value in params.items() if key != "formula_alpha"
        }
        return ResidualBoostingRegressor(
            numeric_features=tuple(numeric),
            categorical_features=tuple(categorical),
            formula_alpha=params["formula_alpha"],
            booster_params=booster_params,
        )
    return make_regressor(name, features, params)


def tune_top_models(
    X: pd.DataFrame,
    y: pd.Series,
    features: list[str],
    cv: KFold,
    initial_scores: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    candidates = initial_scores.sort_values("cv_rmse")["model"].tolist()
    tuneable = [
        name for name in candidates if name not in {"Mean baseline", "Linear Regression"}
    ][:3]
    if len(tuneable) < 3:
        remaining = [
            name
            for name in initial_scores["model"]
            if name not in tuneable and name not in {"Mean baseline", "Linear Regression"}
        ]
        tuneable.extend(remaining[: 3 - len(tuneable)])

    budgets = [34, 33, 33][: len(tuneable)]
    if tuneable:
        budgets[-1] += 100 - sum(budgets)
    print(f"Optuna tuning (100 total trials): {dict(zip(tuneable, budgets))}")

    tuned_models: dict[str, Any] = {}
    tuned_rows: list[dict[str, Any]] = []
    for name, trial_budget in zip(tuneable, budgets):
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=42),
        )

        def objective(trial: optuna.Trial) -> float:
            params = suggest_params(trial, name)
            model = make_tuned_model(name, params, features)
            return cv_rmse(model, X[features], y, cv)

        study.optimize(objective, n_trials=trial_budget, show_progress_bar=False)
        best_params = study.best_params
        tuned_name = f"{name} (tuned)"
        tuned_model = make_tuned_model(name, best_params, features)
        tuned_models[tuned_name] = tuned_model
        tuned_rows.append(
            {
                "model": tuned_name,
                "cv_rmse": float(study.best_value),
                "stage": "optuna",
            }
        )
        print(
            f"{tuned_name}: best 5-fold CV RMSE={study.best_value:.4f}; "
            f"params={best_params}"
        )
    return tuned_models, pd.DataFrame(tuned_rows)


def make_stack(estimators: dict[str, Any]) -> StackingRegressor:
    return StackingRegressor(
        estimators=[(f"model_{index}", clone(estimator)) for index, estimator in enumerate(estimators.values())],
        final_estimator=Ridge(alpha=10.0),
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=1,
        passthrough=False,
    )


def run_training() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {DATA_PATH}")

    raw = pd.read_csv(DATA_PATH)
    if TARGET not in raw.columns:
        raise ValueError(f"Target column {TARGET!r} not found in CSV header.")
    if ID_COLUMN not in raw.columns:
        raise ValueError(f"Trip ID column {ID_COLUMN!r} not found in CSV header.")

    output = DATA_PATH.parent
    write_eda_report(raw, output / "eda_report.txt")

    original_shape = raw.shape
    duplicate_ids = int(raw[ID_COLUMN].duplicated().sum())
    duplicate_rows = int(raw.duplicated().sum())
    data = raw.drop_duplicates(subset=[ID_COLUMN], keep="first").copy()
    conflicting_duplicate_ids = int(
        raw.loc[raw[ID_COLUMN].duplicated(keep=False)]
        .groupby(ID_COLUMN, dropna=False)
        .apply(lambda group: len(group.drop_duplicates()) > 1, include_groups=False)
        .sum()
    )
    data, converted_durations = correct_duration_units(data)
    data, converted_distances = correct_distance_units(data)
    data = clean_categories(data)
    target, converted_fares = correct_fare_units(data[TARGET])
    if target.isna().any():
        raise ValueError("Target contains missing or non-numeric fare_aed values.")
    data[TARGET] = target
    print(
        f"\nCleaning: shape {original_shape} -> {data.shape}; "
        f"removed {duplicate_ids} duplicate trip IDs ({duplicate_rows} exact rows); "
        f"conflicting duplicate IDs={conflicting_duplicate_ids}; "
        f"converted {converted_durations} durations from seconds to minutes, "
        f"{converted_distances} distances from meters to kilometers, and "
        f"{converted_fares} fares from cents to AED."
    )
    print(
        f"Fare rows retained: {len(data)}; negative fares retained: "
        f"{int(data[TARGET].lt(0).sum())}."
    )

    raw_features = data.drop(columns=[TARGET, ID_COLUMN])
    y = data[TARGET].reset_index(drop=True)
    raw_features = raw_features.reset_index(drop=True)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        raw_features, y, test_size=0.2, random_state=42
    )
    X_train = make_features(X_train_raw).reset_index(drop=True)
    X_test = make_features(X_test_raw).reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    print(
        f"Split: training={len(X_train)}, held-out test={len(X_test)} "
        "(test is not used for feature selection, tuning, or model choice)."
    )

    selected_features, feature_table = select_features(X_train, y_train, cv)
    feature_table.to_csv(output / "feature_selection.csv", index=False)
    print(f"Selected features ({len(selected_features)}): {selected_features}")

    initial_models, initial_table = score_models(
        X_train, y_train, selected_features, cv
    )
    tuned_models, tuned_table = tune_top_models(
        X_train, y_train, selected_features, cv, initial_table
    )

    all_models = {**initial_models, **tuned_models}
    tuneable_top = sorted(
        tuned_models,
        key=lambda model_name: tuned_table.loc[
            tuned_table["model"].eq(model_name), "cv_rmse"
        ].iloc[0],
    )[:3]
    stack_base_models = {name: tuned_models[name] for name in tuneable_top}
    stack = make_stack(stack_base_models)
    stack_score = cv_rmse(stack, X_train[selected_features], y_train, cv)
    stack_name = "Stacking (tuned top 3)"
    all_models[stack_name] = stack
    stack_table = pd.DataFrame(
        [{"model": stack_name, "cv_rmse": stack_score, "stage": "stacking"}]
    )
    print(f"{stack_name}: 5-fold CV RMSE={stack_score:.4f}")

    comparison = pd.concat(
        [initial_table, tuned_table, stack_table], ignore_index=True
    ).sort_values("cv_rmse")
    comparison.to_csv(output / "cv_comparison.csv", index=False)
    print("\nCV comparison (lower is better):")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    winning_name = str(comparison.iloc[0]["model"])
    final_estimator = all_models[winning_name]
    final_model = Pipeline(
        [
            ("features", TaxiFeatureBuilder(tuple(selected_features))),
            ("regressor", final_estimator),
        ]
    )
    final_model.fit(X_train_raw, y_train)

    predictions = final_model.predict(X_test_raw)
    residuals = y_test.to_numpy() - predictions
    test_metrics = {
        "selected_model": winning_name,
        "test_rows": int(len(y_test)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
    }
    (output / "final_test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2) + "\n", encoding="utf-8"
    )
    print("\nFinal held-out test metrics (evaluated once):")
    print(json.dumps(test_metrics, indent=2))

    prediction_frame = pd.DataFrame(
        {
            "actual_fare_aed": y_test.to_numpy(),
            "predicted_fare_aed": predictions,
            "residual_aed": residuals,
            "absolute_error_aed": np.abs(residuals),
        }
    )
    prediction_frame.to_csv(output / "test_predictions.csv", index=False)
    worst_indices = np.argsort(np.abs(residuals))[-20:][::-1]
    worst = prediction_frame.iloc[worst_indices].copy()
    worst.insert(0, ID_COLUMN, data.iloc[X_test_raw.index][ID_COLUMN].to_numpy()[worst_indices])
    test_inputs = X_test_raw.iloc[worst_indices].reset_index(drop=True)
    for column in reversed(test_inputs.columns.tolist()):
        worst.insert(1, column, test_inputs[column].to_numpy())
    worst.to_csv(output / "worst_predictions.csv", index=False)
    print("\n20 worst test predictions:")
    print(worst.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(y_test, predictions, alpha=0.55, s=18)
    bounds = [
        min(float(y_test.min()), float(np.min(predictions))),
        max(float(y_test.max()), float(np.max(predictions))),
    ]
    ax.plot(bounds, bounds, color="red", linestyle="--", label="Ideal")
    ax.set(xlabel="Actual fare (AED)", ylabel="Predicted fare (AED)")
    ax.set_title(f"Predicted vs. actual: {winning_name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "predicted_vs_actual.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(predictions, residuals, alpha=0.55, s=18)
    ax.axhline(0, color="red", linestyle="--")
    ax.set(
        xlabel="Predicted fare (AED)",
        ylabel="Residual (actual - predicted, AED)",
        title="Test residuals vs. predicted fare",
    )
    fig.tight_layout()
    fig.savefig(output / "residuals.png", dpi=150)
    plt.close(fig)

    joblib.dump(final_model, output / "model.joblib")
    print(f"\nSaved model: {output / 'model.joblib'}")
    print(f"Saved plots: {output / 'predicted_vs_actual.png'}, {output / 'residuals.png'}")


def main() -> None:
    if __name__ == "__main__":
        sys.modules["train"] = sys.modules["__main__"]
    run_training()


if __name__ == "__main__":
    main()
