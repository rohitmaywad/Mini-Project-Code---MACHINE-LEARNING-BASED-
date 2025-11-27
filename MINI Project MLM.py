"""
Machine Learning–Based Groundwater and Water Quality Forecasting System
for Karnataka Districts (2013–2021)

Method:
    - Random Forest Regression (one model per parameter)

Parameters Forecasted:
    - pH
    - Electrical Conductivity (EC)
    - Chloride
    - Nitrate
    - Fluoride
    - Groundwater Level (GWL)

Main Capabilities:
    - Data loading and preprocessing
    - Outlier handling using winsorization
    - Feature engineering (lags, rolling means, EWM, trend, interactions)
    - Model training with time-series cross-validation and hyperparameter tuning
    - Forecast generation for a user-selected district and year (2022–2029)
    - BIS IS 10500:2012 compliance checking
    - Plotting historical vs forecast trends and compliance charts
"""

import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fuzzywuzzy import process
from scipy.stats.mstats import winsorize
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

warnings.filterwarnings("ignore")


# =============================================================================
# CONFIGURATION
# =============================================================================


class Config:
    """
    Configuration class containing file paths, target parameters,
    BIS standards, time periods, and model settings.
    """

    # Input / output paths
    DATA_FILE = "karnataka_district_level_2013_2021_cleaned.csv"
    MODEL_DIR = "models"
    OUTPUT_DIR = "outputs"

    # Target variables to be modeled
    TARGETS = ["pH", "EC", "Chloride", "Nitrate", "Fluoride", "GWL"]

    # BIS IS 10500:2012 limits (used for compliance checks)
    BIS_LIMITS = {
        "pH": {"min": 6.5, "max": 8.5},
        "EC": {"max": 750},           # µS/cm (commonly used reference)
        "Chloride": {"max": 250},     # mg/L
        "Nitrate": {"max": 45},       # mg/L
        "Fluoride": {"max": 1.0},     # mg/L
        "GWL": None,                  # No direct BIS limit (m bgl)
    }

    # Time ranges (these are used for training/validation logic)
    TRAIN_START = 2013
    TRAIN_END = 2018
    VAL_START = 2019
    VAL_END = 2020
    TEST_YEAR = 2021  # kept for reference, not used explicitly in this script

    # Forecast horizon
    FORECAST_START = 2022
    FORECAST_END = 2029

    # Hyperparameter search grid for Random Forest
    PARAM_GRID = {
        "n_estimators": [100, 250, 500],
        "max_depth": [6, 12, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 5],
        "max_features": ["sqrt", "log2", None],
    }

    # RandomizedSearchCV settings
    N_ITER = 15          # Number of random combinations to try
    CV_SPLITS = 5        # Number of time-series splits


# =============================================================================
# DATA PREPROCESSING AND FEATURE ENGINEERING
# =============================================================================


def load_and_preprocess_data(file_path: str) -> pd.DataFrame:
    """
    Load the cleaned Karnataka groundwater dataset and perform:
        - Missing value imputation
        - Outlier handling (winsorization)
        - Feature engineering (temporal and interaction features)

    Parameters
    ----------
    file_path : str
        Path to the CSV file containing the district-wise dataset.

    Returns
    -------
    df : pandas.DataFrame
        Preprocessed dataframe ready for model training.
    """

    print("\n" + "=" * 80)
    print("LOADING DATA")
    print("=" * 80)

    df = pd.read_csv(file_path)
    df = df.sort_values(["District", "Year"]).reset_index(drop=True)

    print(f"Records loaded        : {len(df)}")
    print(f"Number of districts   : {df['District'].nunique()}")
    print(f"Years available       : {sorted(df['Year'].unique())}")

    print("\n" + "-" * 80)
    print("MISSING VALUE HANDLING")
    print("-" * 80)

    # Impute missing values parameter-wise using district median, then global median
    for col in Config.TARGETS + ["Rainfall"]:
        if col in df.columns:
            missing_before = df[col].isna().sum()
            if missing_before > 0:
                df[col] = df.groupby("District")[col].transform(
                    lambda x: x.fillna(x.median())
                )
                df[col].fillna(df[col].median(), inplace=True)
                missing_after = df[col].isna().sum()
                print(
                    f"{col:<10s}: {missing_before} missing → {missing_after} after imputation"
                )

    print("\n" + "-" * 80)
    print("OUTLIER HANDLING (WINSORIZATION)")
    print("-" * 80)

    # Winsorize each target parameter (cap at 1st and 99th percentile)
    for col in Config.TARGETS:
        if col in df.columns:
            original_mean = df[col].mean()
            df[col] = winsorize(df[col], limits=[0.01, 0.01])
            new_mean = df[col].mean()
            print(
                f"{col:<10s}: mean before = {original_mean:7.2f}, after = {new_mean:7.2f}"
            )

    print("\n" + "-" * 80)
    print("CREATING TEMPORAL AND INTERACTION FEATURES")
    print("-" * 80)

    # Year-based features
    df["Year_Since_2013"] = df["Year"] - 2013
    df["Year_Normalized"] = (df["Year"] - 2013) / (2021 - 2013)

    initial_cols = df.columns.tolist()

    # Create lag, rolling, EWM, trend, and year-on-year change features for each target
    for var in Config.TARGETS:
        if var not in df.columns:
            continue

        # Lag features (previous 1, 2, 3 years)
        for lag in [1, 2, 3]:
            df[f"{var}_Lag{lag}"] = df.groupby("District")[var].shift(lag)

        # Rolling mean over 3 and 5 years
        df[f"{var}_RollingMean3"] = df.groupby("District")[var].transform(
            lambda x: x.rolling(window=3, min_periods=1).mean()
        )
        df[f"{var}_RollingMean5"] = df.groupby("District")[var].transform(
            lambda x: x.rolling(window=5, min_periods=1).mean()
        )

        # Exponential weighted moving average (EWM)
        df[f"{var}_EWM3"] = df.groupby("District")[var].transform(
            lambda x: x.ewm(span=3, adjust=False).mean()
        )

        # Trend over last 3 years (slope of linear fit)
        def trend_last_3(values):
            if len(values) == 3:
                x_axis = np.arange(3)
                slope = np.polyfit(x_axis, values, 1)[0]
                return slope
            return 0

        df[f"{var}_Trend3"] = df.groupby("District")[var].transform(
            lambda x: x.rolling(3).apply(trend_last_3, raw=False)
        )

        # Year-over-year change
        df[f"{var}_YoY_Change"] = df.groupby("District")[var].diff()

    # Interaction and composite features
    if "EC_Lag1" in df.columns and "Chloride_Lag1" in df.columns:
        df["EC_Chloride_Interaction"] = df["EC_Lag1"] * df["Chloride_Lag1"]

    if "Nitrate_Lag1" in df.columns and "Chloride_Lag1" in df.columns:
        df["Nitrate_Chloride_Ratio"] = df["Nitrate_Lag1"] / (df["Chloride_Lag1"] + 1)

    if "EC_Lag1" in df.columns and "Rainfall" in df.columns:
        df["EC_per_Rainfall"] = df["EC_Lag1"] / (df["Rainfall"] + 100)

    if "EC_Lag1" in df.columns and "Chloride_Lag1" in df.columns:
        df["Salinity_Index"] = (df["EC_Lag1"] / 750) + (df["Chloride_Lag1"] / 250)

    # Rainfall temporal features
    if "Rainfall" in df.columns:
        df["Rainfall_Lag1"] = df.groupby("District")["Rainfall"].shift(1)
        df["Rainfall_RollingMean3"] = df.groupby("District")["Rainfall"].transform(
            lambda x: x.rolling(window=3, min_periods=1).mean()
        )

    new_cols = df.columns.tolist()
    created_features = [c for c in new_cols if c not in initial_cols]

    print(f"Number of new features created: {len(created_features)}")
    print(f"Total number of columns       : {len(df.columns)}")

    return df


# =============================================================================
# MODEL TRAINING CLASS
# =============================================================================


class WaterQualityForecaster:
    """
    Class that encapsulates feature selection, model training,
    saving/loading models, and performance tracking.
    """

    def __init__(self, data: pd.DataFrame, config: Config):
        self.data = data
        self.config = config
        self.models = {}        # Stores trained models by target name
        self.feature_cols = {}  # Stores selected feature names per target
        self.metrics = {}       # Stores training and validation metrics

    def get_features_for_target(self, target: str):
        """
        Construct a feature list for a given target parameter.

        Includes:
            - Year-based features
            - Rainfall features
            - Target lags, rolling means, EWM, trend, and YoY change
            - First lag of other parameters (cross-parameter information)
            - Interaction and composite features
        """

        base_features = [
            "Year",
            "Year_Since_2013",
            "Year_Normalized",
            "Rainfall",
            "Rainfall_Lag1",
            "Rainfall_RollingMean3",
        ]

        # Target-specific temporal features
        target_features = [
            f"{target}_Lag1",
            f"{target}_Lag2",
            f"{target}_Lag3",
            f"{target}_RollingMean3",
            f"{target}_RollingMean5",
            f"{target}_EWM3",
            f"{target}_Trend3",
            f"{target}_YoY_Change",
        ]

        # Cross-parameter lag features (Lag1 of other targets)
        cross_features = []
        for other in self.config.TARGETS:
            if other != target:
                cross_features.append(f"{other}_Lag1")

        interaction_features = [
            "EC_Chloride_Interaction",
            "Nitrate_Chloride_Ratio",
            "EC_per_Rainfall",
            "Salinity_Index",
        ]

        all_features = base_features + target_features + cross_features + interaction_features

        # Keep only those features that are present in the dataset
        available = [f for f in all_features if f in self.data.columns]

        return available

    def train_model(self, target: str) -> bool:
        """
        Train a Random Forest regression model for a given target parameter.

        Steps:
            - Select features
            - Subset training data based on year
            - Apply time-series aware train/validation split
            - Perform hyperparameter tuning using RandomizedSearchCV
            - Evaluate model using MAE, RMSE, and R²
            - Save model and feature list

        Returns
        -------
        success : bool
            True if training succeeded, False otherwise (e.g., insufficient data).
        """

        print("\n" + "=" * 80)
        print(f"TRAINING MODEL FOR TARGET: {target}")
        print("=" * 80)

        features = self.get_features_for_target(target)
        self.feature_cols[target] = features

        print(f"Number of features used: {len(features)}")
        print(f"Feature sample         : {features[:10]}{' ...' if len(features) > 10 else ''}")

        # Use data up to validation end year for model fitting and validation
        train_data = self.data[
            (self.data["Year"] >= self.config.TRAIN_START)
            & (self.data["Year"] <= self.config.VAL_END)
        ].dropna(subset=features + [target])

        if len(train_data) < 20:
            print(f"Insufficient samples ({len(train_data)}) for target '{target}'. Skipping.")
            return False

        # Split into train and validation subsets based on year
        train_subset = train_data[train_data["Year"] <= self.config.TRAIN_END]
        val_subset = train_data[train_data["Year"] > self.config.TRAIN_END]

        X_train = train_subset[features]
        y_train = train_subset[target]
        X_val = val_subset[features]
        y_val = val_subset[target]

        print(f"Training samples   : {len(X_train)}")
        print(f"Validation samples : {len(X_val)}")

        # Time-series cross-validation (not random shuffling)
        tscv = TimeSeriesSplit(n_splits=self.config.CV_SPLITS)

        # Randomized hyperparameter search over the defined grid
        search = RandomizedSearchCV(
            estimator=RandomForestRegressor(random_state=42, n_jobs=-1),
            param_distributions=self.config.PARAM_GRID,
            n_iter=self.config.N_ITER,
            cv=tscv,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
            random_state=42,
            verbose=0,
        )

        print("Performing hyperparameter tuning (RandomizedSearchCV)...")
        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        print(f"Best hyperparameters for {target}: {search.best_params_}")

        # Evaluate performance
        y_train_pred = best_model.predict(X_train)
        y_val_pred = best_model.predict(X_val)

        train_metrics = {
            "MAE": mean_absolute_error(y_train, y_train_pred),
            "RMSE": np.sqrt(mean_squared_error(y_train, y_train_pred)),
            "R²": r2_score(y_train, y_train_pred),
        }

        val_metrics = {
            "MAE": mean_absolute_error(y_val, y_val_pred),
            "RMSE": np.sqrt(mean_squared_error(y_val, y_val_pred)),
            "R²": r2_score(y_val, y_val_pred),
        }

        self.metrics[target] = {"train": train_metrics, "val": val_metrics}

        print("\nMetric              Train         Validation")
        print("--------------------------------------------")
        print(f"MAE          : {train_metrics['MAE']:10.3f}   {val_metrics['MAE']:10.3f}")
        print(f"RMSE         : {train_metrics['RMSE']:10.3f}   {val_metrics['RMSE']:10.3f}")
        print(f"R²           : {train_metrics['R²']:10.3f}   {val_metrics['R²']:10.3f}")

        # Display top features
        feature_importance = pd.DataFrame(
            {"feature": features, "importance": best_model.feature_importances_}
        ).sort_values("importance", ascending=False)

        print("\nTop 5 features by importance:")
        print(feature_importance.head(5).to_string(index=False))

        # Store trained model
        self.models[target] = best_model

        return True

    def train_all(self):
        """
        Train Random Forest models for all target parameters and save them to disk.
        """

        print("\n" + "=" * 80)
        print("TRAINING MODELS FOR ALL TARGET PARAMETERS")
        print("=" * 80)

        os.makedirs(self.config.MODEL_DIR, exist_ok=True)

        for target in self.config.TARGETS:
            success = self.train_model(target)
            if success:
                model_path = os.path.join(self.config.MODEL_DIR, f"{target}_model.joblib")
                joblib.dump(self.models[target], model_path)

        # Save feature column mappings
        feature_cols_path = os.path.join(self.config.MODEL_DIR, "feature_cols.joblib")
        joblib.dump(self.feature_cols, feature_cols_path)

        print("\nAll available models trained and saved.")

        return self.models, self.feature_cols

    def load_models(self):
        """
        Load previously trained models and feature column definitions from disk.
        """

        print("\nLoading existing models from disk...")

        loaded_count = 0
        for target in self.config.TARGETS:
            model_path = os.path.join(self.config.MODEL_DIR, f"{target}_model.joblib")
            if os.path.exists(model_path):
                self.models[target] = joblib.load(model_path)
                loaded_count += 1

        feature_cols_path = os.path.join(self.config.MODEL_DIR, "feature_cols.joblib")
        if os.path.exists(feature_cols_path):
            self.feature_cols = joblib.load(feature_cols_path)

        print(f"Models loaded: {loaded_count}")
        return self.models, self.feature_cols


# =============================================================================
# FORECASTING FUNCTION
# =============================================================================


def predict_future_year(
    forecaster: WaterQualityForecaster,
    data: pd.DataFrame,
    district: str,
    year: int,
) -> dict:
    """
    Predict groundwater parameters for a given district and forecast year.

    Approach:
        - Use latest observed data for that district as a base
        - Construct required feature vector for the forecast year
        - Apply trained models for each parameter

    Parameters
    ----------
    forecaster : WaterQualityForecaster
        Trained forecaster instance containing models and feature lists.
    data : pandas.DataFrame
        Preprocessed dataset.
    district : str
        Name of district to forecast.
    year : int
        Forecast year (e.g., 2022–2029).

    Returns
    -------
    predictions : dict
        Dictionary of {parameter: predicted_value}.
    """

    district_data = (
        data[data["District"] == district].sort_values("Year").reset_index(drop=True)
    )

    if len(district_data) == 0:
        raise ValueError(f"No data available for district: {district}")

    # Latest available row (most recent historical record)
    latest_row = district_data.iloc[-1].copy()

    predictions = {}

    for target in Config.TARGETS:
        if target not in forecaster.models:
            print(f"No trained model found for {target}. Skipping.")
            continue

        features = forecaster.feature_cols.get(target, [])
        if not features:
            continue

        # Build feature dictionary for this specific target and year
        X_pred = {}

        # Time features
        X_pred["Year"] = year
        X_pred["Year_Since_2013"] = year - 2013
        X_pred["Year_Normalized"] = (year - 2013) / (2021 - 2013)

        # Rainfall features based on recent history
        if "Rainfall" in data.columns:
            X_pred["Rainfall"] = district_data["Rainfall"].tail(5).mean()
        if "Rainfall_Lag1" in features and "Rainfall" in data.columns:
            X_pred["Rainfall_Lag1"] = district_data["Rainfall"].iloc[-1]
        if "Rainfall_RollingMean3" in features and "Rainfall" in data.columns:
            X_pred["Rainfall_RollingMean3"] = district_data["Rainfall"].tail(3).mean()

        # Target-specific lags (using last observed values)
        for lag in [1, 2, 3]:
            feat_name = f"{target}_Lag{lag}"
            if feat_name in features and target in district_data.columns:
                if len(district_data) >= lag:
                    X_pred[feat_name] = district_data[target].iloc[-lag]
                else:
                    X_pred[feat_name] = district_data[target].iloc[-1]

        # Rolling mean features
        if f"{target}_RollingMean3" in features and target in district_data.columns:
            X_pred[f"{target}_RollingMean3"] = district_data[target].tail(3).mean()
        if f"{target}_RollingMean5" in features and target in district_data.columns:
            X_pred[f"{target}_RollingMean5"] = district_data[target].tail(5).mean()
        if f"{target}_EWM3" in features and target in district_data.columns:
            X_pred[f"{target}_EWM3"] = (
                district_data[target].ewm(span=3, adjust=False).mean().iloc[-1]
            )

        # Trend over last 3 years
        if f"{target}_Trend3" in features and target in district_data.columns:
            recent_vals = district_data[target].tail(3).values
            if len(recent_vals) == 3:
                X_pred[f"{target}_Trend3"] = np.polyfit(
                    np.arange(3), recent_vals, 1
                )[0]
            else:
                X_pred[f"{target}_Trend3"] = 0.0

        # Year-on-year change
        if f"{target}_YoY_Change" in features and target in district_data.columns:
            if len(district_data) >= 2:
                X_pred[f"{target}_YoY_Change"] = (
                    district_data[target].iloc[-1] - district_data[target].iloc[-2]
                )
            else:
                X_pred[f"{target}_YoY_Change"] = 0.0

        # Cross-parameter lags
        for other in Config.TARGETS:
            if other != target and other in district_data.columns:
                feat_name = f"{other}_Lag1"
                if feat_name in features:
                    X_pred[feat_name] = district_data[other].iloc[-1]

        # Interaction features
        if "EC_Chloride_Interaction" in features:
            if "EC" in latest_row and "Chloride" in latest_row:
                X_pred["EC_Chloride_Interaction"] = (
                    latest_row["EC"] * latest_row["Chloride"]
                )
        if "Nitrate_Chloride_Ratio" in features:
            if "Nitrate" in latest_row and "Chloride" in latest_row:
                X_pred["Nitrate_Chloride_Ratio"] = latest_row["Nitrate"] / (
                    latest_row["Chloride"] + 1
                )
        if "EC_per_Rainfall" in features and "Rainfall" in X_pred:
            if "EC" in latest_row:
                X_pred["EC_per_Rainfall"] = latest_row["EC"] / (X_pred["Rainfall"] + 100)
        if "Salinity_Index" in features:
            if "EC" in latest_row and "Chloride" in latest_row:
                X_pred["Salinity_Index"] = (latest_row["EC"] / 750) + (
                    latest_row["Chloride"] / 250
                )

        # Convert to DataFrame in correct feature order
        X_pred_df = pd.DataFrame([X_pred])[features]

        # Perform prediction
        model = forecaster.models[target]
        pred_value = model.predict(X_pred_df)[0]
        predictions[target] = float(pred_value)

    return predictions


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================


def plot_forecast(data: pd.DataFrame, district: str, year: int, predictions: dict):
    """
    Plot historical time series and forecasted value for each parameter
    for a given district and forecast year.

    Saves a PNG file in OUTPUT_DIR.
    """

    district_data = data[data["District"] == district].sort_values("Year")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    fig.suptitle(
        f"Groundwater Quality and Level Forecast — {district} ({year})",
        fontsize=16,
        fontweight="bold",
    )

    for idx, target in enumerate(Config.TARGETS):
        ax = axes[idx]

        if target not in district_data.columns or target not in predictions:
            ax.set_visible(False)
            continue

        # Historical time series
        ax.plot(
            district_data["Year"],
            district_data[target],
            marker="o",
            linewidth=2,
            label="Historical",
        )

        # Forecast point
        ax.plot(
            year,
            predictions[target],
            marker="*",
            markersize=18,
            color="red",
            label=f"Forecast {year}",
        )

        # BIS limits (if any)
        if target in Config.BIS_LIMITS and Config.BIS_LIMITS[target]:
            limits = Config.BIS_LIMITS[target]
            if "min" in limits and "max" in limits:
                ax.axhspan(limits["min"], limits["max"], alpha=0.15, color="green")
                ax.axhline(limits["min"], color="green", linestyle="--", linewidth=1.2)
                ax.axhline(limits["max"], color="green", linestyle="--", linewidth=1.2)
            elif "max" in limits:
                ax.axhline(
                    limits["max"],
                    color="green",
                    linestyle="--",
                    linewidth=1.2,
                    label=f"BIS Limit ({limits['max']})",
                )

        ax.set_xlabel("Year")
        ax.set_ylabel(target)
        ax.set_title(target, fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Invert y-axis for groundwater level (depth below ground level)
        if target == "GWL":
            ax.invert_yaxis()

    plt.tight_layout()

    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(Config.OUTPUT_DIR, f"{district}_{year}_forecast.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved forecast plot : {out_path}")

    plt.close()


def plot_compliance(district: str, year: int, predictions: dict):
    """
    Create a bar chart summarizing BIS compliance for pH, EC, Chloride,
    Nitrate, and Fluoride for a given district and forecast year.
    """

    params = []
    values = []
    limits = []
    colors = []
    labels = []

    for target in ["pH", "EC", "Chloride", "Nitrate", "Fluoride"]:
        if target not in predictions:
            continue

        val = predictions[target]
        params.append(target)
        values.append(val)

        if target in Config.BIS_LIMITS and Config.BIS_LIMITS[target]:
            limit_info = Config.BIS_LIMITS[target]

            if target == "pH":
                if limit_info["min"] <= val <= limit_info["max"]:
                    colors.append("green")
                    labels.append("ACCEPTABLE")
                else:
                    colors.append("red")
                    labels.append("NOT COMPLIANT")
                limits.append(limit_info["max"])
            else:
                if val <= limit_info["max"]:
                    colors.append("green")
                    labels.append("ACCEPTABLE")
                else:
                    colors.append("red")
                    labels.append("EXCEEDS LIMIT")
                limits.append(limit_info["max"])

    if not params:
        print("No BIS parameters to plot.")
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle(
        f"BIS IS 10500:2012 Compliance — {district} ({year})",
        fontsize=14,
        fontweight="bold",
    )

    bars = ax.bar(params, values, color=colors, edgecolor="black", linewidth=1.2)

    # Plot limit lines
    for i, (param, limit) in enumerate(zip(params, limits)):
        ax.hlines(
            limit,
            i - 0.4,
            i + 0.4,
            colors="orange",
            linestyles="--",
            linewidth=2.0,
            label="BIS Threshold" if i == 0 else "",
        )

    # Add labels to bars
    for bar, val, label in zip(bars, values, labels):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{val:.2f}\n{label}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_ylabel("Value")
    ax.set_xlabel("Parameter")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right")

    plt.tight_layout()
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(Config.OUTPUT_DIR, f"{district}_{year}_compliance.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved compliance plot: {out_path}")

    plt.close()


# =============================================================================
# TEXT REPORTING
# =============================================================================


def generate_report(district: str, year: int, predictions: dict):
    """
    Print a textual summary of forecasted parameter values and
    BIS compliance for a given district and year.
    """

    print("\n" + "=" * 80)
    print(f"FORECAST REPORT: {district} ({year})")
    print("=" * 80)

    units = {
        "pH": "",
        "EC": "µS/cm",
        "Chloride": "mg/L",
        "Nitrate": "mg/L",
        "Fluoride": "mg/L",
        "GWL": "m bgl",
    }

    print("\nPredicted values:")
    print("-" * 80)
    for target in Config.TARGETS:
        if target in predictions:
            val = predictions[target]
            print(f"{target:10s} : {val:10.2f} {units[target]}")

    print("\nBIS IS 10500:2012 Compliance:")
    print("-" * 80)

    for target in ["pH", "EC", "Chloride", "Nitrate", "Fluoride"]:
        if target not in predictions:
            continue
        if target not in Config.BIS_LIMITS or Config.BIS_LIMITS[target] is None:
            continue

        limit = Config.BIS_LIMITS[target]
        val = predictions[target]

        if target == "pH":
            if limit["min"] <= val <= limit["max"]:
                print(f"✓ {target}: {val:.2f} — ACCEPTABLE")
            else:
                print(
                    f"✗ {target}: {val:.2f} — OUTSIDE RANGE ({limit['min']}–{limit['max']})"
                )
                print("  → Suggested action: Investigate source, consider pH correction.")
        else:
            if val <= limit["max"]:
                print(f"✓ {target}: {val:.2f} {units[target]} — ACCEPTABLE")
            else:
                print(
                    f"✗ {target}: {val:.2f} {units[target]} — EXCEEDS LIMIT (> {limit['max']})"
                )
                if target == "EC":
                    print("  → Suggested action: Salinity management, treatment options.")
                elif target == "Chloride":
                    print("  → Suggested action: Monitor for salinization or intrusion.")
                elif target == "Nitrate":
                    print("  → Suggested action: Control fertilizer use, manage runoff.")
                elif target == "Fluoride":
                    print("  → Suggested action: Defluoridation, alternative sources.")

    if "GWL" in predictions:
        print(f"\nGroundwater Level: {predictions['GWL']:.2f} m bgl")

    print("\n" + "=" * 80)


# =============================================================================
# MAIN FUNCTION
# =============================================================================


def main():
    """
    Main execution function.

    Workflow:
        - Load and preprocess data
        - Train new models or load existing ones
        - Enter interactive loop for district and year selection
        - Generate forecasts, text report, and plots
    """

    print("\n" + "=" * 80)
    print("GROUNDWATER AND WATER QUALITY FORECASTING SYSTEM")
    print("Karnataka District-Level Forecasts (2022–2029)")
    print("=" * 80)

    # Load and preprocess dataset
    data = load_and_preprocess_data(Config.DATA_FILE)

    # Initialize forecasting class
    forecaster = WaterQualityForecaster(data, Config)

    print("\n" + "=" * 80)
    print("MODEL TRAINING / LOADING")
    print("=" * 80)

    choice = input("\nTrain new models? (y/n): ").strip().lower()

    if choice == "y":
        forecaster.train_all()
    else:
        forecaster.load_models()

    # Interactive forecasting loop
    while True:
        print("\n" + "=" * 80)
        print("FORECAST GENERATION")
        print("=" * 80)

        # Display list of available districts
        districts = sorted(data["District"].unique())
        print(f"\nAvailable districts ({len(districts)}):")
        for i, d in enumerate(districts, 1):
            print(f"  {i:2d}. {d}")

        # Get forecast year from user
        try:
            year_input = input(
                f"\nEnter forecast year ({Config.FORECAST_START}-{Config.FORECAST_END}): "
            ).strip()
            year = int(year_input)
            if not (Config.FORECAST_START <= year <= Config.FORECAST_END):
                print(
                    f"Year must be between {Config.FORECAST_START} and {Config.FORECAST_END}."
                )
                continue
        except ValueError:
            print("Invalid year. Please enter a numeric year.")
            continue

        # Get district from user (with fuzzy matching)
        district_input = input("\nEnter district name: ").strip()
        match = process.extractOne(district_input, districts)

        if match is None or match[1] < 80:
            print(f"District '{district_input}' not found with sufficient confidence.")
            print("Please check spelling or try again.")
            continue

        district = match[0]
        print(f"Selected district: {district}")

        print("\nGenerating forecast...")
        try:
            preds = predict_future_year(forecaster, data, district, year)
            generate_report(district, year, preds)
            print("\nGenerating plots...")
            plot_forecast(data, district, year, preds)
            plot_compliance(district, year, preds)
            print("\nForecast and plots generated successfully.")
        except Exception as e:
            print(f"An error occurred during forecasting: {e}")

        cont = input("\nDo you want to generate another forecast? (y/n): ").strip().lower()
        if cont != "y":
            break

    print("\n" + "=" * 80)
    print("Exiting Groundwater and Water Quality Forecasting System.")
    print("=" * 80)


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()
