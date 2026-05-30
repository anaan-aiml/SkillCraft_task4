"""
Traffic Accident Analytics and Machine Learning Project

This script builds a portfolio-ready analysis from the US Accidents CSV:
cleaning, EDA, visualizations, Folium hotspot maps, statistical summaries,
severity prediction models, feature importance, and a Markdown report.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(__file__).resolve().parent / ".cache"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    import folium
    from folium.plugins import HeatMap, MarkerCluster
except ImportError:  # pragma: no cover - handled at runtime for clearer setup messages
    folium = None
    HeatMap = None
    MarkerCluster = None

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="Set2")


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "accidents.csv"
CHARTS_DIR = PROJECT_DIR / "charts"
MAPS_DIR = PROJECT_DIR / "maps"
MODELS_DIR = PROJECT_DIR / "models"
REPORTS_DIR = PROJECT_DIR / "reports"

USE_COLUMNS = [
    "ID",
    "Source",
    "Severity",
    "Start_Time",
    "End_Time",
    "Start_Lat",
    "Start_Lng",
    "Distance(mi)",
    "Street",
    "City",
    "County",
    "State",
    "Timezone",
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Direction",
    "Wind_Speed(mph)",
    "Precipitation(in)",
    "Weather_Condition",
    "Amenity",
    "Bump",
    "Crossing",
    "Give_Way",
    "Junction",
    "No_Exit",
    "Railway",
    "Roundabout",
    "Station",
    "Stop",
    "Traffic_Calming",
    "Traffic_Signal",
    "Sunrise_Sunset",
    "Civil_Twilight",
]

NUMERIC_FEATURES = [
    "Distance(mi)",
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Precipitation(in)",
    "hour",
    "day_of_week",
    "month",
    "accident_duration_min",
]

CATEGORICAL_FEATURES = [
    "Source",
    "State",
    "Weather_Category",
    "Wind_Direction",
    "Sunrise_Sunset",
    "Civil_Twilight",
    "Season",
    "Time_of_Day",
]

BOOLEAN_FEATURES = [
    "Amenity",
    "Bump",
    "Crossing",
    "Give_Way",
    "Junction",
    "No_Exit",
    "Railway",
    "Roundabout",
    "Station",
    "Stop",
    "Traffic_Calming",
    "Traffic_Signal",
]


def ensure_dirs() -> None:
    for directory in [CHARTS_DIR, MAPS_DIR, MODELS_DIR, REPORTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def save_fig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / name, dpi=180, bbox_inches="tight")
    plt.close()


def load_dataset(path: Path, sample_size: int | None, random_state: int) -> pd.DataFrame:
    """Load the dataset. Use a reproducible random sample for large local CSVs."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Place the CSV at data/accidents.csv.")

    if sample_size is None:
        return pd.read_csv(path, usecols=lambda c: c in USE_COLUMNS, low_memory=False)

    # Reservoir sampling across the whole file avoids analyzing only the earliest years
    # while keeping memory bounded for this multi-gigabyte CSV.
    rng = np.random.default_rng(random_state)
    reservoir = pd.DataFrame()
    chunksize = 150_000
    for chunk in pd.read_csv(path, usecols=lambda c: c in USE_COLUMNS, chunksize=chunksize, low_memory=False):
        combined = pd.concat([reservoir, chunk], ignore_index=True)
        keep_n = min(sample_size, len(combined))
        reservoir = combined.sample(n=keep_n, random_state=int(rng.integers(0, 1_000_000))).reset_index(drop=True)

    return reservoir.reset_index(drop=True)


def categorize_weather(value: object) -> str:
    text = str(value).lower()
    if text in {"nan", "none", ""}:
        return "Unknown"
    if any(term in text for term in ["snow", "sleet", "ice", "wintry"]):
        return "Snow/Ice"
    if any(term in text for term in ["rain", "drizzle", "shower", "thunder"]):
        return "Rain/Storm"
    if any(term in text for term in ["fog", "mist", "haze", "smoke"]):
        return "Low Visibility"
    if any(term in text for term in ["clear", "fair"]):
        return "Clear/Fair"
    if any(term in text for term in ["cloud", "overcast"]):
        return "Cloudy"
    return "Other"


def season_from_month(month: int) -> str:
    if month in [12, 1, 2]:
        return "Winter"
    if month in [3, 4, 5]:
        return "Spring"
    if month in [6, 7, 8]:
        return "Summer"
    return "Fall"


def time_of_day(hour: int) -> str:
    if 5 <= hour < 12:
        return "Morning"
    if 12 <= hour < 17:
        return "Afternoon"
    if 17 <= hour < 21:
        return "Evening"
    return "Night"


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report: dict[str, object] = {
        "initial_shape": df.shape,
        "first_rows": df.head().to_dict(orient="records"),
        "last_rows": df.tail().to_dict(orient="records"),
        "dtypes_before": {k: str(v) for k, v in df.dtypes.items()},
    }

    df = df.copy()
    df.columns = df.columns.str.strip()
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates()

    for col in ["City", "County", "State", "Street", "Weather_Condition", "Wind_Direction", "Sunrise_Sunset", "Civil_Twilight"]:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip().replace({"": pd.NA, "nan": pd.NA})

    df["Start_Time"] = pd.to_datetime(df["Start_Time"], errors="coerce")
    df["End_Time"] = pd.to_datetime(df["End_Time"], errors="coerce")
    df = df.dropna(subset=["Severity", "Start_Time", "Start_Lat", "Start_Lng"])

    df["accident_duration_min"] = (df["End_Time"] - df["Start_Time"]).dt.total_seconds() / 60
    df.loc[df["accident_duration_min"] < 0, "accident_duration_min"] = np.nan
    df["hour"] = df["Start_Time"].dt.hour
    df["day_of_week"] = df["Start_Time"].dt.dayofweek
    df["day_name"] = df["Start_Time"].dt.day_name()
    df["month"] = df["Start_Time"].dt.month
    df["month_name"] = df["Start_Time"].dt.month_name()
    df["year"] = df["Start_Time"].dt.year
    df["Season"] = df["month"].apply(season_from_month)
    df["Time_of_Day"] = df["hour"].apply(time_of_day)
    df["Weather_Category"] = df["Weather_Condition"].apply(categorize_weather)

    for col in BOOLEAN_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(False).astype(int)

    categorical_cols = [c for c in CATEGORICAL_FEATURES + ["City", "County", "Street"] if c in df.columns]
    for col in categorical_cols:
        df[col] = df[col].fillna("Unknown").astype(str)

    numeric_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    missing_before = df.isna().sum().sort_values(ascending=False).head(20).to_dict()
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    outlier_summary = {}
    for col in ["Distance(mi)", "Temperature(F)", "Wind_Chill(F)", "Humidity(%)", "Pressure(in)", "Visibility(mi)", "Wind_Speed(mph)", "Precipitation(in)", "accident_duration_min"]:
        if col not in df.columns:
            continue
        q1, q3 = df[col].quantile([0.01, 0.99])
        outlier_summary[col] = {
            "lower_cap": float(q1),
            "upper_cap": float(q3),
            "values_capped": int(((df[col] < q1) | (df[col] > q3)).sum()),
        }
        df[col] = df[col].clip(q1, q3)

    report.update(
        {
            "duplicates_removed": duplicate_count,
            "missing_before_imputation_top20": missing_before,
            "outlier_summary": outlier_summary,
            "final_shape": df.shape,
            "dtypes_after": {k: str(v) for k, v in df.dtypes.items()},
        }
    )
    return df, report


def plot_count(data: pd.DataFrame, x: str, title: str, filename: str, order=None, rotation: int = 0) -> None:
    plt.figure(figsize=(10, 6))
    sns.countplot(data=data, x=x, order=order)
    plt.title(title, fontsize=14, weight="bold")
    plt.xlabel(x.replace("_", " "))
    plt.ylabel("Accident Count")
    plt.xticks(rotation=rotation)
    save_fig(filename)


def create_visualizations(df: pd.DataFrame) -> None:
    severity_order = sorted(df["Severity"].dropna().unique())
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    month_order = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

    plot_count(df, "Severity", "Accident Severity Distribution", "severity_distribution.png", order=severity_order)
    plot_count(df, "Weather_Category", "Accidents by Weather Category", "weather_impact.png", rotation=25)
    plot_count(df, "Time_of_Day", "Accidents by Time of Day", "time_of_day_distribution.png", order=["Morning", "Afternoon", "Evening", "Night"])
    plot_count(df, "day_name", "Accidents by Day of Week", "day_of_week_accidents.png", order=day_order, rotation=25)
    plot_count(df, "month_name", "Accidents by Month", "monthly_accidents.png", order=month_order, rotation=45)
    plot_count(df, "Season", "Accidents by Season", "seasonal_accidents.png", order=["Winter", "Spring", "Summer", "Fall"])
    plot_count(df, "Sunrise_Sunset", "Lighting Conditions and Accident Occurrence", "lighting_conditions.png")

    plt.figure(figsize=(12, 6))
    hourly = df.groupby("hour").size()
    sns.lineplot(x=hourly.index, y=hourly.values, marker="o", linewidth=2.5)
    plt.title("Hourly Accident Trend", fontsize=14, weight="bold")
    plt.xlabel("Hour of Day")
    plt.ylabel("Accident Count")
    plt.xticks(range(0, 24))
    save_fig("accident_trends.png")

    plt.figure(figsize=(12, 7))
    top_states = df["State"].value_counts().head(15)
    sns.barplot(x=top_states.values, y=top_states.index, orient="h")
    plt.title("Top 15 States by Accident Frequency", fontsize=14, weight="bold")
    plt.xlabel("Accident Count")
    plt.ylabel("State")
    save_fig("top_states_accidents.png")

    plt.figure(figsize=(12, 7))
    top_cities = df["City"].value_counts().head(15)
    sns.barplot(x=top_cities.values, y=top_cities.index, orient="h")
    plt.title("Top 15 Cities by Accident Frequency", fontsize=14, weight="bold")
    plt.xlabel("Accident Count")
    plt.ylabel("City")
    save_fig("top_cities_accidents.png")

    plt.figure(figsize=(12, 7))
    weather_severity = pd.crosstab(df["Weather_Category"], df["Severity"], normalize="index")
    weather_severity.plot(kind="bar", stacked=True, figsize=(12, 7), colormap="viridis")
    plt.title("Severity Mix by Weather Category", fontsize=14, weight="bold")
    plt.xlabel("Weather Category")
    plt.ylabel("Share of Accidents")
    plt.xticks(rotation=30, ha="right")
    plt.legend(title="Severity")
    save_fig("severity_by_weather.png")

    road_features = [c for c in BOOLEAN_FEATURES if c in df.columns]
    feature_rates = df.groupby("Severity")[road_features].mean().T
    plt.figure(figsize=(12, 8))
    sns.heatmap(feature_rates, annot=True, fmt=".2f", cmap="YlOrRd")
    plt.title("Road Feature Presence by Severity", fontsize=14, weight="bold")
    plt.xlabel("Severity")
    plt.ylabel("Road Feature")
    save_fig("road_features_severity_heatmap.png")

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x="Severity", y="Distance(mi)", order=severity_order)
    plt.title("Accident Impact Distance by Severity", fontsize=14, weight="bold")
    plt.xlabel("Severity")
    plt.ylabel("Distance (mi)")
    save_fig("distance_by_severity_boxplot.png")

    plt.figure(figsize=(10, 6))
    sns.histplot(df["accident_duration_min"], bins=50, kde=True)
    plt.title("Accident Duration Distribution", fontsize=14, weight="bold")
    plt.xlabel("Duration (minutes)")
    save_fig("duration_histogram.png")

    plt.figure(figsize=(9, 9))
    df["Severity"].value_counts().sort_index().plot(kind="pie", autopct="%1.1f%%", startangle=90)
    plt.title("Severity Share", fontsize=14, weight="bold")
    plt.ylabel("")
    save_fig("severity_pie_chart.png")

    corr_cols = [c for c in NUMERIC_FEATURES + ["Severity"] if c in df.columns]
    plt.figure(figsize=(12, 9))
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Matrix", fontsize=14, weight="bold")
    save_fig("correlation_heatmap.png")

    pair_cols = ["Severity", "Distance(mi)", "Temperature(F)", "Visibility(mi)", "Wind_Speed(mph)", "hour"]
    pair_sample = df[pair_cols].sample(min(2500, len(df)), random_state=42)
    sns.pairplot(pair_sample, hue="Severity", diag_kind="hist", corner=True)
    plt.savefig(CHARTS_DIR / "pairplot_numeric_features.png", dpi=160, bbox_inches="tight")
    plt.close()

    junction_cols = ["Junction", "Traffic_Signal", "Stop", "Crossing"]
    junction_summary = df.groupby("Severity")[junction_cols].mean().reset_index().melt(id_vars="Severity")
    plt.figure(figsize=(11, 6))
    sns.barplot(data=junction_summary, x="variable", y="value", hue="Severity")
    plt.title("Junction and Control Type by Severity", fontsize=14, weight="bold")
    plt.xlabel("Control or Junction Feature")
    plt.ylabel("Share of Accidents")
    save_fig("junction_control_severity.png")


def create_hotspot_maps(df: pd.DataFrame) -> pd.DataFrame:
    if folium is None:
        raise ImportError("Folium is not installed. Run: pip install -r requirements.txt")

    map_df = df.dropna(subset=["Start_Lat", "Start_Lng"]).copy()
    map_df = map_df[(map_df["Start_Lat"].between(24, 50)) & (map_df["Start_Lng"].between(-125, -66))]
    map_sample = map_df.sample(min(25_000, len(map_df)), random_state=42)

    center = [float(map_sample["Start_Lat"].median()), float(map_sample["Start_Lng"].median())]
    hotspot_map = folium.Map(location=center, zoom_start=4, tiles="CartoDB positron")
    heat_points = map_sample[["Start_Lat", "Start_Lng", "Severity"]].values.tolist()
    HeatMap(heat_points, radius=9, blur=12, max_zoom=8).add_to(hotspot_map)
    hotspot_map.save(MAPS_DIR / "accident_hotspots.html")

    cluster_map = folium.Map(location=center, zoom_start=4, tiles="CartoDB positron")
    marker_cluster = MarkerCluster(name="Top Hotspots").add_to(cluster_map)
    top_locations = (
        map_df.groupby(["State", "City", "Street", "Start_Lat", "Start_Lng"])
        .agg(accidents=("ID", "count"), avg_severity=("Severity", "mean"))
        .reset_index()
        .sort_values("accidents", ascending=False)
        .head(100)
    )
    for _, row in top_locations.iterrows():
        folium.CircleMarker(
            location=[row["Start_Lat"], row["Start_Lng"]],
            radius=min(12, 3 + row["accidents"] / max(top_locations["accidents"].max(), 1) * 10),
            popup=f"{row['Street']}, {row['City']}, {row['State']}<br>Accidents: {row['accidents']}<br>Avg Severity: {row['avg_severity']:.2f}",
            color="crimson",
            fill=True,
            fill_opacity=0.7,
        ).add_to(marker_cluster)
    cluster_map.save(MAPS_DIR / "dangerous_intersections.html")

    # Static geographic density chart for PNG requirement.
    plt.figure(figsize=(10, 7))
    plt.hexbin(map_sample["Start_Lng"], map_sample["Start_Lat"], gridsize=70, cmap="inferno", mincnt=1)
    plt.colorbar(label="Accident density")
    plt.title("US Accident Geographic Density", fontsize=14, weight="bold")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    save_fig("geographic_density_heatmap.png")

    return top_locations


def build_model(df: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame, dict]:
    available_numeric = [c for c in NUMERIC_FEATURES if c in df.columns]
    available_categorical = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    available_bool = [c for c in BOOLEAN_FEATURES if c in df.columns]
    feature_cols = available_numeric + available_categorical + available_bool

    model_df = df[feature_cols + ["Severity"]].dropna(subset=["Severity"]).copy()
    X = model_df[feature_cols]
    y = model_df["Severity"].astype(int)
    class_counts = y.value_counts()
    rare_classes = class_counts[class_counts < 2].index
    if len(rare_classes) > 0:
        keep_mask = ~y.isin(rare_classes)
        X = X.loc[keep_mask]
        y = y.loc[keep_mask]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
        ]
    )
    bool_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, available_numeric),
            ("cat", categorical_transformer, available_categorical),
            ("bool", bool_transformer, available_bool),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=800, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=160, random_state=42, class_weight="balanced_subsample", n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    results = []
    fitted_models: dict[str, Pipeline] = {}
    min_train_class = int(y_train.value_counts().min())
    cv_splits = max(2, min(3, min_train_class))
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    for name, estimator in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=1)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        results.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, preds),
                "precision_macro": precision_score(y_test, preds, average="macro", zero_division=0),
                "recall_macro": recall_score(y_test, preds, average="macro", zero_division=0),
                "f1_macro": f1_score(y_test, preds, average="macro", zero_division=0),
                "cv_f1_macro_mean": scores.mean(),
                "cv_f1_macro_std": scores.std(),
            }
        )
        fitted_models[name] = pipe

    results_df = pd.DataFrame(results).sort_values("f1_macro", ascending=False)
    best_name = results_df.iloc[0]["model"]
    best_pipeline = fitted_models[best_name]

    if best_name in {"Decision Tree", "Random Forest"}:
        tuned = GridSearchCV(
            best_pipeline,
            param_grid={
                "model__max_depth": [8, 14, None],
                "model__min_samples_leaf": [1, 5, 15],
            },
            cv=3,
            scoring="f1_macro",
            n_jobs=1,
        )
        tuned.fit(X_train, y_train)
        best_pipeline = tuned.best_estimator_
        best_name = f"{best_name} Tuned"

    preds = best_pipeline.predict(X_test)
    probabilities = best_pipeline.predict_proba(X_test) if hasattr(best_pipeline.named_steps["model"], "predict_proba") else None
    roc_auc = None
    if probabilities is not None:
        try:
            roc_auc = roc_auc_score(y_test, probabilities, multi_class="ovr", average="macro")
        except ValueError:
            roc_auc = None

    metrics = {
        "best_model": best_name,
        "accuracy": accuracy_score(y_test, preds),
        "precision_macro": precision_score(y_test, preds, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, preds, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, preds, average="macro", zero_division=0),
        "roc_auc_macro_ovr": roc_auc,
        "classification_report": classification_report(y_test, preds, zero_division=0, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        "model_comparison": results_df.to_dict(orient="records"),
    }

    plt.figure(figsize=(9, 7))
    sns.heatmap(confusion_matrix(y_test, preds), annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {best_name}", fontsize=14, weight="bold")
    plt.xlabel("Predicted Severity")
    plt.ylabel("Actual Severity")
    save_fig("confusion_matrix.png")

    feature_importance = extract_feature_importance(best_pipeline)
    if not feature_importance.empty:
        plt.figure(figsize=(12, 8))
        top_features = feature_importance.head(20)
        sns.barplot(data=top_features, x="importance", y="feature", orient="h")
        plt.title("Top Feature Importance Drivers", fontsize=14, weight="bold")
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        save_fig("feature_importance.png")
        feature_importance.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    results_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    joblib.dump(best_pipeline, MODELS_DIR / "accident_severity_model.pkl")
    return best_pipeline, feature_importance, metrics


def extract_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = np.array(NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES)

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.mean(np.abs(model.coef_), axis=0)
    else:
        return pd.DataFrame()

    feature_names = [name.replace("num__", "").replace("cat__", "").replace("bool__", "") for name in feature_names]
    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def statistical_analysis(df: pd.DataFrame) -> dict:
    peak_hour = int(df.groupby("hour").size().idxmax())
    peak_day = str(df.groupby("day_name").size().idxmax())
    peak_month = str(df.groupby("month_name").size().idxmax())
    weather_impact = df.groupby("Weather_Category")["Severity"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    road_impact = df.groupby("Junction")["Severity"].agg(["count", "mean"]).rename(index={False: "No Junction", True: "Junction"})
    seasonal = df.groupby("Season")["Severity"].agg(["count", "mean"]).sort_values("count", ascending=False)
    correlations = df[[c for c in NUMERIC_FEATURES + ["Severity"] if c in df.columns]].corr()["Severity"].sort_values(ascending=False)

    return {
        "peak_hour": peak_hour,
        "peak_day": peak_day,
        "peak_month": peak_month,
        "weather_impact": weather_impact.reset_index().to_dict(orient="records"),
        "road_condition_proxy_impact": road_impact.reset_index().to_dict(orient="records"),
        "seasonal_analysis": seasonal.reset_index().to_dict(orient="records"),
        "severity_correlations": correlations.to_dict(),
    }


def write_report(df: pd.DataFrame, cleaning_report: dict, stats: dict, hotspots: pd.DataFrame, metrics: dict, feature_importance: pd.DataFrame) -> None:
    top_features = feature_importance.head(10).to_dict(orient="records") if not feature_importance.empty else []
    report = {
        "dataset_rows_after_cleaning": int(len(df)),
        "date_range": [str(df["Start_Time"].min()), str(df["Start_Time"].max())],
        "cleaning_report": cleaning_report,
        "statistical_analysis": stats,
        "top_hotspots": hotspots.head(20).to_dict(orient="records"),
        "model_metrics": metrics,
        "top_features": top_features,
        "schema_note": "US_Accidents_March23.csv does not include driver age, vehicle type, posted speed limit, rural/urban labels, or explicit road surface. This project uses available fields and transparent proxies such as weather, visibility, precipitation, distance, lighting, and road infrastructure flags.",
    }
    with open(REPORTS_DIR / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    findings = [
        f"Analyzed {len(df):,} cleaned accident records from {df['Start_Time'].min().date()} to {df['Start_Time'].max().date()}.",
        f"Peak accident hour in the analyzed sample: {stats['peak_hour']}:00.",
        f"Most frequent accident day: {stats['peak_day']}.",
        f"Best ML model: {metrics['best_model']} with accuracy {metrics['accuracy']:.3f} and macro F1 {metrics['f1_macro']:.3f}.",
    ]
    if top_features:
        findings.append("Top severity drivers: " + ", ".join(item["feature"] for item in top_features[:5]) + ".")

    markdown = "# Traffic Accident Analysis Report\n\n"
    markdown += "## Executive Findings\n\n" + "\n".join(f"- {item}" for item in findings) + "\n\n"
    markdown += "## Business Recommendations\n\n"
    markdown += "- Prioritize enforcement, signage, and incident-response staffing around peak accident hours and recurring high-frequency corridors.\n"
    markdown += "- Use weather-sensitive messaging during rain, storm, snow, fog, and low-visibility conditions.\n"
    markdown += "- Audit intersections with repeated crashes, especially where junction, crossing, stop, or traffic-signal indicators are common.\n"
    markdown += "- Deploy city/state dashboards that track severity, weather, lighting, and location trends monthly.\n\n"
    markdown += "## Dataset Limitations\n\n"
    markdown += "The provided US Accidents dataset does not contain driver age, vehicle type, speed limit, rural/urban classification, or explicit road-surface labels. The project documents this and uses defensible proxy variables already present in the file.\n"
    (REPORTS_DIR / "automated_report.md").write_text(markdown, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Traffic accident analytics and severity prediction project.")
    parser.add_argument("--data", default=str(DATA_PATH), help="Path to accidents CSV.")
    parser.add_argument("--sample-size", type=int, default=200_000, help="Rows to sample across the large CSV. Use --full for all rows.")
    parser.add_argument("--full", action="store_true", help="Load the full dataset. This needs substantial RAM and time.")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    ensure_dirs()
    sample_size = None if args.full else args.sample_size
    print("Loading dataset...", flush=True)
    raw_df = load_dataset(Path(args.data), sample_size=sample_size, random_state=args.random_state)
    print(f"Loaded {len(raw_df):,} rows.", flush=True)
    print("Cleaning and feature engineering...", flush=True)
    clean_df, cleaning_report = clean_data(raw_df)
    clean_df.to_csv(PROJECT_DIR / "data" / "cleaned_accidents_sample.csv", index=False)

    print("Creating charts...", flush=True)
    create_visualizations(clean_df)
    print("Creating hotspot maps...", flush=True)
    hotspots = create_hotspot_maps(clean_df)
    print("Running statistical analysis...", flush=True)
    stats = statistical_analysis(clean_df)
    print("Training severity prediction models...", flush=True)
    _, feature_importance, metrics = build_model(clean_df)
    print("Writing final reports...", flush=True)
    write_report(clean_df, cleaning_report, stats, hotspots, metrics, feature_importance)

    print("Traffic accident analysis complete.")
    print(f"Charts saved to: {CHARTS_DIR}")
    print(f"Maps saved to: {MAPS_DIR}")
    print(f"Model saved to: {MODELS_DIR / 'accident_severity_model.pkl'}")
    print(f"Reports saved to: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
