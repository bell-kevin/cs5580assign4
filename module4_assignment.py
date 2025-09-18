"""Module 4 Assignment: Correlation and Regression."""
from __future__ import annotations

import io
import multiprocessing
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from itertools import repeat
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple


def _detect_logical_cpus() -> int:
    """Return the number of logical processors available on the machine."""

    cpu_count = os.cpu_count()
    if cpu_count is None:
        try:
            cpu_count = multiprocessing.cpu_count()
        except NotImplementedError:
            cpu_count = 1
    return max(1, cpu_count)


def configure_runtime() -> int:
    """Configure thread-related environment variables and report CPU availability."""

    cpu_total = _detect_logical_cpus()
    # Encourage underlying native libraries to make use of the detected CPUs.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(cpu_total))
    return cpu_total
CPU_COUNT = configure_runtime()


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

NUMERIC_FEATURES: List[str] = [
    "MinTemp",
    "MaxTemp",
    "Rainfall",
    "Evaporation",
    "Sunshine",
    "WindGustSpeed",
    "WindSpeed9am",
    "WindSpeed3pm",
    "Humidity9am",
    "Humidity3pm",
    "Pressure9am",
    "Pressure3pm",
    "Cloud9am",
    "Cloud3pm",
    "Temp9am",
    "Temp3pm",
    "Year",
    "Month",
    "Day",
]
# ``RISK_MM`` intentionally omitted. The target ``RainTomorrow`` is derived from it,
# so including it would leak future information into the models.

CATEGORICAL_FEATURES: List[str] = [
    "Location",
    "WindGustDir",
    "WindDir9am",
    "WindDir3pm",
    "RainToday",
]

ALL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _run_task_with_captured_output(
    task: Callable[..., None],
    *args,
    **kwargs,
) -> str:
    """Execute *task* and capture its stdout output."""

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        task(*args, **kwargs)
    return buffer.getvalue()


def _execute_single_task(task: Callable[..., None], args: Tuple) -> str:
    """Execute ``task`` within a worker process and return its captured output."""

    return _run_task_with_captured_output(task, *args)


def _execute_tasks_in_parallel(
    tasks: Sequence[Callable[..., None]],
    positional_args: Iterable,
) -> None:
    """Run the provided tasks concurrently when beneficial.

    The results from each task are printed in the original order once every
    worker has completed. Windows' ``spawn`` start method can produce
    duplicated terminal output when combined with multiple processes, so the
    execution falls back to a sequential strategy on that platform.
    """

    args_tuple = tuple(positional_args)
    max_workers = min(len(tasks), CPU_COUNT)
    should_run_sequentially = max_workers <= 1 or os.name == "nt"
    if should_run_sequentially:
        for task in tasks:
            print(_run_task_with_captured_output(task, *args_tuple), end="")
        return

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(
            executor.map(
                _execute_single_task,
                tasks,
                repeat(args_tuple),
            )
        )

    for output in results:
        if output:
            print(output, end="")


def save_and_display_plot(fig: Figure, path: Path, description: str) -> None:
    """Persist a figure to disk."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"Saved {description} to {path}.")

    plt.close(fig)


def load_dataset(csv_path: str | Path = "weatherAUS.csv") -> pd.DataFrame:
    """Load the dataset and enrich the date-based features."""

    candidate_paths = []
    csv_path = Path(csv_path)
    candidate_paths.append(csv_path)
    if not csv_path.is_absolute():
        script_dir = Path(__file__).resolve().parent
        candidate_paths.append(script_dir / csv_path)

    dataset_path = next((path for path in candidate_paths if path.is_file()), None)
    if dataset_path is None:
        searched = ", ".join(str(path.resolve()) for path in candidate_paths)
        raise FileNotFoundError(
            f"Dataset file not found. Looked for: {searched}"
        )

    df = pd.read_csv(dataset_path, na_values=["NA", ""])
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    return df


def basic_information(df: pd.DataFrame) -> None:
    """Prints and visualises the required basic information."""
    print("===== Basic Information =====")
    start_date = df["Date"].min()
    end_date = df["Date"].max()
    total_days = (end_date - start_date).days
    total_months = total_days / 30.4375
    total_years = total_days / 365.25
    print(
        f"Date range: {start_date:%Y-%m-%d} to {end_date:%Y-%m-%d} "
        f"(~{total_days} days, ~{total_months:.1f} months, ~{total_years:.2f} years)."
    )

    monthly_avg_min_temp = df.groupby("Month")["MinTemp"].mean().reindex(range(1, 13))
    print("Average MinTemp by month:")
    for month, value in monthly_avg_min_temp.items():
        print(f"  Month {month:2d}: {value:.2f}°C")

    fig, ax = plt.subplots(figsize=(10, 6))
    monthly_avg_min_temp.plot(kind="bar", color="skyblue", ax=ax)
    ax.set_title("Average Minimum Temperature by Month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average MinTemp (°C)")
    fig.tight_layout()
    chart_path = OUTPUT_DIR / "average_min_temp_by_month.png"
    save_and_display_plot(
        fig,
        chart_path,
        "average minimum temperature bar chart",
    )

    unique_cities = df["Location"].nunique(dropna=True)
    print(f"Number of unique cities: {unique_cities}")

    top_rainiest = (
        df.groupby("Location")["Rainfall"].mean().dropna().sort_values(ascending=False).head(5)
    )
    print("Top five rainiest cities (by average rainfall):")
    for city, rainfall in top_rainiest.items():
        print(f"  {city}: {rainfall:.2f} mm")

    univariate_metrics = {
        "Mean Pressure9am": df["Pressure9am"].mean(),
        "Mean Pressure3pm": df["Pressure3pm"].mean(),
        "Median Humidity9am": df["Humidity9am"].median(),
        "Median Humidity3pm": df["Humidity3pm"].median(),
        "Std Dev Temp3pm": df["Temp3pm"].std(),
        "Max Rainfall": df["Rainfall"].max(),
        "Mode WindGustDir": df["WindGustDir"].mode(dropna=True).iat[0] if not df["WindGustDir"].dropna().empty else "N/A",
    }
    print("Selected univariate statistics:")
    for stat, value in univariate_metrics.items():
        if isinstance(value, str):
            print(f"  {stat}: {value}")
        else:
            print(f"  {stat}: {value:.2f}")
    print()


def correlation_min_temp_rainfall(df: pd.DataFrame) -> None:
    """Analyse correlation between MinTemp and Rainfall."""
    print("===== Correlation: MinTemp vs Rainfall =====")
    subset = df[["MinTemp", "Rainfall"]].dropna()
    pearson_corr = subset["MinTemp"].corr(subset["Rainfall"], method="pearson")
    spearman_corr = subset["MinTemp"].corr(subset["Rainfall"], method="spearman")
    print(f"Pearson correlation: {pearson_corr:.4f}")
    print(f"Spearman correlation: {spearman_corr:.4f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(subset["MinTemp"], subset["Rainfall"], alpha=0.3, edgecolor="none")
    ax.set_title("Scatterplot of MinTemp vs Rainfall")
    ax.set_xlabel("MinTemp (°C)")
    ax.set_ylabel("Rainfall (mm)")
    fig.tight_layout()
    scatter_path = OUTPUT_DIR / "scatter_mintemp_rainfall.png"
    save_and_display_plot(
        fig,
        scatter_path,
        "MinTemp vs Rainfall scatterplot",
    )

    if abs(pearson_corr) < 0.1:
        relationship = "negligible"
    elif abs(pearson_corr) < 0.3:
        relationship = "weak"
    elif abs(pearson_corr) < 0.6:
        relationship = "moderate"
    else:
        relationship = "strong"
    trend = "positive" if pearson_corr >= 0 else "negative"
    print(
        f"Interpretation: There is a {relationship} {trend} relationship between minimum "
        "temperature and rainfall, indicating that variations in overnight temperatures "
        "only slightly relate to the amount of rain recorded."
    )
    print()


def city_rainfall_correlations(df: pd.DataFrame) -> None:
    """Analyse rainfall correlations using city indicator variables."""

    print("===== City-Specific Rainfall Correlations =====")
    selected_cities = ["Albury", "Sydney", "Melbourne", "Darwin", "Perth"]

    subset = (
        df[df["Location"].isin(selected_cities)][["Location", "Rainfall"]]
        .dropna(subset=["Rainfall"])
    )
    if subset.empty:
        print("No rainfall records are available for the selected cities.")
        print()
        return

    city_indicators = pd.get_dummies(subset["Location"], prefix="Location")
    encoded = city_indicators.join(subset["Rainfall"])

    correlation_matrix = encoded.corr(numeric_only=True)
    city_columns = list(city_indicators.columns)
    rainfall_correlations = (
        correlation_matrix.loc[city_columns, "Rainfall"].dropna().sort_values(
            key=lambda values: values.abs(), ascending=False
        )
    )

    if rainfall_correlations.empty:
        print("Rainfall variability is insufficient to compute correlations.")
        print()
        return

    display_matrix = correlation_matrix.loc[city_columns + ["Rainfall"], ["Rainfall"]]
    friendly_index = []
    for column in display_matrix.index:
        if column.startswith("Location_"):
            friendly_index.append(column.split("Location_", 1)[1])
        else:
            friendly_index.append(column)
    display_matrix.index = friendly_index

    print("Correlation matrix (city indicators vs rainfall):")
    print(
        display_matrix.to_string(
            float_format=lambda value: f"{value:+.3f}" if pd.notna(value) else "NaN"
        )
    )

    discussion_lines = [
        "Interpretation of correlation matrix:",
    ]
    for column, correlation in rainfall_correlations.items():
        city_name = column.split("Location_", 1)[1] if column.startswith("Location_") else column
        tendency = "higher" if correlation >= 0 else "lower"
        discussion_lines.append(
            f"  • Rainfall tends to be {tendency} on days recorded in {city_name} "
            f"(correlation {correlation:+.3f})."
        )
    print("\n".join(discussion_lines))

    best_city_column = rainfall_correlations.index[0]
    best_city = (
        best_city_column.split("Location_", 1)[1]
        if best_city_column.startswith("Location_")
        else best_city_column
    )
    best_correlation = rainfall_correlations.iloc[0]

    best_city_encoded = encoded[[best_city_column, "Rainfall"]].copy()
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.05, 0.05, size=best_city_encoded.shape[0])
    x_values = best_city_encoded[best_city_column].to_numpy(dtype=float) + jitter

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(x_values, best_city_encoded["Rainfall"], alpha=0.4, edgecolor="none")
    ax.set_title(f"Rainfall vs city indicator for {best_city}")
    ax.set_xlabel(f"Indicator (1 = {best_city}, 0 = other selected cities)")
    ax.set_ylabel("Rainfall (mm)")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Other cities", best_city])
    fig.tight_layout()
    scatter_path = OUTPUT_DIR / (
        f"scatter_{best_city.lower()}_rainfall_indicator.png"
    )
    save_and_display_plot(fig, scatter_path, f"{best_city} rainfall indicator scatterplot")

    strength: str
    if abs(best_correlation) < 0.1:
        strength = "negligible"
    elif abs(best_correlation) < 0.3:
        strength = "weak"
    elif abs(best_correlation) < 0.6:
        strength = "moderate"
    else:
        strength = "strong"
    tendency = "positive" if best_correlation >= 0 else "negative"
    print(
        "The scatterplot highlights the "
        f"{strength} {tendency} association seen in the correlation matrix, with rainfall "
        f"values clustered when the observation belongs to {best_city}."
    )
    print()


def prepare_model_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Prepare the modelling dataset and return a consistent train/test split."""
    model_df = df[ALL_FEATURES + ["RainTomorrow"]].dropna(subset=["RainTomorrow"])
    y = model_df["RainTomorrow"].map({"Yes": 1, "No": 0})
    valid_index = y.dropna().index
    X = model_df.loc[valid_index, ALL_FEATURES]
    y = y.loc[valid_index].astype(int)
    return train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )


def _build_one_hot_encoder(sparse: bool) -> OneHotEncoder:
    """Construct an encoder that is compatible with multiple sklearn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=sparse)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=sparse)


def create_preprocessor(sparse: bool = True) -> ColumnTransformer:
    """Build the feature preprocessing pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _build_one_hot_encoder(sparse=sparse)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def _simplify_feature_name(raw_name: str) -> str:
    """Return a human-friendly label for a pipeline-generated feature name."""

    if "__" not in raw_name:
        return raw_name
    _, remainder = raw_name.split("__", 1)
    if "_" in remainder:
        column, category = remainder.split("_", 1)
        return f"{column}={category}"
    return remainder


def _build_feature_name_mapping(preprocessor: ColumnTransformer) -> Dict[str, str]:
    """Map encoded feature names back to descriptive column-based labels."""

    raw_names = list(preprocessor.get_feature_names_out())
    friendly_names: List[str] = []
    for name, transformer, columns in preprocessor.transformers_:
        if transformer == "drop":
            continue
        if transformer == "passthrough":
            friendly_names.extend([str(column) for column in columns])
            continue
        if name == "num":
            friendly_names.extend([str(column) for column in columns])
        elif name == "cat":
            pipeline = transformer
            if isinstance(pipeline, Pipeline):
                onehot = pipeline.named_steps.get("onehot")
            else:
                onehot = pipeline
            if hasattr(onehot, "categories_"):
                for column, categories in zip(columns, onehot.categories_):
                    friendly_names.extend(
                        [f"{column}={category}" for category in categories]
                    )
            else:
                friendly_names.extend([str(column) for column in columns])
        else:
            friendly_names.extend([str(column) for column in columns])

    if len(raw_names) != len(friendly_names):
        return {name: _simplify_feature_name(name) for name in raw_names}
    return dict(zip(raw_names, friendly_names))


def _format_features_for_display(
    features: Iterable[str], mapping: Dict[str, str]
) -> List[str]:
    """Convert raw feature identifiers into reader-friendly labels."""

    return [mapping.get(feature, _simplify_feature_name(feature)) for feature in features]


def logistic_regression_part1(X_train, X_test, y_train, y_test) -> None:
    """Baseline logistic regression without feature selection."""
    print("===== Logistic Regression Part 1 =====")
    preprocessor = create_preprocessor(sparse=True)
    clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(max_iter=1000, solver="lbfgs"),
            ),
        ]
    )
    clf.fit(X_train, y_train)
    predictions = clf.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)
    print("Features used (pre-encoded):")
    print(", ".join(ALL_FEATURES))
    print(f"Accuracy: {accuracy:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print()


def logistic_regression_part2(X_train, X_test, y_train, y_test) -> None:
    """Logistic regression with feature selection via RFE."""
    print("===== Logistic Regression Part 2 (RFE) =====")
    preprocessor = create_preprocessor(sparse=False)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()
    feature_name_mapping = _build_feature_name_mapping(preprocessor)

    estimator = LogisticRegression(max_iter=1000, solver="liblinear")
    rfe = RFE(estimator=estimator, n_features_to_select=15)

    y_train_array = y_train.to_numpy()
    max_samples = 5000
    if X_train_processed.shape[0] > max_samples:
        rng = np.random.default_rng(42)
        sampled_indices = np.sort(
            rng.choice(X_train_processed.shape[0], size=max_samples, replace=False)
        )
        rfe.fit(X_train_processed[sampled_indices], y_train_array[sampled_indices])
    else:
        rfe.fit(X_train_processed, y_train_array)

    ranking_pairs = sorted(zip(rfe.ranking_, feature_names))
    top_three = [name for _, name in ranking_pairs[:3]]
    selected_indices = np.where(rfe.support_)[0]
    selected_features = [feature_names[i] for i in selected_indices]
    selected_features = list(dict.fromkeys(selected_features))
    friendly_top_three = _format_features_for_display(top_three, feature_name_mapping)
    friendly_selected = _format_features_for_display(
        selected_features, feature_name_mapping
    )

    print("Top three features from RFE:")
    for feature in friendly_top_three:
        print(f"  {feature}")
    print("Features used in the RFE-based model:")
    for feature in friendly_selected:
        print(f"  {feature}")

    X_train_selected = X_train_processed[:, selected_indices]
    X_test_selected = X_test_processed[:, selected_indices]

    model = LogisticRegression(max_iter=1000, solver="liblinear")
    model.fit(X_train_selected, y_train)
    predictions = model.predict(X_test_selected)
    accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)
    print(f"Accuracy: {accuracy:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print()


def dimensionality_reduction_part3(X_train, X_test, y_train, y_test) -> None:
    """Apply PCA or LDA and evaluate the better performing approach."""
    print("===== Dimensionality Reduction Part 3 =====")
    preprocessor = create_preprocessor(sparse=False)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # PCA pipeline
    pca = PCA(n_components=0.95, random_state=42)
    X_train_pca = pca.fit_transform(X_train_processed)
    X_test_pca = pca.transform(X_test_processed)
    pca_model = LogisticRegression(max_iter=1000, solver="lbfgs")
    pca_model.fit(X_train_pca, y_train)
    pca_predictions = pca_model.predict(X_test_pca)
    pca_accuracy = accuracy_score(y_test, pca_predictions)
    pca_cm = confusion_matrix(y_test, pca_predictions)

    # LDA pipeline (output dimension equals number of classes - 1)
    lda = LinearDiscriminantAnalysis()
    X_train_lda = lda.fit_transform(X_train_processed, y_train)
    X_test_lda = lda.transform(X_test_processed)
    lda_model = LogisticRegression(max_iter=1000, solver="lbfgs")
    lda_model.fit(X_train_lda, y_train)
    lda_predictions = lda_model.predict(X_test_lda)
    lda_accuracy = accuracy_score(y_test, lda_predictions)
    lda_cm = confusion_matrix(y_test, lda_predictions)

    if pca_accuracy >= lda_accuracy:
        print("Selected Technique: PCA")
        explained_variance = np.sum(pca.explained_variance_ratio_) * 100
        print(f"Variance retained: {explained_variance:.2f}%")
        print(f"Number of components: {pca.n_components_}")
        print(f"Accuracy: {pca_accuracy:.4f}")
        print("Confusion Matrix:")
        print(pca_cm)
    else:
        print("Selected Technique: LDA")
        print(f"Number of components: {X_train_lda.shape[1]}")
        print(f"Accuracy: {lda_accuracy:.4f}")
        print("Confusion Matrix:")
        print(lda_cm)
    print()


def advanced_model_part4(X_train, X_test, y_train, y_test) -> None:
    """Train an advanced model to maximise accuracy."""
    print("===== Advanced Model Part 4 =====")
    preprocessor = create_preprocessor(sparse=False)
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)
    print("Features used (pre-encoded):")
    print(", ".join(ALL_FEATURES))
    print(f"Accuracy: {accuracy:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print()


def main() -> None:
    modelling_tasks = (
        logistic_regression_part1,
        logistic_regression_part2,
        dimensionality_reduction_part3,
        advanced_model_part4,
    )
    max_workers = min(len(modelling_tasks), CPU_COUNT)
    print(
        "Using parallelization to accelerate the weather modelling tasks when possible."
    )
    print(
        f"Detected {CPU_COUNT} logical processors."
        f" Using up to {max_workers} workers for modelling tasks."
    )

    df = load_dataset()
    basic_information(df)
    correlation_min_temp_rainfall(df)
    city_rainfall_correlations(df)

    X_train, X_test, y_train, y_test = prepare_model_data(df)
    _execute_tasks_in_parallel(modelling_tasks, (X_train, X_test, y_train, y_test))


if __name__ == "__main__":
    main()
