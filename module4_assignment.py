"""Module 4 Assignment: Correlation and Regression."""
from __future__ import annotations

import io
import importlib.util
import multiprocessing
import os
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from itertools import repeat
from pathlib import Path
from typing import Callable, Iterable, List, Sequence, Tuple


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


def ensure_dependencies() -> None:
    """Install required third-party packages if they are missing."""

    required_packages = {
        "matplotlib": "matplotlib",
        "numpy": "numpy",
        "pandas": "pandas",
        "sklearn": "scikit-learn",
    }

    for module_name, package_name in required_packages.items():
        if importlib.util.find_spec(module_name) is None:
            print(f"Installing missing dependency: {package_name}")
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", package_name]
                )
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(
                    f"Failed to install required dependency '{package_name}'."
                ) from exc


CPU_COUNT = configure_runtime()
ensure_dependencies()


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


def _render_figure_to_ascii(fig: Figure, max_width: int = 80) -> str:
    """Convert a matplotlib figure to an ASCII art representation."""

    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    if width <= 0 or height <= 0:
        return ""

    if hasattr(fig.canvas, "tostring_rgb"):
        buffer = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        image = buffer.reshape((height, width, 3))
    else:
        rgba_view = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
        image = rgba_view.reshape((height, width, 4))[..., :3]
    grayscale = np.dot(image[..., :3], [0.2126, 0.7152, 0.0722])

    target_width = min(max_width, width)
    if target_width <= 0:
        target_width = width

    aspect_ratio = height / width
    target_height = max(1, int(aspect_ratio * target_width * 0.55))

    y_edges = np.linspace(0, height, target_height + 1, dtype=int)
    x_edges = np.linspace(0, width, target_width + 1, dtype=int)
    downsampled = np.zeros((target_height, target_width))

    for i in range(target_height):
        y0, y1 = y_edges[i], y_edges[i + 1]
        if y1 <= y0:
            y1 = min(height, y0 + 1)
        for j in range(target_width):
            x0, x1 = x_edges[j], x_edges[j + 1]
            if x1 <= x0:
                x1 = min(width, x0 + 1)
            block = grayscale[y0:y1, x0:x1]
            downsampled[i, j] = block.mean() if block.size else 0.0

    normalized = downsampled - downsampled.min()
    denom = normalized.max()
    if denom > 0:
        normalized /= denom

    ascii_chars = np.asarray(list(" .:-=+*#%@"))
    indices = (normalized * (len(ascii_chars) - 1)).astype(int)
    ascii_lines = ["".join(ascii_chars[row]) for row in indices]
    return "\n".join(ascii_lines)


def save_and_display_plot(fig: Figure, path: Path, description: str, *, ascii_width: int = 80) -> None:
    """Persist a figure to disk and print an inline ASCII preview if possible."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"Saved {description} to {path}.")

    try:
        ascii_preview = _render_figure_to_ascii(fig, max_width=ascii_width)
    except Exception as exc:  # pragma: no cover - fallback path
        print(f"Unable to display {description} inline: {exc}")
    else:
        if ascii_preview:
            print(f"Inline preview of {description}:")
            print(ascii_preview)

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
    """Compute correlations for selected cities."""
    print("===== City-Specific Rainfall Correlations =====")
    selected_cities = ["Albury", "Sydney", "Melbourne", "Darwin", "Perth"]
    city_rain_df = df[["Location", "Rainfall"]].dropna()
    dummies = pd.get_dummies(city_rain_df["Location"])
    selected_dummies = dummies.reindex(columns=selected_cities, fill_value=0)
    correlation_df = pd.concat([selected_dummies, city_rain_df["Rainfall"]], axis=1)
    corr_matrix = correlation_df.corr()
    print("Correlation matrix for selected cities and rainfall:")
    print(corr_matrix)

    correlations = corr_matrix.loc[selected_cities, "Rainfall"].to_dict()
    for city, corr_value in correlations.items():
        direction = "positive" if corr_value >= 0 else "negative"
        print(
            f"  {city}: correlation {corr_value:.4f} ({direction}). "
            "Higher values indicate that days observed at this location "
            "tend to align with slightly different rainfall amounts compared to "
            "the overall dataset."
        )

    best_city = max(correlations.items(), key=lambda item: abs(item[1]))[0]
    print(f"City selected for scatterplot: {best_city}")

    city_variable = "Humidity3pm"
    city_subset = df[df["Location"] == best_city][[city_variable, "Rainfall"]].dropna()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(city_subset[city_variable], city_subset["Rainfall"], alpha=0.4, edgecolor="none")
    ax.set_title(f"{best_city}: Rainfall vs {city_variable}")
    ax.set_xlabel(f"{city_variable}")
    ax.set_ylabel("Rainfall (mm)")
    fig.tight_layout()
    scatter_path = OUTPUT_DIR / f"scatter_{best_city.lower()}_rainfall_{city_variable.lower()}.png"
    save_and_display_plot(
        fig,
        scatter_path,
        f"{best_city} rainfall scatterplot",
    )
    print(
        f"Interpretation: The scatterplot for {best_city} compares afternoon humidity with rainfall. "
        "A dispersed cloud of points with a gentle upward trend suggests that higher humidity "
        "can coincide with higher rainfall totals for this location."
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

    print("Top three features from RFE:")
    for feature in top_three:
        print(f"  {feature}")
    print("Features used in the RFE-based model:")
    for feature in selected_features:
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
