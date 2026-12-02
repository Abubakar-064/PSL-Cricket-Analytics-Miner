"""Shared data preparation and evaluation logic for the PSL project."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42

MATCH_FEATURES = [
    "first_innings_team",
    "second_innings_team",
    "venue",
    "first_innings_score",
    "first_innings_balls",
    "first_innings_wickets",
    "first_innings_run_rate",
    "first_innings_fours",
    "first_innings_sixes",
    "first_innings_dot_balls",
    "first_innings_powerplay_runs",
    "first_innings_middle_runs",
    "first_innings_death_runs",
]

NUMERIC_FEATURES = [
    "first_innings_score",
    "first_innings_balls",
    "first_innings_wickets",
    "first_innings_run_rate",
    "first_innings_fours",
    "first_innings_sixes",
    "first_innings_dot_balls",
    "first_innings_powerplay_runs",
    "first_innings_middle_runs",
    "first_innings_death_runs",
]

CATEGORICAL_FEATURES = [
    "first_innings_team",
    "second_innings_team",
    "venue",
]

CLUSTER_FEATURES = [
    "strike_rate",
    "boundary_percentage",
    "dot_ball_percentage",
]

_REQUIRED_DELIVERY_COLUMNS = {
    "match_id",
    "innings",
    "batting_team",
    "bowling_team",
    "season",
    "venue",
    "over",
    "runs_total",
    "runs_batter",
    "runs_extras",
    "valid_ball",
    "wicket_kind",
    "batter",
    "balls_faced",
    "match_won_by",
}


def load_deliveries(path: str | Path) -> pd.DataFrame:
    """Read and validate the ball-by-ball CSV."""
    data_path = Path(path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    deliveries = pd.read_csv(data_path, low_memory=False)
    missing = _REQUIRED_DELIVERY_COLUMNS.difference(deliveries.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return deliveries


def build_match_table(
    deliveries: pd.DataFrame, include_non_decisive: bool = False
) -> pd.DataFrame:
    """Build one row per completed match using only pre-chase predictors."""
    missing = _REQUIRED_DELIVERY_COLUMNS.difference(deliveries.columns)
    if missing:
        raise ValueError(f"Deliveries are missing required columns: {sorted(missing)}")

    data = deliveries.copy()
    for column in (
        "innings",
        "over",
        "runs_total",
        "runs_batter",
        "runs_extras",
        "valid_ball",
        "balls_faced",
    ):
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data[data["innings"].isin([1, 2])].copy()
    data["phase"] = np.select(
        [
            data["over"].between(0, 5),
            data["over"].between(6, 14),
            data["over"].between(15, 19),
        ],
        ["powerplay", "middle", "death"],
        default="other",
    )
    data["four"] = (data["runs_batter"] == 4).astype(int)
    data["six"] = (data["runs_batter"] == 6).astype(int)
    data["dot_ball"] = (
        (data["valid_ball"] == 1) & (data["runs_total"] == 0)
    ).astype(int)
    data["boundary_runs"] = data["four"] * 4 + data["six"] * 6

    group_columns = [
        "match_id",
        "innings",
        "batting_team",
        "bowling_team",
        "season",
        "venue",
    ]
    innings = (
        data.groupby(group_columns, dropna=False)
        .agg(
            total_runs=("runs_total", "sum"),
            legal_balls=("valid_ball", "sum"),
            wickets_lost=("wicket_kind", "count"),
            fours=("four", "sum"),
            sixes=("six", "sum"),
            dot_balls=("dot_ball", "sum"),
        )
        .reset_index()
    )
    innings["run_rate"] = np.where(
        innings["legal_balls"] > 0,
        innings["total_runs"] * 6 / innings["legal_balls"],
        0.0,
    )

    phase_runs = (
        data.groupby(group_columns + ["phase"], dropna=False)["runs_total"]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
    )
    for phase in ("powerplay", "middle", "death"):
        if phase not in phase_runs:
            phase_runs[phase] = 0
    phase_runs = phase_runs.rename(
        columns={
            "powerplay": "powerplay_runs",
            "middle": "middle_overs_runs",
            "death": "death_overs_runs",
        }
    )
    innings = innings.merge(
        phase_runs,
        on=group_columns,
        how="left",
        validate="one_to_one",
    )

    first = innings[innings["innings"] == 1].copy()
    second = innings[innings["innings"] == 2].copy()
    if first["match_id"].duplicated().any() or second["match_id"].duplicated().any():
        raise ValueError("Expected one batting team per match innings.")

    first = first.rename(
        columns={
            "batting_team": "first_innings_team",
            "bowling_team": "second_innings_team",
            "total_runs": "first_innings_score",
            "legal_balls": "first_innings_balls",
            "wickets_lost": "first_innings_wickets",
            "run_rate": "first_innings_run_rate",
            "fours": "first_innings_fours",
            "sixes": "first_innings_sixes",
            "dot_balls": "first_innings_dot_balls",
            "powerplay_runs": "first_innings_powerplay_runs",
            "middle_overs_runs": "first_innings_middle_runs",
            "death_overs_runs": "first_innings_death_runs",
        }
    )
    second = second[["match_id", "total_runs"]].rename(
        columns={"total_runs": "second_innings_score"}
    )
    winners = (
        data.groupby("match_id", dropna=False)["match_won_by"]
        .first()
        .rename("match_won_by")
        .reset_index()
    )

    matches = first.merge(
        second, on="match_id", how="inner", validate="one_to_one"
    ).merge(winners, on="match_id", how="left", validate="one_to_one")
    matches["season_start"] = pd.to_numeric(
        matches["season"].astype(str).str.extract(r"(\d{4})")[0],
        errors="coerce",
    )
    matches = matches.dropna(
        subset=["first_innings_score", "second_innings_score", "season_start"]
    ).copy()

    has_decisive_winner = (
        matches["match_won_by"].eq(matches["first_innings_team"])
        | matches["match_won_by"].eq(matches["second_innings_team"])
    )
    if not include_non_decisive:
        matches = matches.loc[has_decisive_winner].copy()
    matches["chase_success"] = (
        matches["match_won_by"] == matches["second_innings_team"]
    ).astype(int)

    if matches["match_id"].duplicated().any():
        raise ValueError("Match table must contain exactly one row per match.")
    if matches.empty:
        raise ValueError("No completed matches with a decisive winner were found.")
    return matches.reset_index(drop=True)


def build_player_profiles(deliveries: pd.DataFrame) -> pd.DataFrame:
    """Create batting profiles and retain players with at least 30 balls faced."""
    required = {"batter", "runs_batter", "balls_faced"}
    missing = required.difference(deliveries.columns)
    if missing:
        raise ValueError(f"Deliveries are missing required columns: {sorted(missing)}")

    data = deliveries.copy()
    data["runs_batter"] = pd.to_numeric(data["runs_batter"], errors="coerce")
    data["balls_faced"] = pd.to_numeric(data["balls_faced"], errors="coerce")
    profiles = (
        data.dropna(subset=["batter"])
        .groupby("batter")
        .agg(
            total_runs=("runs_batter", "sum"),
            total_balls=("balls_faced", "sum"),
            fours=("runs_batter", lambda values: (values == 4).sum()),
            sixes=("runs_batter", lambda values: (values == 6).sum()),
            dot_balls=(
                "runs_batter",
                lambda values: (
                    (data.loc[values.index, "balls_faced"] == 1) & (values == 0)
                ).sum(),
            ),
        )
        .reset_index()
    )
    profiles["strike_rate"] = (
        profiles["total_runs"] / profiles["total_balls"].replace(0, np.nan) * 100
    )
    profiles["boundary_percentage"] = (
        (profiles["fours"] + profiles["sixes"])
        / profiles["total_balls"].replace(0, np.nan)
        * 100
    )
    profiles["dot_ball_percentage"] = (
        profiles["dot_balls"] / profiles["total_balls"].replace(0, np.nan) * 100
    )
    profiles = profiles.dropna(subset=CLUSTER_FEATURES)
    return profiles.loc[profiles["total_balls"] >= 30].reset_index(drop=True)


def _preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )


def build_classifier(name: str) -> Pipeline:
    """Create a leakage-safe classification pipeline."""
    if name == "Logistic Regression":
        estimator = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    elif name == "Random Forest":
        estimator = RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    else:
        raise ValueError(f"Unknown classifier: {name}")

    return Pipeline(
        steps=[("preprocessor", _preprocessor()), ("model", estimator)]
    )


def build_regressor(name: str) -> Pipeline:
    """Create a leakage-safe regression pipeline."""
    if name == "Baseline (Mean)":
        estimator = DummyRegressor(strategy="mean")
    elif name == "Linear Regression":
        estimator = LinearRegression()
    elif name == "Decision Tree":
        estimator = DecisionTreeRegressor(
            max_depth=4,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
        )
    elif name == "Random Forest":
        estimator = RandomForestRegressor(
            n_estimators=200,
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    elif name == "Gradient Boosting":
        estimator = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
        )
    elif name == "Support Vector Regression":
        estimator = SVR(kernel="rbf", C=100, epsilon=5, gamma="scale")
    else:
        raise ValueError(f"Unknown regressor: {name}")

    return Pipeline(
        steps=[("preprocessor", _preprocessor()), ("model", estimator)]
    )


def _regression_metrics(
    actual: pd.Series, predicted: np.ndarray
) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def evaluate_regression(matches: pd.DataFrame) -> dict[str, object]:
    """Select by 2025 RMSE and evaluate regression models on 2026 once."""
    required = set(
        MATCH_FEATURES
        + ["second_innings_score", "season_start", "match_id"]
    )
    missing = required.difference(matches.columns)
    if missing:
        raise ValueError(f"Match table is missing columns: {sorted(missing)}")
    if matches["match_id"].duplicated().any():
        raise AssertionError("Rows must be split at the match level.")

    forbidden_features = {
        "match_id",
        "match_won_by",
        "chase_success",
        "second_innings_score",
        "second_innings_balls",
        "second_innings_wickets",
        "score_difference",
        "run_rate_difference",
    }
    if forbidden_features.intersection(MATCH_FEATURES):
        raise AssertionError("A target, identifier, or post-innings field is a predictor.")

    fit_data = matches[matches["season_start"] < 2025]
    validation_data = matches[matches["season_start"] == 2025]
    development_data = matches[matches["season_start"] < 2026]
    test_data = matches[matches["season_start"] == 2026]
    if any(part.empty for part in (fit_data, validation_data, development_data, test_data)):
        raise ValueError("Expected non-empty pre-2025, 2025, pre-2026, and 2026 splits.")
    if set(development_data["match_id"]).intersection(test_data["match_id"]):
        raise AssertionError("Training and test matches overlap.")
    if fit_data["season_start"].max() >= validation_data["season_start"].min():
        raise AssertionError("Validation must be later than the fitting seasons.")

    x_fit = fit_data[MATCH_FEATURES]
    y_fit = fit_data["second_innings_score"]
    x_validation = validation_data[MATCH_FEATURES]
    y_validation = validation_data["second_innings_score"]
    candidate_names = (
        "Baseline (Mean)",
        "Linear Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
        "Support Vector Regression",
    )

    validation_rows = []
    for name in candidate_names:
        model = build_regressor(name).fit(x_fit, y_fit)
        validation_rows.append(
            {
                "model": name,
                "n_matches": len(validation_data),
                **_regression_metrics(
                    y_validation, model.predict(x_validation)
                ),
            }
        )
    validation_metrics = pd.DataFrame(validation_rows).sort_values(
        ["rmse", "mae"], ignore_index=True
    )
    selected_name = str(validation_metrics.iloc[0]["model"])
    learned_metrics = validation_metrics[
        validation_metrics["model"] != "Baseline (Mean)"
    ]
    best_learned_name = str(learned_metrics.iloc[0]["model"])

    x_development = development_data[MATCH_FEATURES]
    y_development = development_data["second_innings_score"]
    x_test = test_data[MATCH_FEATURES]
    y_test = test_data["second_innings_score"]
    test_names = list(dict.fromkeys(
        ("Baseline (Mean)", selected_name, best_learned_name)
    ))
    test_rows = []
    best_learned_predictions = None
    for name in test_names:
        model = build_regressor(name).fit(x_development, y_development)
        predictions = model.predict(x_test)
        test_rows.append(
            {
                "model": name,
                "n_matches": len(test_data),
                **_regression_metrics(y_test, predictions),
            }
        )
        if name == best_learned_name:
            best_learned_predictions = predictions

    prediction_details = test_data[
        [
            "match_id",
            "season",
            "first_innings_team",
            "second_innings_team",
            "venue",
            "first_innings_score",
            "second_innings_score",
        ]
    ].copy()
    prediction_details["predicted_score"] = best_learned_predictions
    prediction_details["error"] = (
        prediction_details["second_innings_score"]
        - prediction_details["predicted_score"]
    )
    prediction_details["absolute_error"] = prediction_details["error"].abs()

    return {
        "validation_metrics": validation_metrics.reset_index(drop=True),
        "test_metrics": pd.DataFrame(test_rows),
        "test_prediction_details": prediction_details.reset_index(drop=True),
        "selected_model": selected_name,
        "best_learned_model": best_learned_name,
        "split_counts": {
            "fit_before_2025": len(fit_data),
            "validation_2025": len(validation_data),
            "development_before_2026": len(development_data),
            "test_2026": len(test_data),
        },
    }


def fit_deployment_regressor(
    matches: pd.DataFrame, selected_name: str
) -> Pipeline:
    """Fit the validation-selected learned regressor on all historical matches."""
    if selected_name == "Baseline (Mean)":
        raise ValueError("Choose a learned regressor for interactive estimates.")
    return build_regressor(selected_name).fit(
        matches[MATCH_FEATURES], matches["second_innings_score"]
    )


def _classification_metrics(
    estimator: Pipeline | DummyClassifier,
    features: pd.DataFrame,
    target: pd.Series,
) -> dict[str, float]:
    predictions = estimator.predict(features)
    probabilities = estimator.predict_proba(features)[:, 1]
    return {
        "accuracy": float(accuracy_score(target, predictions)),
        "macro_f1": float(f1_score(target, predictions, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(target, predictions)),
        "pr_auc": float(average_precision_score(target, probabilities)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
    }


def evaluate_classification(matches: pd.DataFrame) -> dict[str, object]:
    """Select on 2025 validation data and evaluate once on the 2026 holdout."""
    missing = set(MATCH_FEATURES + ["chase_success", "season_start", "match_id"])
    missing.difference_update(matches.columns)
    if missing:
        raise ValueError(f"Match table is missing columns: {sorted(missing)}")
    if set(MATCH_FEATURES).intersection(
        {
            "match_won_by",
            "second_innings_score",
            "score_difference",
            "run_rate_difference",
            "second_innings_balls",
        }
    ):
        raise AssertionError("A post-chase field was included as a predictor.")
    if matches["match_id"].duplicated().any():
        raise AssertionError("Rows must be split at the match level.")

    fit_data = matches[matches["season_start"] < 2025]
    validation_data = matches[matches["season_start"] == 2025]
    development_data = matches[matches["season_start"] < 2026]
    test_data = matches[matches["season_start"] == 2026]
    if any(part.empty for part in (fit_data, validation_data, development_data, test_data)):
        raise ValueError("Expected non-empty pre-2025, 2025, pre-2026, and 2026 splits.")
    if set(development_data["match_id"]).intersection(test_data["match_id"]):
        raise AssertionError("Training and test matches overlap.")
    if fit_data["season_start"].max() >= validation_data["season_start"].min():
        raise AssertionError("Validation must be later than the fitting seasons.")

    x_fit = fit_data[MATCH_FEATURES]
    y_fit = fit_data["chase_success"]
    x_validation = validation_data[MATCH_FEATURES]
    y_validation = validation_data["chase_success"]

    baseline = DummyClassifier(strategy="prior").fit(x_fit, y_fit)
    validation_rows = [
        {
            "model": "Baseline (prior)",
            "n_matches": len(validation_data),
            **_classification_metrics(baseline, x_validation, y_validation),
        }
    ]
    candidates: dict[str, Pipeline] = {}
    for name in ("Logistic Regression", "Random Forest"):
        model = build_classifier(name).fit(x_fit, y_fit)
        candidates[name] = model
        validation_rows.append(
            {
                "model": name,
                "n_matches": len(validation_data),
                **_classification_metrics(model, x_validation, y_validation),
            }
        )

    validation_metrics = pd.DataFrame(validation_rows).sort_values(
        "macro_f1", ascending=False
    )
    selected_name = max(
        candidates,
        key=lambda name: next(
            row["macro_f1"] for row in validation_rows if row["model"] == name
        ),
    )

    x_development = development_data[MATCH_FEATURES]
    y_development = development_data["chase_success"]
    x_test = test_data[MATCH_FEATURES]
    y_test = test_data["chase_success"]
    final_model = build_classifier(selected_name).fit(x_development, y_development)
    final_baseline = DummyClassifier(strategy="prior").fit(x_development, y_development)
    test_predictions = final_model.predict(x_test)
    test_probabilities = final_model.predict_proba(x_test)[:, 1]
    test_metrics = pd.DataFrame(
        [
            {
                "model": "Baseline (prior)",
                "n_matches": len(test_data),
                **_classification_metrics(final_baseline, x_test, y_test),
            },
            {
                "model": f"Selected: {selected_name}",
                "n_matches": len(test_data),
                **_classification_metrics(final_model, x_test, y_test),
            },
        ]
    )
    test_prediction_details = test_data[
        [
            "match_id",
            "season",
            "first_innings_team",
            "second_innings_team",
            "first_innings_score",
            "chase_success",
        ]
    ].copy()
    test_prediction_details["predicted_chase_success"] = test_predictions
    test_prediction_details["predicted_probability"] = test_probabilities
    test_prediction_details["misclassified"] = (
        test_prediction_details["chase_success"] != test_predictions
    )
    return {
        "validation_metrics": validation_metrics.reset_index(drop=True),
        "test_metrics": test_metrics,
        "test_prediction_details": test_prediction_details.reset_index(drop=True),
        "selected_model": selected_name,
        "final_model": final_model,
        "split_counts": {
            "fit_before_2025": len(fit_data),
            "validation_2025": len(validation_data),
            "development_before_2026": len(development_data),
            "test_2026": len(test_data),
        },
    }


def fit_deployment_classifier(
    matches: pd.DataFrame, selected_name: str
) -> Pipeline:
    """Fit the selected model on all decisive historical match outcomes."""
    return build_classifier(selected_name).fit(
        matches[MATCH_FEATURES], matches["chase_success"]
    )


def fit_player_clusterer(profiles: pd.DataFrame) -> Pipeline:
    """Fit the reproducible two-cluster player-profile pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clusterer",
                KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE),
            ),
        ]
    ).fit(profiles[CLUSTER_FEATURES])


def evaluate_clustering(
    profiles: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare two scaled clustering methods and return profiles and metrics."""
    if len(profiles) < 3:
        raise ValueError("At least three player profiles are required for clustering.")
    features = profiles[CLUSTER_FEATURES]

    kmeans = fit_player_clusterer(profiles)
    hierarchical = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clusterer", AgglomerativeClustering(n_clusters=2, linkage="ward")),
        ]
    )
    kmeans_labels = kmeans.fit_predict(features)
    hierarchical_labels = hierarchical.fit_predict(features)
    kmeans_scaled = kmeans.named_steps["scaler"].transform(features)
    hierarchical_scaled = hierarchical.named_steps["scaler"].transform(features)
    median_split = (
        features["strike_rate"] > features["strike_rate"].median()
    ).astype(int)
    if median_split.nunique() != 2:
        raise ValueError("Median strike-rate baseline did not produce two clusters.")

    metrics = pd.DataFrame(
        [
            {
                "method": "Baseline (median strike-rate split)",
                "silhouette": silhouette_score(kmeans_scaled, median_split),
            },
            {
                "method": "K-Means",
                "silhouette": silhouette_score(kmeans_scaled, kmeans_labels),
            },
            {
                "method": "Agglomerative (Ward)",
                "silhouette": silhouette_score(
                    hierarchical_scaled, hierarchical_labels
                ),
            },
        ]
    )
    clustered = profiles.copy()
    clustered["cluster"] = kmeans_labels
    mean_rates = clustered.groupby("cluster")["strike_rate"].mean()
    fast_cluster = int(mean_rates.idxmax())
    clustered["cluster_name"] = np.where(
        clustered["cluster"] == fast_cluster,
        "Higher-tempo",
        "Lower-tempo",
    )
    clustered["hierarchical_cluster"] = hierarchical_labels
    hierarchical_rates = clustered.groupby("hierarchical_cluster")["strike_rate"].mean()
    hierarchical_fast_cluster = int(hierarchical_rates.idxmax())
    clustered["hierarchical_cluster_name"] = np.where(
        clustered["hierarchical_cluster"] == hierarchical_fast_cluster,
        "Higher-tempo",
        "Lower-tempo",
    )
    return clustered, metrics
