"""Streamlit dashboard and interactive interface for PSL cricket analytics."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from psl_project import (
    CLUSTER_FEATURES,
    MATCH_FEATURES,
    build_match_table,
    build_player_profiles,
    evaluate_classification,
    evaluate_clustering,
    evaluate_regression,
    fit_deployment_classifier,
    fit_deployment_regressor,
    fit_player_clusterer,
    load_deliveries,
)

DEFAULT_DATASET = Path(__file__).with_name("psl_male_ball_by_ball.csv")

st.set_page_config(
    page_title="PSL Cricket Analytics",
    page_icon="🏏",
    layout="wide",
)


def _build_assets(deliveries: pd.DataFrame) -> dict[str, object]:
    matches = build_match_table(deliveries)
    regression_matches = build_match_table(
        deliveries, include_non_decisive=True
    )
    classification = evaluate_classification(matches)
    regression = evaluate_regression(regression_matches)
    deployed_classifier = fit_deployment_classifier(
        matches, classification["selected_model"]
    )
    deployed_regressor = fit_deployment_regressor(
        regression_matches, regression["best_learned_model"]
    )
    profiles = build_player_profiles(deliveries)
    clustered_profiles, cluster_metrics = evaluate_clustering(profiles)
    clusterer = fit_player_clusterer(profiles)
    return {
        "deliveries": deliveries,
        "matches": matches,
        "classification": classification,
        "classifier": deployed_classifier,
        "regression": regression,
        "regressor": deployed_regressor,
        "profiles": clustered_profiles,
        "cluster_metrics": cluster_metrics,
        "clusterer": clusterer,
    }


@st.cache_resource(show_spinner="Preparing the PSL models and dashboard...")
def _assets_for_file(path: str, modified_time: float) -> dict[str, object]:
    del modified_time
    return _build_assets(load_deliveries(path))


@st.cache_resource(show_spinner="Preparing the uploaded dataset...")
def _assets_for_upload(file_bytes: bytes) -> dict[str, object]:
    deliveries = pd.read_csv(BytesIO(file_bytes), low_memory=False)
    return _build_assets(deliveries)


def _match_feature_row(
    batting_team: str,
    chasing_team: str,
    venue: str,
    score: int,
    legal_balls: int,
    wickets: int,
    fours: int,
    sixes: int,
    dot_balls: int,
    powerplay_runs: int,
    middle_runs: int,
    death_runs: int,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "first_innings_team": batting_team,
                "second_innings_team": chasing_team,
                "venue": venue,
                "first_innings_score": score,
                "first_innings_balls": legal_balls,
                "first_innings_wickets": wickets,
                "first_innings_run_rate": score * 6 / legal_balls,
                "first_innings_fours": fours,
                "first_innings_sixes": sixes,
                "first_innings_dot_balls": dot_balls,
                "first_innings_powerplay_runs": powerplay_runs,
                "first_innings_middle_runs": middle_runs,
                "first_innings_death_runs": death_runs,
            }
        ],
        columns=MATCH_FEATURES,
    )


st.title("🏏 PSL Cricket Analytics")
st.caption(
    "Historical match patterns, leakage-aware evaluation, and interactive "
    "cricket predictions."
)

uploaded_file = st.sidebar.file_uploader(
    "Use another PSL ball-by-ball CSV",
    type=["csv"],
    help="By default, the app reads psl_male_ball_by_ball.csv beside app.py.",
)

try:
    if uploaded_file is not None:
        assets = _assets_for_upload(uploaded_file.getvalue())
        dataset_label = uploaded_file.name
    elif DEFAULT_DATASET.is_file():
        assets = _assets_for_file(
            str(DEFAULT_DATASET), DEFAULT_DATASET.stat().st_mtime
        )
        dataset_label = DEFAULT_DATASET.name
    else:
        st.info(
            "Place psl_male_ball_by_ball.csv beside app.py or upload a CSV "
            "using the sidebar."
        )
        st.stop()
except (FileNotFoundError, ValueError, KeyError) as error:
    st.error(f"Could not prepare the dataset: {error}")
    st.stop()

deliveries = assets["deliveries"]
matches = assets["matches"]
classification = assets["classification"]
regression = assets["regression"]
profiles = assets["profiles"]

tabs = st.tabs(
    [
        "Patterns dashboard",
        "Try a chase prediction",
        "Try score regression",
        "Try player clustering",
        "Evaluation",
    ]
)

with tabs[0]:
    total_matches = matches["match_id"].nunique()
    total_players = profiles["batter"].nunique()
    left, middle, right, last = st.columns(4)
    left.metric("Deliveries", f"{len(deliveries):,}")
    middle.metric("Decisive matches", f"{total_matches:,}")
    right.metric("Profiled batters", f"{total_players:,}")
    last.metric(
        "2026 held-out matches",
        str(classification["split_counts"]["test_2026"]),
    )

    st.caption(f"Dataset: {dataset_label}")
    first, second = st.columns(2)
    with first:
        st.subheader("First-innings runs by team")
        team_runs = (
            matches.groupby("first_innings_team", as_index=False)[
                "first_innings_score"
            ]
            .sum()
            .sort_values("first_innings_score", ascending=False)
        )
        fig = px.bar(
            team_runs,
            x="first_innings_team",
            y="first_innings_score",
            color="first_innings_score",
            labels={
                "first_innings_team": "Team",
                "first_innings_score": "Runs",
            },
        )
        st.plotly_chart(fig, width="stretch")

    with second:
        st.subheader("Average first-innings score by season")
        season_scores = (
            matches.groupby("season_start", as_index=False)["first_innings_score"]
            .mean()
            .sort_values("season_start")
        )
        fig = px.line(
            season_scores,
            x="season_start",
            y="first_innings_score",
            markers=True,
            labels={
                "season_start": "Season starting year",
                "first_innings_score": "Average runs",
            },
        )
        st.plotly_chart(fig, width="stretch")

    st.subheader("Batting-profile clusters")
    cluster_summary = (
        profiles.groupby("cluster_name", as_index=False)
        .agg(
            players=("batter", "count"),
            strike_rate=("strike_rate", "mean"),
            boundary_percentage=("boundary_percentage", "mean"),
            dot_ball_percentage=("dot_ball_percentage", "mean"),
        )
        .round(2)
    )
    st.dataframe(cluster_summary, width="stretch", hide_index=True)
    fig = px.scatter(
        profiles,
        x="boundary_percentage",
        y="strike_rate",
        color="cluster_name",
        hover_name="batter",
        hover_data=["dot_ball_percentage", "total_balls"],
        labels={
            "boundary_percentage": "Boundary balls (%)",
            "strike_rate": "Strike rate",
        },
    )
    st.plotly_chart(fig, width="stretch")

with tabs[1]:
    st.subheader("Estimate chase success from first-innings information")
    st.write(
        "Enter values available after the first innings. The model predicts "
        "whether the chasing team wins; it does not use second-innings data."
    )
    teams = sorted(
        set(matches["first_innings_team"].dropna())
        | set(matches["second_innings_team"].dropna())
    )
    venues = sorted(matches["venue"].dropna().astype(str).unique())

    with st.form("chase_prediction"):
        col_a, col_b = st.columns(2)
        with col_a:
            batting_team = st.selectbox("Team batting first", teams)
            default_bowling_index = 1 if len(teams) > 1 else 0
            bowling_team = st.selectbox(
                "Team chasing", teams, index=default_bowling_index
            )
            venue = st.selectbox("Venue", venues)
            score = st.number_input("First-innings score", 0, 300, 160, 1)
            legal_balls = st.number_input("Legal balls", 1, 120, 120, 1)
            wickets = st.number_input("Wickets lost", 0, 10, 5, 1)
        with col_b:
            fours = st.number_input("Fours", 0, 60, 15, 1)
            sixes = st.number_input("Sixes", 0, 30, 7, 1)
            dot_balls = st.number_input("Dot balls", 0, 120, 35, 1)
            powerplay_runs = st.number_input("Powerplay runs", 0, 100, 45, 1)
            middle_runs = st.number_input("Middle-overs runs", 0, 200, 70, 1)
            death_runs = st.number_input("Death-overs runs", 0, 200, 45, 1)
        submitted = st.form_submit_button("Estimate chase outcome")

    if submitted:
        if batting_team == bowling_team:
            st.error("Choose different teams for the two innings.")
        else:
            prediction_input = _match_feature_row(
                batting_team,
                bowling_team,
                venue,
                score,
                legal_balls,
                wickets,
                fours,
                sixes,
                dot_balls,
                powerplay_runs,
                middle_runs,
                death_runs,
            )
            probability = assets["classifier"].predict_proba(prediction_input)[0, 1]
            st.metric("Estimated chase-success probability", f"{probability:.1%}")
            st.caption(
                "This is a historical-data model estimate, not a guarantee or "
                "a betting recommendation."
            )

with tabs[2]:
    st.subheader("Estimate the second-innings total")
    st.write(
        "Enter the first-innings information to estimate the chasing team's "
        "final score. The model does not use second-innings data."
    )
    st.caption(
        "The mean baseline was best by 2025 validation RMSE. The interactive "
        "estimate uses the best learned regressor for an input-responsive "
        "demonstration; compare it with the baseline results below."
    )
    regression_metrics = regression["validation_metrics"]
    baseline_row = regression_metrics.loc[
        regression_metrics["model"] == "Baseline (Mean)"
    ].iloc[0]
    learned_row = regression_metrics.loc[
        regression_metrics["model"] == regression["best_learned_model"]
    ].iloc[0]
    baseline_col, learned_col = st.columns(2)
    baseline_col.metric(
        "2025 validation baseline RMSE", f"{baseline_row['rmse']:.2f} runs"
    )
    learned_col.metric(
        f"Best learned model: {regression['best_learned_model']}",
        f"{learned_row['rmse']:.2f} runs RMSE",
    )

    teams = sorted(
        set(matches["first_innings_team"].dropna())
        | set(matches["second_innings_team"].dropna())
    )
    venues = sorted(matches["venue"].dropna().astype(str).unique())
    with st.form("score_regression"):
        col_a, col_b = st.columns(2)
        with col_a:
            batting_team = st.selectbox("Team batting first", teams, key="reg_batting")
            default_chasing_index = 1 if len(teams) > 1 else 0
            chasing_team = st.selectbox(
                "Team chasing", teams, index=default_chasing_index, key="reg_chasing"
            )
            venue = st.selectbox("Venue", venues, key="reg_venue")
            score = st.number_input(
                "First-innings score", 0, 300, 160, 1, key="reg_score"
            )
            legal_balls = st.number_input(
                "Legal balls", 1, 120, 120, 1, key="reg_balls"
            )
            wickets = st.number_input(
                "Wickets lost", 0, 10, 5, 1, key="reg_wickets"
            )
        with col_b:
            fours = st.number_input("Fours", 0, 60, 15, 1, key="reg_fours")
            sixes = st.number_input("Sixes", 0, 30, 7, 1, key="reg_sixes")
            dot_balls = st.number_input(
                "Dot balls", 0, 120, 35, 1, key="reg_dots"
            )
            powerplay_runs = st.number_input(
                "Powerplay runs", 0, 100, 45, 1, key="reg_powerplay"
            )
            middle_runs = st.number_input(
                "Middle-overs runs", 0, 200, 70, 1, key="reg_middle"
            )
            death_runs = st.number_input(
                "Death-overs runs", 0, 200, 45, 1, key="reg_death"
            )
        submitted = st.form_submit_button("Estimate second-innings score")

    if submitted:
        if batting_team == chasing_team:
            st.error("Choose different teams for the two innings.")
        else:
            prediction_input = _match_feature_row(
                batting_team,
                chasing_team,
                venue,
                score,
                legal_balls,
                wickets,
                fours,
                sixes,
                dot_balls,
                powerplay_runs,
                middle_runs,
                death_runs,
            )
            estimated_score = assets["regressor"].predict(prediction_input)[0]
            st.metric("Estimated second-innings score", f"{estimated_score:.1f} runs")
            st.caption(
                "This is an experimental estimate from historical matches, not "
                "a guarantee. First-innings data alone limits score accuracy."
            )

with tabs[3]:
    st.subheader("Assign a batting profile to a cluster")
    st.write(
        "Change the batting statistics to see the profile cluster predicted "
        "by the fitted K-Means pipeline."
    )
    col_a, col_b, col_c = st.columns(3)
    strike_rate = col_a.number_input(
        "Strike rate", min_value=0.0, max_value=300.0, value=130.0, step=1.0
    )
    boundary_percentage = col_b.number_input(
        "Boundary balls (%)",
        min_value=0.0,
        max_value=100.0,
        value=15.0,
        step=1.0,
    )
    dot_ball_percentage = col_c.number_input(
        "Dot balls (%)",
        min_value=0.0,
        max_value=100.0,
        value=40.0,
        step=1.0,
    )
    profile_input = pd.DataFrame(
        [
            {
                "strike_rate": strike_rate,
                "boundary_percentage": boundary_percentage,
                "dot_ball_percentage": dot_ball_percentage,
            }
        ],
        columns=CLUSTER_FEATURES,
    )
    cluster_id = int(assets["clusterer"].predict(profile_input)[0])
    cluster_means = profiles.groupby("cluster")["strike_rate"].mean()
    faster_cluster = int(cluster_means.idxmax())
    cluster_name = "Higher-tempo" if cluster_id == faster_cluster else "Lower-tempo"
    st.metric("Predicted profile", cluster_name)
    assigned_profiles = profiles.loc[profiles["cluster_name"] == cluster_name]
    cluster_mean = assigned_profiles[CLUSTER_FEATURES].mean()
    st.write(
        f"This cluster contains {len(assigned_profiles)} profiled batters. "
        "The values below are its historical averages; they explain the group "
        "label, not a player-quality rating."
    )
    metric_cols = st.columns(3)
    metric_labels = (
        ("strike_rate", "Cluster average strike rate", ""),
        ("boundary_percentage", "Cluster average boundary balls", "%"),
        ("dot_ball_percentage", "Cluster average dot balls", "%"),
    )
    for column, (feature, label, suffix) in zip(metric_cols, metric_labels):
        column.metric(label, f"{cluster_mean[feature]:.1f}{suffix}")

    cluster_plot = px.scatter(
        profiles,
        x="boundary_percentage",
        y="strike_rate",
        color="cluster_name",
        hover_name="batter",
        labels={
            "boundary_percentage": "Boundary balls (%)",
            "strike_rate": "Strike rate",
        },
        title="Entered profile compared with historical batters",
    )
    cluster_plot.add_scatter(
        x=[boundary_percentage],
        y=[strike_rate],
        mode="markers",
        marker={"symbol": "star", "size": 20, "color": "black"},
        name="Your input",
    )
    st.plotly_chart(cluster_plot, width="stretch")

with tabs[4]:
    st.subheader("Classification evaluation")
    st.write(
        "Candidate models are selected using 2025 validation data. The 2026 "
        "season is kept as a later-season test set."
    )
    st.caption(f"Selected model: {classification['selected_model']}")
    st.write("Validation comparison")
    st.dataframe(
        classification["validation_metrics"].round(3),
        width="stretch",
        hide_index=True,
    )
    st.write("Final 2026 test comparison")
    st.dataframe(
        classification["test_metrics"].round(3),
        width="stretch",
        hide_index=True,
    )
    st.subheader("2026 misclassified matches")
    st.dataframe(
        classification["test_prediction_details"]
        .query("misclassified")
        .drop(columns=["misclassified"])
        .round(3),
        width="stretch",
        hide_index=True,
    )
    st.write("Clustering comparison (silhouette)")
    st.dataframe(
        assets["cluster_metrics"].round(3),
        width="stretch",
        hide_index=True,
    )
    st.info(
        "Leakage controls: match-level split by season; first-innings predictors "
        "only; encoding and scaling are fitted inside each training pipeline. "
        "For final test evaluation, models are fitted only before 2026. After "
        "evaluation, deployment models are refit on all available labeled "
        "history: decisive matches for classification and complete two-innings "
        "matches for regression."
    )
    st.subheader("Second-innings score regression")
    st.write(
        "Regressors are selected by 2025 validation RMSE and tested on the "
        "later 2026 season. Lower MAE/RMSE is better; R² can be negative when "
        "a model performs worse than predicting the test-set mean."
    )
    st.caption(
        f"Best overall by validation RMSE: {regression['selected_model']}. "
        f"Best learned model for the interactive panel: "
        f"{regression['best_learned_model']}."
    )
    st.write("2025 validation comparison")
    st.dataframe(
        regression["validation_metrics"].round(3),
        width="stretch",
        hide_index=True,
    )
    st.write("2026 held-out comparison")
    st.dataframe(
        regression["test_metrics"].round(3),
        width="stretch",
        hide_index=True,
    )
    st.write("Largest 2026 errors for the interactive learned model")
    st.dataframe(
        regression["test_prediction_details"]
        .nlargest(5, "absolute_error")
        .round(2),
        width="stretch",
        hide_index=True,
    )
