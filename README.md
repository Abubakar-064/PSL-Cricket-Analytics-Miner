# 🏏 PSL Cricket Analytics Miner

**DS-311 Data Mining Semester Project | Fall 2026**  
**BS Artificial Intelligence | National University of Sciences and Technology (NUST)**

## 📌 Project Overview

The **PSL Cricket Analytics Miner** is a data mining project that analyzes ball-by-ball cricket data from the Pakistan Super League (PSL) to discover patterns in team performance, match outcomes, and player playing styles.

The project aims to investigate what separates winning and losing T20 innings and how data mining techniques can identify meaningful cricket performance patterns.

The project includes a reproducible analysis notebook and a standalone
Streamlit application. Python, Pandas, NumPy, Scikit-learn, Plotly, Matplotlib,
and Seaborn are used for data preparation, mining, evaluation, and
visualization.

## 🎯 Project Objectives

- Analyze PSL ball-by-ball cricket data.
- Assess data quality by identifying missing values, duplicates, inconsistencies, and potential outliers.
- Explore scoring patterns, wickets, innings phases, venues, and seasons.
- Investigate the relationship between winning the toss and winning the match.
- Develop batter profiles based on strike rate, boundary-ball percentage, and
  dot-ball percentage.
- Apply classification, regression, and clustering with time-based
  evaluation and simple baselines.
- Serve interactive analysis and predictions through a Streamlit dashboard.

## 📊 Dataset

**Dataset:** PSL Men's Ball-by-Ball Cricket Data  
**Source:** [Cricsheet](https://cricsheet.org/)  
**Format:** CSV  
**Unit of observation:** Individual ball-level records

The initial dataset contains:

- **83,799 rows**
- **64 columns**
- **357 unique matches**

These figures describe the initial dataset and should be updated if the dataset changes during preprocessing.

The dataset includes information about matches, innings, teams, batters, bowlers, runs, wickets, venues, seasons, toss decisions, and match results.

The CSV is not included in this repository. Before redistributing it, confirm
the license and notices for the exact Cricsheet source archive. The Streamlit
app can load the CSV locally or accept a compatible PSL ball-by-ball CSV
through its sidebar uploader.

## 🧹 Week 7 — M1: Data Quality and Exploratory Data Analysis

The first milestone focuses on understanding and validating the dataset before applying data mining techniques.

### Data Quality Assessment

- Dataset structure, dimensions, and data types
- Data dictionary generation
- Missing-value analysis
- Exact duplicate detection
- Repeated delivery-key investigation
- Data consistency checks
- IQR-based potential outlier detection
- Conservative data cleaning and export

### Exploratory Data Analysis (EDA)

- Match counts by season
- Run distributions at delivery level
- Dismissal-type analysis
- Innings-level runs, legal balls, wickets, and run rate
- Powerplay, middle-over, and death-over analysis
- Venue and season comparisons
- Numeric correlation heatmap
- Hypothesis testing for the association between toss victory and match victory

Statistical outliers are investigated rather than automatically removed because unusual scoring events may be legitimate cricket outcomes.

## 💻 Google Colab Notebook

Run and explore the project notebook in Google Colab:

**[Open PSL Cricket Analytics Miner — Google Colab](https://colab.research.google.com/drive/1cmduQEFCmPGodSSK-MfFHuBBVX5SFtip#scrollTo=MdIZFH4Ywmzo)**

### How to Run

1. Open the Google Colab notebook using the link above.
2. Sign in to your Google account.
3. Run the notebook cells sequentially from top to bottom.
4. Upload `psl_male_ball_by_ball.csv` when prompted.
5. Review the generated data-quality reports and EDA visualizations.
6. Download the exported reports and cleaned dataset when the notebook finishes.

The notebook requires the dataset to be uploaded separately unless it is already available in your Google Drive or notebook environment.

## 🖥️ Run the Streamlit App

Install the dependencies and start the app from the repository folder:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

By default, the app looks for `psl_male_ball_by_ball.csv` beside `app.py`.
Because the dataset is not included here, upload a compatible PSL ball-by-ball
CSV using the sidebar when prompted. Arbitrary CSV schemas are not supported.

The app includes:

- **Patterns dashboard:** team and season scoring patterns plus batter-cluster
  summaries and visualizations.
- **Chase classification:** estimate chase-win probability from first-innings
  features.
- **Score regression:** estimate a second-innings total from first-innings
  features using the best learned regressor. The evaluation tab also shows
  that the mean baseline was selected by validation RMSE; the interactive
  learned-model result is exploratory.
- **Player clustering:** assign an input batting profile to a K-Means cluster,
  show cluster averages, and plot the input against historical profiles.
- **Evaluation:** season-based validation/test results, regression errors,
  clustering silhouette comparison, and leakage controls.

Predictions are estimates from historical data, not guarantees or betting
recommendations.

## 🛠️ Technologies Used

- **Python** — Main programming language
- **Pandas** — Data manipulation and analysis
- **NumPy** — Numerical operations
- **Matplotlib** — Data visualization
- **Seaborn** — Statistical visualization
- **SciPy** — Statistical hypothesis testing
- **Google Colab** — Cloud-based notebook environment
- **Scikit-learn** — Preprocessing pipelines, classification, regression, and
  clustering
- **Plotly** — Interactive Streamlit charts
- **Streamlit** — Interactive application

## 🗂️ Expected Project Outputs

The M1 notebook generates CSV reports, including:

- `psl_data_dictionary.csv`
- `psl_missing_values_report.csv`
- `psl_duplicate_report.csv`
- `psl_consistency_report.csv`
- `psl_outlier_report.csv`
- `psl_cleaned_ball_by_ball.csv`
- `psl_innings_statistics.csv`
- `psl_season_eda.csv`
- `psl_correlation_matrix.csv`
- `psl_final_quality_summary.csv`

These files are packaged into `PSL_M1_Data_Quality_and_EDA.zip`.

## 🔬 Mining Methods and Evaluation

### Chase-success classification

The target is whether the chasing team won. Candidate models are a
prior-probability baseline, Logistic Regression, and Random Forest. Training
uses seasons before 2025, 2025 is used for model selection, and 2026 is held
out for final evaluation. Only first-innings predictors are used; match
identifiers, match outcomes, and second-innings information are excluded.
Imputation, scaling, and one-hot encoding are fit inside scikit-learn
pipelines.

### Second-innings score regression

The target is the second-innings total. A mean baseline and learned regressors
are compared using 2025 validation RMSE, then evaluated on 2026. The mean
baseline is the validation-selected model; the app's input-responsive learned
prediction is clearly presented as exploratory.

### Batter-profile clustering

K-Means and Ward hierarchical clustering are compared with a median-strike-rate
split baseline using silhouette scores. The app uses K-Means to assign a new
profile and labels groups by their average strike rate. These descriptive
clusters are not player-quality rankings.

Association-rule mining is not implemented in the current project version.

### Current measured results

On the 43-match 2026 classification holdout, Logistic Regression achieved
macro-F1 0.697 versus 0.394 for the prior baseline. For regression, the
validation-selected mean baseline achieved 2026 MAE 29.65 and RMSE 35.64; the
best learned model by 2025 validation, Gradient Boosting, achieved 2026 MAE
24.41 and RMSE 33.28. Treat these single-season results cautiously. The
clustering silhouette scores are 0.360 for the simple baseline, 0.448 for
K-Means, and 0.469 for Ward.

## 🚀 Deploy to Streamlit Community Cloud

1. Push this repository to GitHub with `app.py`, `psl_project.py`, and
   `requirements.txt` at the repository root.
2. Confirm dataset redistribution rights before committing any CSV. The app
   works without a bundled dataset by using the sidebar uploader.
3. Sign in to Streamlit Community Cloud using GitHub and create an app from
   this repository.
4. Select the `main` branch and set the app file to `app.py`.
5. Deploy, open the generated URL, and test the dashboard and prediction tabs.

**Public app URL:** Not deployed yet.

## 📚 Academic Context

This project is part of the **DS-311 Data Mining** semester project at the National University of Sciences and Technology (NUST), Pakistan.

The work follows the course project's requirements for data acquisition, data-quality assessment, exploratory analysis, data transformation, mining techniques, evaluation, interpretation, and an interactive application.

## 👨‍🎓 Author

**Muhammad Abubakar**

**Muhammad Idrees**

**Eshal Danish**

BS Artificial Intelligence  
National University of Sciences and Technology (NUST), Pakistan  
Course: DS-311 Data Mining  
Semester: Fall 2026

## 📄 Data Source and Attribution

Cricket data is sourced from [Cricsheet](https://cricsheet.org/). Cricsheet's
[licensing page](https://cricsheet.org/licensing/) describes the applicable
licenses, but the exact downloaded archive and its notices must be confirmed
before redistribution. The CSV is intentionally not committed here.

## ⚠️ Limitations

- Data-quality issues may affect individual analyses.
- Statistical associations do not establish causation.
- The 2026 classification holdout contains only 43 decisive matches, so its
  metrics are uncertain and may not generalize to future seasons.
- Player comparisons depend on sample size, playing role, season, and match
  conditions. Clusters are descriptive, not quality labels.
- Super overs, shortened matches, and no-result matches require special handling.
- The regression baseline is selected by validation even though the learned
  model has a better score on the small 2026 holdout; do not tune model choice
  using the holdout.
- Machine learning results must be evaluated using appropriate splits and
  checks for target leakage.

---

*This repository documents the development of a cricket analytics solution using data mining techniques for academic purposes.*
