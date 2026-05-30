# Traffic Accident Analysis and Severity Prediction

## Project Overview

This project analyzes the `US_Accidents_March23.csv` traffic accident dataset to identify accident hotspots, severity patterns, weather and lighting impacts, time-based accident trends, and major factors that influence accident severity. It also trains machine learning classifiers to predict accident severity and exports the best model as a reusable `joblib` artifact.

## Problem Statement

Traffic accidents are affected by location, time, weather, visibility, road infrastructure, and incident context. The goal is to turn raw accident records into actionable safety insights for transportation teams, city planners, insurance analysts, and public safety stakeholders.

## Dataset Information

- Source file used locally: `/Users/anaan/Downloads/US_Accidents_March23.csv`
- Project data link: `data/accidents.csv`
- Important fields: `Severity`, `Start_Time`, `End_Time`, `Start_Lat`, `Start_Lng`, `State`, `City`, weather variables, visibility, precipitation, lighting, and road-feature flags.
- Dataset limitation: this CSV does not include driver age, vehicle type, speed limit, rural/urban labels, or explicit road-surface conditions. The analysis uses transparent proxies such as weather category, precipitation, visibility, lighting, distance, and infrastructure flags.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Folium
- Plotly listed as an optional dependency
- Joblib

## Project Structure

```text
Traffic-Accident-Analysis/
├── data/
│   ├── accidents.csv
│   └── cleaned_accidents_sample.csv
├── charts/
│   ├── accident_trends.png
│   ├── severity_distribution.png
│   ├── weather_impact.png
│   ├── correlation_heatmap.png
│   └── other generated charts
├── maps/
│   ├── accident_hotspots.html
│   └── dangerous_intersections.html
├── models/
│   └── accident_severity_model.pkl
├── reports/
│   ├── analysis_summary.json
│   ├── automated_report.md
│   ├── feature_importance.csv
│   └── model_comparison.csv
├── traffic_accident_analysis.py
├── requirements.txt
└── README.md
```

## Data Cleaning Process

The script performs a complete cleaning workflow:

- Loads the large CSV with reproducible sampling by default.
- Checks dataset dimensions, first rows, last rows, and data types.
- Removes duplicate records.
- Standardizes text fields such as city, state, street, weather, wind direction, and lighting.
- Converts `Start_Time` and `End_Time` to datetime.
- Creates engineered time variables: hour, day of week, month, year, season, and time of day.
- Creates weather categories from detailed weather descriptions.
- Handles missing numeric values with median imputation.
- Handles missing categorical values with `Unknown`.
- Converts road-feature columns to boolean values.
- Detects and caps numeric outliers with 1st and 99th percentile winsorization.

## Exploratory Data Analysis

The analysis covers:

- Accident severity distribution
- Accident severity by weather category
- Road-feature and junction/control-type severity patterns
- Accidents by hour, day of week, month, and season
- Accident frequency by city and state
- Lighting condition patterns
- Duration and distance distributions
- Correlation matrix and pairplot

Generated PNG charts are saved automatically in `charts/`.

## Accident Hotspot Analysis

The project creates:

- `maps/accident_hotspots.html`: interactive Folium heatmap of accident density.
- `maps/dangerous_intersections.html`: clustered map of high-frequency city/street coordinate hotspots.
- `charts/geographic_density_heatmap.png`: static geographic density chart.

Hotspots are ranked by accident count and average severity in `reports/analysis_summary.json`.

## Machine Learning Methodology

Target variable:

- `Severity`

Features:

- Weather category
- State
- Source
- Wind direction
- Lighting variables
- Season and time of day
- Distance, temperature, wind chill, humidity, pressure, visibility, wind speed, precipitation
- Accident duration
- Road infrastructure flags such as junction, crossing, stop, traffic signal, bump, railway, and traffic calming

Models compared:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier

The workflow includes train-test split, preprocessing pipelines, one-hot encoding, scaling, cross-validation, model comparison, light hyperparameter tuning for tree models, confusion matrix generation, and feature importance extraction.

## Model Evaluation Metrics

The script reports:

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Confusion matrix
- ROC-AUC macro one-vs-rest when probabilities are available
- Cross-validation macro F1

Model comparison results are saved to `reports/model_comparison.csv`.

## Feature Importance Insights

Feature importance is extracted from the best model. Common influential factors may include distance impact, time variables, state/location signals, visibility, precipitation, weather category, lighting, and road-control features. The chart is saved as `charts/feature_importance.png`, and detailed values are saved to `reports/feature_importance.csv`.

## Key Findings

The final findings are generated from the actual dataset run and saved in:

- `reports/automated_report.md`
- `reports/analysis_summary.json`

Expected insight areas include peak accident hours, states and cities with high accident concentration, weather categories linked with higher severity, lighting-condition patterns, and road-feature severity differences.

## Business Recommendations

- Prioritize incident-response resources during peak accident hours.
- Monitor and improve high-frequency corridors and dangerous intersections.
- Use variable-message signs during rain, storm, snow, fog, and low-visibility conditions.
- Audit junctions and intersections where crash concentration and severity are high.
- Build recurring monthly dashboards for traffic safety trend monitoring.

## Conclusions

This project provides an end-to-end workflow for traffic accident analytics, from raw data cleaning to interactive maps and predictive modeling. It is designed for a GitHub portfolio, data analyst resume, internship applications, and LinkedIn project showcases.

## Future Improvements

- Add external speed-limit and road-surface datasets.
- Enrich locations with rural/urban classifications.
- Add vehicle and driver demographics if available from another source.
- Build a Streamlit dashboard for non-technical users.
- Add severity forecasting with time-series models.
- Use geospatial clustering such as DBSCAN or H3 indexing for better hotspot grouping.

## How to Run the Project

1. Create and activate a Python environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Confirm the CSV is available at `data/accidents.csv`. In this local project it points to `/Users/anaan/Downloads/US_Accidents_March23.csv`.

4. Run the default analysis on a reproducible sample.

```bash
python traffic_accident_analysis.py
```

5. Optional: run a smaller quick test.

```bash
python traffic_accident_analysis.py --sample-size 50000
```

6. Optional: run on the full dataset if your machine has enough memory.

```bash
python traffic_accident_analysis.py --full
```

## Portfolio Notes

For GitHub, avoid committing the full 2.8 GB CSV. Keep `data/accidents.csv` out of version control and document where to download or place the dataset. Commit the code, README, requirements, selected chart outputs, model summary files, and map screenshots or HTML files if size allows.
