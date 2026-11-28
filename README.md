# Enterprise Cloud Warehouse Intelligence

**A synthetic-data decision-support prototype for cloud data warehouse cost and performance optimization.**

[![Live App](https://img.shields.io/badge/Live%20App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://enterprise-cloud-warehouse-intelligence-2b5azagw2n6tccouqy6uk.streamlit.app/)
[![Source Code](https://img.shields.io/badge/Source-GitHub-181717?logo=github&logoColor=white)](https://github.com/praneeth52489/enterprise-cloud-warehouse-intelligence)

> **Important scope note:** This project uses synthetic data and modeled cost assumptions. It is an academic decision-support prototype, not a production monitoring service, automated warehouse controller, or evidence of realized cloud-cost savings. Model results describe performance on the supplied synthetic dataset and should not be interpreted as demonstrated performance on a live enterprise platform.

## Live application

Explore the deployed application:

**[Open Enterprise Cloud Warehouse Intelligence](https://enterprise-cloud-warehouse-intelligence-2b5azagw2n6tccouqy6uk.streamlit.app/)**

The source code and project artifacts are available in this repository:

**[GitHub repository](https://github.com/praneeth52489/enterprise-cloud-warehouse-intelligence)**

## Project overview

Cloud data warehouse teams must balance query responsiveness, service-level objectives (SLAs), workload demand, and compute expenditure. This project explores how historical workload and warehouse decision-window data can support decisions about queue-demand risk, warehouse capacity, and workload scheduling.

### Research question

How can historical cloud data warehouse workload, query latency, resource utilization, and cost data be used to predict upcoming queue demand and inform virtual warehouse scaling and workload scheduling decisions that seek to reduce compute costs while maintaining acceptable query latency and SLA performance?

The prototype brings together dimensional data, warehouse decision-window outcomes, predictive models, validation evidence, and an interactive Streamlit interface. Its purpose is to demonstrate an analytical workflow and make assumptions visible—not to automatically change cloud warehouse settings.

## Application features

The Streamlit application contains five pages:

1. **Executive Overview** — summarizes query volume, decision-window coverage, queue latency, SLA-breach counts, and modeled operating cost for the selected warehouse scope and date range.
2. **Warehouse & Workload Intelligence** — explores warehouse-level performance, workload and department query patterns, query wait and execution distributions, and selected 15-minute operating windows.
3. **Decision Intelligence** — uses saved predictions from the chronological final-test period and transparent screening rules to surface historical windows for investigation. It is not a live forecast or an automatic optimizer.
4. **Model Intelligence & Validation** — presents candidate-model comparisons, final-test error metrics, predictor-importance results, and warehouse-level error summaries.
5. **Data Quality & Assumptions** — documents structural checks, feature-engineering decisions, dataset coverage, assumptions, and known limitations.

The global warehouse and simulation-date filters are shared across the application. The warehouse-specific views allow an individual warehouse to be examined, while the all-warehouse scope supports enterprise-wide summaries.

## Dataset

The published application uses a synthetic, 90-day dataset covering **October 1 through December 29, 2026 (UTC)**.

| Data component | Records | Description |
|---|---:|---|
| Query execution fact | 300,000 | Reduced sample of synthetic query execution records |
| Warehouse decision-window fact | 43,200 | 15-minute operating windows across five warehouses |
| Corrected model-feature table | 43,200 | Point-in-time and operational predictors used by the model workflow |
| Warehouse dimension | 5 | Warehouse identifiers and descriptive attributes |
| User/department dimension | — | Department lookup data |
| Workload-category dimension | — | Workload-category lookup data |

The 43,200 decision-window rows represent 90 days × 96 fifteen-minute windows per day × 5 warehouses. The query execution file is a reduced sample; it is not the complete original query-event population. The sample contains query records in 35,746 decision windows. The remaining 7,454 windows are retained in the decision-window fact and may still contain modeled window-level cost and outcome values.

### Cost and SLA assumptions

The synthetic simulation uses the following modeled assumptions:

- Credit unit price: **$3.50 per credit**.
- Modeled SLA-breach penalty: **$25 per breach event**.
- Query-level SLA thresholds: Interactive BI **2,000 ms**, Ad-hoc Analytics **10,000 ms**, and Batch ETL **300,000 ms**.

These are simulation assumptions, not verified cloud-provider prices, contractual SLAs, or invoice-level charges.

### Important data-grain note

The query-level `credits_consumed` field in the reduced query sample is a **modeled allocation proxy** distributed among sampled queries in proportion to execution duration. It is not independently measured per-query billing. The complete warehouse decision-window fact is the authoritative source for window-level compute cost and total operating-cost analysis. Window outcomes were retained from the original simulation and were not recomputed from the reduced query sample.

## Modeling and validation

The project models three decision-support targets at the warehouse decision-window level:

- **P95 queue latency** — modeled queue-wait outcome for a 15-minute warehouse window.
- **SLA-breach count** — modeled number of breach events within a window.
- **Compute cost** — modeled compute expenditure for a window.

The validation workflow uses chronological training, validation, and final-test periods (60% / 20% / 20%). Candidate models are compared using validation mean absolute error (MAE); the selected model is then evaluated on the final-test period. The final-test period is not used for candidate selection.

### Selected-model final-test results

The current application reports the following final-test metrics for the selected model configuration:

| Target | MAE | RMSE | R² |
|---|---:|---:|---:|
| P95 queue latency | 1.48 min | 6.72 min | 0.9975 |
| SLA-breach count | 0.591 events/window | 4.284 events/window | 0.8803 |
| Compute cost | $0.386/window | $2.866/window | 0.9603 |

These values are results on held-out synthetic test windows. They are not guarantees of future accuracy, and they do not establish performance on real warehouse workloads.

### Feature-engineering note

The original `pit_rolling_p95_queue_ms_t0` field was found to be target-identical in the initial feature table. The modeling/validation workflow rebuilds the feature using outcomes from the prior four completed decision windows. This corrected predictor is a **four-window historical mean proxy**; it is not a true query-event-level rolling P95 computed from all query events.

## Known limitations and interpretation guidance

- **Synthetic data only.** No live warehouse telemetry or production customer data is used.
- **ETL queue magnitudes need plausibility review.** The synthetic Batch ETL warehouse has unusually large modeled queue-latency values. These influence enterprise-wide summaries and must not be treated as realistic production benchmarks without further investigation.
- **The query table is sampled.** Query-level workload charts describe the available 300,000-record sample. The decision-window fact remains the complete source for window-level outcomes.
- **Costs are modeled.** Credit pricing, allocation, and SLA penalties are assumptions; reported totals are not verified invoices or realized savings.
- **Predictions are not causal.** A model prediction or a rule-based investigation priority does not show that changing a warehouse setting would cause a specific improvement or saving.
- **Screening thresholds are comparative.** Relative queue and cost flags help prioritize historical windows for review; they are not additional contractual SLA definitions or calibrated breach probabilities.
- **Operational availability must be confirmed.** The point-in-time predictors and action/configuration fields would need validation against the information genuinely available to an operating platform at decision time.
- **The synthetic generator is not included in the current published project structure.** The repository contains the dataset, analysis notebooks, pipeline code, validation outputs, and application, but should not be treated as a complete reproducible data-generation package.

## Technology stack

- Python 3.12
- Streamlit
- pandas and NumPy
- scikit-learn
- joblib
- Jupyter notebooks for analysis and validation
- Git and Git LFS for source and larger project artifacts
- Streamlit Community Cloud for application hosting

## Repository structure

```text
.
├── .streamlit/
│   └── config.toml                      # Streamlit theme and server settings
├── app/
│   └── streamlit_app.py                 # Main five-page Streamlit application
├── data/
│   ├── dim_user_department.csv
│   ├── dim_warehouse.csv
│   ├── dim_workload_category.csv
│   ├── fact_query_execution.csv
│   └── fact_warehouse_decision_window.csv
├── notebooks/
│   ├── dataset_audit_validation_cleaning.ipynb
│   └── model_insights_scenario_analysis.ipynb
├── results/
│   ├── model_features.csv
│   ├── training_pipeline_evaluation.csv
│   ├── training_pipeline_predictor_importance.csv
│   ├── training_pipeline_report.json
│   ├── synthetic_assumption_sensitivity_results.csv
│   ├── synthetic_assumption_sensitivity_summary.json
│   └── historical/                       # Earlier training-pipeline artifacts
├── src/
│   ├── model_training_pipeline.py
│   ├── model_validation.py
│   └── sensitivity_analysis.py
├── validation/
│   ├── documents/                        # Validation memo and matrix
│   ├── results/                          # Model comparisons, test errors, summaries, models
│   ├── README.md
│   └── model_validation_run_log.txt
├── requirements.txt                      # Streamlit deployment dependencies
├── requirements-dev-full.txt             # Broader development/notebook dependencies
└── README.md
```

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/praneeth52489/enterprise-cloud-warehouse-intelligence.git
cd enterprise-cloud-warehouse-intelligence
```

### 2. Create and activate a Python 3.12 virtual environment

On macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install application dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For notebook and broader development work, install the additional packages from:

```bash
pip install -r requirements-dev-full.txt
```

### 4. Start the Streamlit application

Run this command from the repository root:

```bash
python -m streamlit run app/streamlit_app.py
```

Streamlit will print a local URL (typically `http://localhost:8501`) to open in a browser.

## Deployment

The application is deployed using Streamlit Community Cloud and connected to this public GitHub repository.

- **Repository:** [praneeth52489/enterprise-cloud-warehouse-intelligence](https://github.com/praneeth52489/enterprise-cloud-warehouse-intelligence)
- **Branch:** `main`
- **App entry point:** `app/streamlit_app.py`
- **Deployment dependency file:** `requirements.txt`
- **Live application:** [enterprise-cloud-warehouse-intelligence](https://enterprise-cloud-warehouse-intelligence-2b5azagw2n6tccouqy6uk.streamlit.app/)

Changes pushed to the configured GitHub branch can trigger an application redeployment. Keep the deployment dependency file focused on packages required by the app; use `requirements-dev-full.txt` for local notebook and development dependencies.

## Responsible use

This project is intended for academic evaluation, demonstration, and further experimentation with analytical decision support. Before applying a similar approach to a real platform, an organization would need representative production data, validated cost and SLA definitions, verified point-in-time feature availability, workload-specific performance testing, model monitoring, security review, and human operational oversight.
