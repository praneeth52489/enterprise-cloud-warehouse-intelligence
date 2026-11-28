# Enterprise Cloud Warehouse Intelligence

## Project overview

This project is a synthetic-data research prototype for examining cloud data-warehouse workload demand, queue latency, SLA exposure, and modeled compute cost. It combines a Streamlit decision-support dashboard, model-training and validation scripts, audit notebooks, and supporting validation evidence.

The research question is:

> How can historical cloud data warehouse workload, query latency, resource utilization, and cost data be used to predict upcoming queue demand and inform virtual warehouse scaling and workload-scheduling decisions while reducing modeled compute costs and maintaining acceptable query latency and SLA performance?

All data are synthetic. The application is advisory: it does not control warehouse capacity, verify cloud-provider invoices, establish causal intervention effects, demonstrate production performance, or prove realized savings.

## Run the application

From the project root, activate the existing virtual environment and start Streamlit:

```bash
source .venv/bin/activate
python -m streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit. If port 8501 is already in use, Streamlit may select another available port.

**Launching the dashboard does not require running either model pipeline.** Do not rerun the model scripts just to open the application; they intentionally generate or overwrite model outputs.

## Project structure

```text
Enterprise_Cloud_Warehouse_Project/
├── app/
│   └── streamlit_app.py
├── archive/
│   ├── cleanup_toolkit_*/
│   ├── legacy_prototypes/
│   ├── previous_app_versions/
│   ├── previous_documentation/
│   ├── previous_notebooks/
│   └── previous_source_versions/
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
│   └── historical/
├── src/
│   ├── model_training_pipeline.py
│   ├── model_validation.py
│   └── sensitivity_analysis.py
├── validation/
│   ├── documents/
│   │   ├── model_validation_memo.docx
│   │   └── validation_matrix.xlsx
│   ├── results/
│   │   ├── model_candidate_comparison.csv
│   │   ├── final_test_prediction_errors.csv
│   │   ├── warehouse_prediction_error_segments.csv
│   │   ├── model_validation_summary.json
│   │   ├── p95_queue_latency_model.joblib
│   │   ├── sla_breach_count_model.joblib
│   │   └── compute_cost_model.joblib
│   ├── model_validation_run_log.txt
│   └── README.md
├── requirements.txt
└── README.md
```

The `archive/` directory retains earlier application, source, notebook, and documentation versions, plus the legacy standalone HTML prototype. These are historical copies and are not required to run the active Streamlit application.

## Data and analysis files

### Source datasets

- `data/fact_query_execution.csv` contains 300,000 sampled query-execution records.
- `data/fact_warehouse_decision_window.csv` contains 43,200 warehouse decision-window records across five warehouses.
- The dimension files describe warehouses, departments, and workload categories.
- The simulation covers 90 days: October 1, 2026 through December 29, 2026, inclusive, at 15-minute decision-window granularity.

The query table is a reduced sample: 35,746 decision windows have sampled query rows and 7,454 do not. Window-level outcomes and costs in `fact_warehouse_decision_window.csv` remain the authoritative source for window-level analysis. Query-level `credits_consumed` is a modeled allocation proxy, not independently measured per-query billing.

### Feature and training-pipeline outputs

- `results/model_features.csv` contains the corrected model-input features for the 43,200 decision windows.
- `results/training_pipeline_evaluation.csv` and `results/training_pipeline_report.json` contain training-pipeline evaluation outputs.
- `results/training_pipeline_predictor_importance.csv` contains the supplied permutation-importance results. These indicate predictive usefulness, not causation, and are not a separately recomputed importance analysis for the selected validation models.
- `results/historical/` holds earlier training-pipeline models and supporting outputs. These are historical reference artifacts, not the selected models loaded by the dashboard.

### Selected validation models

The Streamlit application loads the selected models from `validation/results/`:

- `p95_queue_latency_model.joblib`
- `sla_breach_count_model.joblib`
- `compute_cost_model.joblib`

The same folder contains the candidate comparison, held-out final-test prediction errors, warehouse-level error segments, and validation summary. The selected candidate is labelled **Random Forest reference configuration** in the application. Model selection was based on validation MAE; the final test set was kept separate from candidate selection.

## Reproducible scripts

- `src/model_training_pipeline.py` builds corrected model features and produces training-pipeline evaluation, importance, diagnostic, and historical reference-model outputs.
- `src/model_validation.py` independently reconstructs the lagged queue-history feature, applies chronological 60/20/20 training/validation/final-test periods, selects a candidate using validation MAE, and evaluates the selected candidate on the final test set.
- `src/sensitivity_analysis.py` produces the synthetic-assumption sensitivity analysis.

Run these scripts only when intentionally conducting a new modeling or sensitivity-analysis run. They can overwrite outputs. Preserve the current artifacts before starting a new experiment.

## Model interpretation and limitations

- The original `pit_rolling_p95_queue_ms_t0` input was identified as target-identical. The corrected feature is a four-window historical mean proxy based on prior completed decision-window outcomes; it is not a true query-level rolling P95 computed from every query event.
- The model inputs include point-in-time and action-setting fields. Their operational availability would need to be confirmed in a real deployment.
- The dashboard's Decision Intelligence page uses saved predictions from the chronological final-test period. These are retrospective predictions for historical synthetic windows, not live forecasts.
- Predicted SLA breach count is an estimated event count per 15-minute warehouse window, not a probability or percentage.
- Investigation thresholds are transparent screening rules, not official service-level limits.
- Permutation importance describes predictive usefulness, not causal influence.
- What-if or model-based outputs do not establish counterfactual savings or causal effects.
- Synthetic ETL queue latency is unusually large and requires plausibility review before treating its magnitude as realistic.
- Results are not evidence of production readiness, actual invoice-level cost, or realized cloud savings.

## Project cleanup and reproducibility

The final project organization uses descriptive filenames and separates active application files, source datasets, training-pipeline outputs, selected validation artifacts, and historical archives. The cleanup reorganized folders and renamed files and labels; it did not regenerate the dataset or retrain the models. Existing model parameters, validation results, and data contents were retained.

A pre-cleanup compressed backup was created before the migration. Historical application/source/notebook/documentation versions are also retained under `archive/`.
