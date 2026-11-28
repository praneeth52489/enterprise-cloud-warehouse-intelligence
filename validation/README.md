# Model Validation

## Purpose

This folder contains the chronological model-validation procedure, its selected model artifacts, final-test prediction evidence, and supporting validation documents. The data are synthetic and the results are research-prototype evidence only.

## Run the validation script

From the project root:

```bash
source .venv/bin/activate
python src/model_validation.py
```

The script reads `data/fact_warehouse_decision_window.csv`, rebuilds the lagged prior-window queue-history feature, and creates chronological training, validation, and final-test periods (60/20/20). Candidate selection uses validation MAE. The final-test period is evaluated after selection and is not used to choose the candidate.

The reference Random Forest candidate is identified as `random_forest_reference`; it uses 35 trees in this validation experiment. The earlier model-training pipeline used a separate 250-tree Random Forest setup. The candidate label is descriptive metadata and does not alter model calculations.

## Outputs

The script writes to `validation/results/`:

- `model_candidate_comparison.csv`
- `final_test_prediction_errors.csv`
- `warehouse_prediction_error_segments.csv`
- `model_validation_summary.json`
- `p95_queue_latency_model.joblib`
- `sla_breach_count_model.joblib`
- `compute_cost_model.joblib`

These selected models are the artifacts loaded by the Streamlit application. Running the script intentionally retrains and overwrites these files; do not run it as part of normal dashboard startup.

## Relationship to the application

The Streamlit Decision Intelligence page uses saved predictions from the chronological final-test period. It is a historical screening and investigation aid, not a live forecast or automatic optimizer. The browser does not execute warehouse changes.

## Limitations

- All source data are synthetic.
- The corrected queue-history feature is a four-window lagged mean proxy, not a query-level rolling P95.
- Point-in-time feature availability and operational decision-lever permissions require confirmation in any real deployment.
- Model fit and permutation importance do not establish causation, counterfactual savings, invoice-level cost accuracy, or production validity.
- ETL queue-latency magnitudes require plausibility review.
