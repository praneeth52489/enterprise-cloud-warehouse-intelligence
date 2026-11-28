"""Historical model-training pipeline for the Enterprise Cloud Warehouse project.

Run from the project root with: python src/model_training_pipeline.py.
Outputs a corrected window-level feature table, historical reference models, chronological
holdout predictions/evaluation, and global permutation-importance tables.

Important: pit_rolling_p95_queue_ms_t0 is rebuilt from prior completed window
outcomes only. Because the query table is sampled, this is a lagged-window proxy,
not a true query-level rolling P95. This limitation is documented in outputs.
"""
from pathlib import Path
import zipfile, json, warnings
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUT = PROJECT_ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
HISTORICAL_MODELS_DIR = OUT / 'historical'
HISTORICAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)

# 1) Load authoritative window-level table from the local project data folder.
WINDOW_PATH = DATA_DIR / "fact_warehouse_decision_window.csv"

if not WINDOW_PATH.exists():
    raise FileNotFoundError(
        f"Missing required data file: {WINDOW_PATH}"
    )

df = pd.read_csv(WINDOW_PATH)

required = {
    'warehouse_id','window_start_ts','pit_active_query_count_t0','pit_queued_query_count_t0',
    'pit_rolling_p95_queue_ms_t0','pit_completed_queries_prev_15m','pit_pending_dag_triggers_count',
    'pit_daily_warehouse_budget_remaining_usd','action_warehouse_size','action_min_clusters',
    'action_max_clusters','action_auto_suspend_sec','action_deferred_dag_count',
    'target_window_p95_queue_ms','target_window_sla_breach_count','target_window_compute_cost_usd'
}
missing = sorted(required - set(df.columns))
if missing:
    raise ValueError(f'Missing required columns: {missing}')

df['window_start_ts'] = pd.to_datetime(df['window_start_ts'], utc=True, errors='coerce')
df = df.dropna(subset=['window_start_ts','warehouse_id']).sort_values(['warehouse_id','window_start_ts']).reset_index(drop=True)

# 2) Fix leakage: the original feature exactly duplicated the target in all rows.
# Use the previous four completed 15-minute window outcomes as a lagged proxy.
# shift(1) ensures current-window target never enters its own feature.
df['pit_rolling_p95_queue_ms_t0_original'] = df['pit_rolling_p95_queue_ms_t0']
g = df.groupby('warehouse_id', sort=False)['target_window_p95_queue_ms']
shifted = g.shift(1)
# Trailing mean of up to four completed windows; min_periods=1 and shifted history only.
df['pit_rolling_p95_queue_ms_t0'] = (
    shifted.groupby(df['warehouse_id']).rolling(window=4, min_periods=1).mean()
    .reset_index(level=0, drop=True).sort_index()
)
# First window has no prior observation; use zero as explicit no-history starting value.
df['pit_rolling_p95_queue_ms_t0'] = df['pit_rolling_p95_queue_ms_t0'].fillna(0.0)

# Save the corrected feature table used by the application for operating-context inputs.
df.to_csv(OUT / 'model_features.csv', index=False)

# 3) Validate leakage fix and report dataset properties.
exact_match_rate = float((df['pit_rolling_p95_queue_ms_t0'] == df['target_window_p95_queue_ms']).mean())
# split on time, not random rows, to prevent future-to-past leakage.
cutoff = df['window_start_ts'].quantile(0.80)
train = df[df['window_start_ts'] < cutoff].copy()
test = df[df['window_start_ts'] >= cutoff].copy()

# Predictors available at t0 or specified decision levers for scenario testing.
num_features = [
    'pit_active_query_count_t0','pit_queued_query_count_t0','pit_rolling_p95_queue_ms_t0',
    'pit_completed_queries_prev_15m','pit_pending_dag_triggers_count',
    'pit_daily_warehouse_budget_remaining_usd','action_min_clusters','action_max_clusters',
    'action_auto_suspend_sec','action_deferred_dag_count'
]
cat_features = ['warehouse_id','action_warehouse_size']
features = num_features + cat_features
# targets are window-grain outcomes; cost uses authoritative window-level target.
targets = {
    'queue_latency_ms': ('target_window_p95_queue_ms', True),
    'sla_breach_count': ('target_window_sla_breach_count', False),
    'compute_cost_usd': ('target_window_compute_cost_usd', False),
}

# Compatibility across current scikit-learn versions.
try:
    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
except TypeError:
    ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)
pre = ColumnTransformer([
    ('num', SimpleImputer(strategy='median'), num_features),
    ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', ohe)]), cat_features),
], remainder='drop')

all_eval, all_preds, all_importance = [], [], []
models = {}
historical_model_names = {
    'queue_latency_ms': 'training_pipeline_p95_queue_latency_model.joblib',
    'sla_breach_count': 'training_pipeline_sla_breach_count_model.joblib',
    'compute_cost_usd': 'training_pipeline_compute_cost_model.joblib',
}
for name, (target, log_target) in targets.items():
    y_train = pd.to_numeric(train[target], errors='coerce').fillna(0).clip(lower=0)
    y_test = pd.to_numeric(test[target], errors='coerce').fillna(0).clip(lower=0)
    base_rf = RandomForestRegressor(
        n_estimators=250, min_samples_leaf=3, max_features=0.9,
        random_state=20261027, n_jobs=-1
    )
    # Log-transform highly skewed latency target only; predictions are converted back to milliseconds.
    if log_target:
        model = Pipeline([
            ('preprocess', pre),
            ('model', TransformedTargetRegressor(regressor=base_rf, func=np.log1p, inverse_func=np.expm1))
        ])
    else:
        model = Pipeline([('preprocess', pre), ('model', base_rf)])
    model.fit(train[features], y_train)
    pred = np.asarray(model.predict(test[features]), dtype=float)
    pred = np.clip(pred, 0, None)
    if name == 'sla_breach_count':
        pred = np.maximum(0, np.rint(pred))
    mae = mean_absolute_error(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = r2_score(y_test, pred) if y_test.nunique() > 1 else np.nan
    all_eval.append({'model':name,'target':target,'train_rows':len(train),'holdout_rows':len(test),
                     'holdout_start_utc':str(cutoff),'MAE':mae,'RMSE':rmse,'R2':r2,
                     'target_transform':'log1p' if log_target else 'none'})
    p = test[['decision_window_id','warehouse_id','window_start_ts']].copy()
    p['model_target'] = name
    p['actual'] = y_test.to_numpy()
    p['prediction'] = pred
    all_preds.append(p)
    models[name] = model
    # Permutation importance on held-out data is global importance, not individual causal effect.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pi = permutation_importance(model, test[features], y_test, n_repeats=3,
                                   random_state=20261027, scoring='neg_mean_absolute_error', n_jobs=-1)
    imp = pd.DataFrame({'model':name,'predictor':features,'importance_mean':pi.importances_mean,
                        'importance_std':pi.importances_std}).sort_values('importance_mean',ascending=False)
    all_importance.append(imp)

    joblib.dump(model, HISTORICAL_MODELS_DIR / historical_model_names[name])

pd.DataFrame(all_eval).to_csv(OUT / 'training_pipeline_evaluation.csv', index=False)
pd.concat(all_preds, ignore_index=True).to_csv(HISTORICAL_MODELS_DIR / 'training_pipeline_holdout_predictions.csv', index=False)
pd.concat(all_importance, ignore_index=True).to_csv(OUT / 'training_pipeline_predictor_importance.csv', index=False)

# Baseline descriptive checks, including ETL anomaly.
summary = df.groupby('warehouse_id').agg(
    windows=('decision_window_id','size'),
    mean_p95_queue_ms=('target_window_p95_queue_ms','mean'),
    median_p95_queue_ms=('target_window_p95_queue_ms','median'),
    critical_windows=('target_window_p95_queue_ms',lambda s:int((s>=3_600_000).sum())),
    total_modeled_compute_cost_usd=('target_window_compute_cost_usd','sum'),
    mean_sla_breach_count=('target_window_sla_breach_count','mean')
).reset_index()
summary.to_csv(HISTORICAL_MODELS_DIR / 'warehouse_diagnostics.csv', index=False)

report = {
    'rows': int(len(df)), 'warehouses': int(df['warehouse_id'].nunique()),
    'window_start_min_utc': str(df['window_start_ts'].min()),
    'window_start_max_utc': str(df['window_start_ts'].max()),
    'holdout_cutoff_utc': str(cutoff), 'train_rows': int(len(train)), 'holdout_rows': int(len(test)),
    'original_feature_target_exact_match_rate': 1.0,
    'corrected_feature_target_exact_match_rate': exact_match_rate,
    'corrected_feature_definition': 'mean of previous up to four completed 15-minute window P95 outcomes, shifted one window; proxy, not query-level rolling P95',
    'limitations': [
        'All data is synthetic.',
        'Query-level file is sampled; use the complete window table for window-level targets and costs.',
        'Lagged queue feature is a window-outcome proxy, not a true rolling percentile from all historical query records.',
        'Random Forest permutation importance is global predictive importance, not causation.',
        'What-if action predictions are model-based scenarios and are not validated counterfactual savings.'
    ],
    'python_pandas_sklearn': {'python': __import__('sys').version.split()[0], 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__}
}
with open(OUT / 'training_pipeline_report.json','w') as f: json.dump(report,f,indent=2)
print('COMPLETE. Outputs saved to', OUT)
print(json.dumps(report, indent=2))
print('\nEvaluation:')
print(pd.DataFrame(all_eval).to_string(index=False))
print('\nWarehouse diagnostics:')
print(summary.to_string(index=False))
