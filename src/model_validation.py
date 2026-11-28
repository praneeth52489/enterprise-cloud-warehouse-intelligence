"""Chronological model validation. Run from the project root: python src/model_validation.py
The reference Random Forest and revised Extra Trees candidates are compared on a development
validation split; the final test period is evaluated once after selection.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'fact_warehouse_decision_window.csv'
OUT=ROOT/'validation'/'results';OUT.mkdir(exist_ok=True)
df=pd.read_csv(DATA,parse_dates=['window_start_ts']).sort_values(['warehouse_id','window_start_ts']).reset_index(drop=True)
# The original raw 'pit_rolling_p95_queue_ms_t0' is target-identical and MUST NOT be used.
original_equal=float(np.isclose(df.pit_rolling_p95_queue_ms_t0,df.target_window_p95_queue_ms).mean())
lag=df.groupby('warehouse_id')['target_window_p95_queue_ms'].shift(1)
df['pit_rolling_p95_queue_ms_t0']=lag.groupby(df.warehouse_id).transform(lambda s:s.rolling(4,min_periods=1).mean()).fillna(0)
num=['pit_active_query_count_t0','pit_queued_query_count_t0','pit_rolling_p95_queue_ms_t0','pit_completed_queries_prev_15m','pit_pending_dag_triggers_count','pit_daily_warehouse_budget_remaining_usd','action_min_clusters','action_max_clusters','action_auto_suspend_sec','action_deferred_dag_count']
cat=['warehouse_id','action_warehouse_size']; cols=num+cat
try: enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
except TypeError: enc=OneHotEncoder(handle_unknown='ignore',sparse=False)
def make(model,log=False):
    prep=ColumnTransformer([('num',SimpleImputer(strategy='median'),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',enc)]),cat)])
    reg=TransformedTargetRegressor(regressor=model,func=np.log1p,inverse_func=np.expm1) if log else model
    return Pipeline([('prep',prep),('reg',reg)])
# Distinct periods across all warehouses. Final test untouched until selection is frozen.
times=np.sort(df.window_start_ts.unique()); t1=times[int(.6*len(times))];t2=times[int(.8*len(times))]
train=df[df.window_start_ts<t1];val=df[(df.window_start_ts>=t1)&(df.window_start_ts<t2)];test=df[df.window_start_ts>=t2]
assert train.window_start_ts.max()<val.window_start_ts.min()<=val.window_start_ts.max()<test.window_start_ts.min()
targets={'queue_latency_ms':'target_window_p95_queue_ms','sla_breach_count':'target_window_sla_breach_count','compute_cost_usd':'target_window_compute_cost_usd'}
def score(y,p):
    p=np.maximum(0,p)
    return {'MAE':float(mean_absolute_error(y,p)),'RMSE':float(np.sqrt(mean_squared_error(y,p))),'R2':float(r2_score(y,p)) if np.unique(y).size>1 else None}
def prediction(model,x,name):
    p=np.maximum(0,np.asarray(model.predict(x),float))
    return np.rint(p) if name=='sla_breach_count' else p
results=[]; errors=[]; selections={}
for name,target in targets.items():
    print('Evaluating',name,flush=True)
    ytr=train[target].clip(lower=0);yv=val[target].clip(lower=0);yt=test[target].clip(lower=0)
    # Baseline: global training mean, fixed before validation/test; for SLA rounded count.
    mean=float(ytr.mean());base=np.full(len(test),round(mean) if name=='sla_breach_count' else mean)
    candidates={
        'random_forest_reference':make(RandomForestRegressor(n_estimators=35,min_samples_leaf=3,max_features=.9,random_state=20261027,n_jobs=-1),name=='queue_latency_ms'),
        'revised_extra_trees':make(ExtraTreesRegressor(n_estimators=35,min_samples_leaf=5,max_features=.9,random_state=20261104,n_jobs=-1),name=='queue_latency_ms')}
    val_scores={}
    for variant,model in candidates.items():
        model.fit(train[cols],ytr)
        val_scores[variant]=score(yv,prediction(model,val[cols],name))
    chosen=min(val_scores,key=lambda k:val_scores[k]['MAE'])
    selections[name]={'selected_by_validation_MAE':chosen,'validation':val_scores}
    # Refit each candidate on combined development data only, then ONE final test evaluation.
    dev=pd.concat([train,val]);yd=dev[target].clip(lower=0)
    for variant,model in candidates.items():
        model.fit(dev[cols],yd)
        pred=prediction(model,test[cols],name)
        results.append({'KPI':name,'model':variant,'selected':variant==chosen,'validation_MAE':val_scores[variant]['MAE'],**score(yt,pred)})
        if variant==chosen:
            model_artifact_names = {
                'queue_latency_ms': 'p95_queue_latency_model.joblib',
                'sla_breach_count': 'sla_breach_count_model.joblib',
                'compute_cost_usd': 'compute_cost_model.joblib',
            }
            joblib.dump(model, OUT / model_artifact_names[name])
            frame=test[['warehouse_id','window_start_ts']].copy();frame['KPI']=name;frame['actual']=yt.to_numpy();frame['predicted']=pred;frame['absolute_error']=np.abs(frame.actual-frame.predicted);errors.append(frame)
    results.append({'KPI':name,'model':'training_mean_baseline','selected':False,'validation_MAE':None,**score(yt,base)})
pd.DataFrame(results).to_csv(OUT/'model_candidate_comparison.csv',index=False)
err=pd.concat(errors);err.to_csv(OUT/'final_test_prediction_errors.csv',index=False)
err.groupby(['KPI','warehouse_id']).agg(windows=('absolute_error','size'),MAE=('absolute_error','mean'),max_absolute_error=('absolute_error','max')).reset_index().to_csv(OUT/'warehouse_prediction_error_segments.csv',index=False)
report={'rows':len(df),'original_leaky_feature_equal_target_fraction':original_equal,'split':{'train':len(train),'validation':len(val),'final_test':len(test),'validation_start':str(t1),'test_start':str(t2)},'selection':selections,'notes':['Time-based 60/20/20 split across all warehouses; final test used only after validation selection.','Lagged rolling feature uses completed prior windows; assumes prior outcomes are available at prediction time.','Other point-in-time fields and action settings require operational availability confirmation.','Synthetic simulator data do not establish deployment validity or causal what-if effects.','The revised ExtraTrees candidate is a model experiment; selection uses validation MAE only.']}
(OUT/'model_validation_summary.json').write_text(json.dumps(report,indent=2))
print(pd.DataFrame(results).to_string(index=False));print('Saved results:',OUT)
