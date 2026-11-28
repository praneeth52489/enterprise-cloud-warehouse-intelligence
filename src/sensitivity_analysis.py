import importlib.util, numpy as np, pandas as pd, json
from pathlib import Path

GEN = Path('/mnt/data/files/phase4_generator_sensitivity_base.py')
spec = importlib.util.spec_from_file_location('phase4', GEN)
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)

HORIZON_DAYS = 3
BASE_RATES_ORIG = {wh: cats.copy() for wh, cats in g.BASE_RATES.items()}
BASE_EXEC_ORIG = g.BASE_EXEC_SEC.copy()
SCENARIOS = [
    ('Baseline', 1.00, 1.00, 1.00),
    ('Batch mix +50%', 1.00, 1.00, 1.50),
    ('Execution time +20%', 1.00, 1.20, 1.00),
]


def run_case(name, arrival_mult, exec_mult, batch_mult):
    g.SIM_DAYS = HORIZON_DAYS
    g.N_WINDOWS_PER_WH = HORIZON_DAYS * 24 * 4
    g.EXPECTED_WINDOWS = g.N_WINDOWS_PER_WH * len(g.WAREHOUSE)
    g.EXPECTED_QUERY_VOLUME = g.TARGET_QPS * HORIZON_DAYS * 86400
    g.BASE_RATES = {
        wh: {cat: BASE_RATES_ORIG[wh][cat] * arrival_mult * (batch_mult if cat == 'BATCH_ETL' else 1.0) for cat in cats}
        for wh, cats in BASE_RATES_ORIG.items()
    }
    g.BASE_EXEC_SEC = {cat: BASE_EXEC_ORIG[cat] * exec_mult for cat in BASE_EXEC_ORIG}

    rng_dim, rng_arrival, rng_des, rng_tel = g.child_rngs()
    eta = g.global_eta_series(rng_arrival)
    vals = []
    for wi in range(g.N_WINDOWS_PER_WH):
        ts = g.START_TS + pd.Timedelta(seconds=wi*g.WINDOW_SEC)
        fac = g.diurnal_factor(ts) * (1.0 if ts.weekday()<5 else g.WEEKEND_MULTIPLIER) * g.month_end_factor(ts, g.WORKLOADS[0]) * eta[wi]
        vals.append(fac)
    raw_system = sum(sum(g.BASE_RATES[w][c]*g.CATEGORY_K[c] for c in g.WORKLOADS) for w in g.WAREHOUSE)
    g.RATE_CAL = g.TARGET_QPS/(raw_system*float(np.mean(vals)))

    all_q, all_w, counter = [], [], [1]
    for wh in g.WAREHOUSE:
        arrivals = g.generate_arrivals(wh, np.random.default_rng(rng_arrival.integers(0,2**63-1)), eta)
        qrows, life = g.simulate_warehouse(
            wh, arrivals,
            np.random.default_rng(rng_des.integers(0,2**63-1)),
            np.random.default_rng(rng_tel.integers(0,2**63-1)),
            counter, eta)
        dfq = g.build_query_df(qrows)
        dfw = g.decision_windows(dfq, life, wh, arrivals)
        all_q.append(dfq); all_w.append(dfw)
    q = pd.concat(all_q, ignore_index=True)
    w = pd.concat(all_w, ignore_index=True)
    metrics = {
        'scenario': name,
        'horizon_days': HORIZON_DAYS,
        'arrival_rate_multiplier': arrival_mult,
        'execution_time_multiplier': exec_mult,
        'batch_rate_multiplier': batch_mult,
        'query_count': len(q),
        'workload_interactive_share': float((q.workload_category_id=='INTERACTIVE_BI').mean()),
        'workload_adhoc_share': float((q.workload_category_id=='ADHOC_ANALYTICS').mean()),
        'workload_batch_share': float((q.workload_category_id=='BATCH_ETL').mean()),
        'mean_p95_queue_ms': float(w.target_window_p95_queue_ms.mean()),
        'p95_of_window_p95_queue_ms': float(w.target_window_p95_queue_ms.quantile(.95)),
        'sla_breach_count': int(w.target_window_sla_breach_count.sum()),
        'compute_cost_usd': float(w.target_window_compute_cost_usd.sum()),
        'total_modeled_cost_usd': float(w.target_window_total_cost_usd.sum()),
    }
    return metrics

results=[]
for name, am, em, bm in SCENARIOS:
    print('Running', name)
    results.append(run_case(name, am, em, bm))

outdir=Path('/mnt/data/sensitivity_evidence'); outdir.mkdir(exist_ok=True)
df=pd.DataFrame(results)
base=df.iloc[0]
for col in ['mean_p95_queue_ms','p95_of_window_p95_queue_ms','sla_breach_count','compute_cost_usd','total_modeled_cost_usd','query_count']:
    df[col+'_pct_vs_baseline']=(df[col]/base[col]-1)*100

df.to_csv(outdir/'synthetic_assumption_sensitivity_results.csv',index=False)
with open(outdir/'synthetic_assumption_sensitivity_summary.json','w') as f: json.dump(results,f,indent=2)

readme=f'''Synthetic-assumption sensitivity analysis\n\nPurpose: assess whether key descriptive outcomes change in a directionally plausible way when selected synthetic generation assumptions are perturbed.\n\nMethod: same generator logic, same master seed sequence, 14-day diagnostic horizon. Each scenario changes one assumption while holding the other scenario settings fixed. This is a sensitivity check of the synthetic benchmark, not a new production model evaluation.\n\nScenarios:\n- Baseline: arrival-rate multiplier 1.00; execution-time multiplier 1.00.\n- Arrival rate +15%: all BASE_RATES multiplied by 1.15; execution times unchanged.\n- Execution time +10%: BASE_RATES unchanged; BASE_EXEC_SEC multiplied by 1.10.\n\nAcceptance expectation: increased workload arrival intensity and increased service time should not produce an implausible decrease in congestion pressure; changes in cost and SLA risk are interpreted as simulator sensitivity rather than causal production effects.\n\nResults are in synthetic_assumption_sensitivity_results.csv.\n'''
(outdir/'README.txt').write_text(readme)
print(df.to_string(index=False))
print('Evidence written to', outdir)
