from __future__ import annotations

from pathlib import Path
import json
from typing import Any

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# PROJECT PATHS AND PAGE CONFIGURATION
# This file is intended to live at: app/streamlit_app.py
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
VALIDATION_DIR = PROJECT_ROOT / "validation" / "results"

st.set_page_config(
    page_title="Enterprise Cloud Warehouse Intelligence",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# THEME / SMALL PRESENTATION HELPERS
# ============================================================

st.markdown(
    """
    <style>
      .main .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem;}
      [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E3EAF3;
        border-radius: 12px;
        padding: 14px 16px;
      }
      [data-testid="stMetricLabel"] {color: #52627A;}
      [data-testid="stMetricValue"] {color: #172B4D;}
      div[data-testid="stAlert"] {border-radius: 10px;}
      .section-note {color: #52627A; font-size: 0.92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA / MODEL LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def load_csv(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"Required CSV file not found: {path}")
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_json(path_string: str) -> dict[str, Any]:
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_joblib(path_string: str):
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"Required model file not found: {path}")
    return joblib.load(path)


def parse_timestamp_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = df.copy()
    for column in columns:
        if column in result.columns:
            result[column] = pd.to_datetime(
                result[column], utc=True, errors="coerce"
            )
    return result


def required_columns(df: pd.DataFrame, columns: list[str], source_name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"{source_name} is missing required columns: {', '.join(missing)}"
        )


try:
    warehouse_df = load_csv(str(DATA_DIR / "dim_warehouse.csv"))
    department_df = load_csv(str(DATA_DIR / "dim_user_department.csv"))
    workload_df = load_csv(str(DATA_DIR / "dim_workload_category.csv"))
    query_df = load_csv(str(DATA_DIR / "fact_query_execution.csv"))
    decision_df = load_csv(str(DATA_DIR / "fact_warehouse_decision_window.csv"))

    # The corrected feature table is the authoritative input to model predictions.
    model_features_df = load_csv(
        str(RESULTS_DIR / "model_features.csv")
    )

    model_evaluation_df = load_csv(
        str(RESULTS_DIR / "training_pipeline_evaluation.csv")
    )
    predictor_importance_df = load_csv(
        str(RESULTS_DIR / "training_pipeline_predictor_importance.csv")
    )

    model_comparison_path = VALIDATION_DIR / "model_candidate_comparison.csv"
    final_test_errors_path = VALIDATION_DIR / "final_test_prediction_errors.csv"
    warehouse_error_segments_path = VALIDATION_DIR / "warehouse_prediction_error_segments.csv"
    model_validation_summary_path = VALIDATION_DIR / "model_validation_summary.json"
    training_pipeline_report_path = RESULTS_DIR / "training_pipeline_report.json"

    model_comparison_df = (
        load_csv(str(model_comparison_path))
        if model_comparison_path.exists()
        else pd.DataFrame()
    )
    final_test_errors_df = (
        load_csv(str(final_test_errors_path))
        if final_test_errors_path.exists()
        else pd.DataFrame()
    )
    warehouse_error_segments_df = (
        load_csv(str(warehouse_error_segments_path))
        if warehouse_error_segments_path.exists()
        else pd.DataFrame()
    )
    model_validation_summary = (
        load_json(str(model_validation_summary_path))
        if model_validation_summary_path.exists()
        else {}
    )
    training_pipeline_report = (
        load_json(str(training_pipeline_report_path))
        if training_pipeline_report_path.exists()
        else {}
    )

    # Load the selected, refitted models from chronological validation.
    queue_model = load_joblib(
        str(VALIDATION_DIR / "p95_queue_latency_model.joblib")
    )
    sla_model = load_joblib(
        str(VALIDATION_DIR / "sla_breach_count_model.joblib")
    )
    cost_model = load_joblib(
        str(VALIDATION_DIR / "compute_cost_model.joblib")
    )

    decision_df = parse_timestamp_columns(
        decision_df, ["window_start_ts", "window_end_ts"]
    )
    model_features_df = parse_timestamp_columns(
        model_features_df, ["window_start_ts", "window_end_ts"]
    )
    query_df = parse_timestamp_columns(
        query_df,
        ["submitted_at_ts", "execution_start_ts", "completed_at_ts"],
    )
    final_test_errors_df = parse_timestamp_columns(
        final_test_errors_df, ["window_start_ts"]
    )

    required_columns(
        decision_df,
        [
            "warehouse_id",
            "decision_window_id",
            "window_start_ts",
            "target_window_p95_queue_ms",
            "target_window_sla_breach_count",
            "target_window_compute_cost_usd",
            "target_window_total_cost_usd",
        ],
        "fact_warehouse_decision_window.csv",
    )
    required_columns(
        model_features_df,
        [
            "warehouse_id",
            "window_start_ts",
            "pit_active_query_count_t0",
            "pit_queued_query_count_t0",
            "pit_rolling_p95_queue_ms_t0",
            "pit_completed_queries_prev_15m",
            "pit_pending_dag_triggers_count",
            "pit_daily_warehouse_budget_remaining_usd",
            "action_min_clusters",
            "action_max_clusters",
            "action_auto_suspend_sec",
            "action_deferred_dag_count",
            "action_warehouse_size",
        ],
        "model_features.csv",
    )

except Exception as exc:
    st.error("The application could not load one or more project artifacts.")
    st.exception(exc)
    st.stop()


# ============================================================
# SHARED CONSTANTS AND DATA UTILITIES
# ============================================================

FEATURE_COLUMNS = [
    "pit_active_query_count_t0",
    "pit_queued_query_count_t0",
    "pit_rolling_p95_queue_ms_t0",
    "pit_completed_queries_prev_15m",
    "pit_pending_dag_triggers_count",
    "pit_daily_warehouse_budget_remaining_usd",
    "action_min_clusters",
    "action_max_clusters",
    "action_auto_suspend_sec",
    "action_deferred_dag_count",
    "warehouse_id",
    "action_warehouse_size",
]

KPI_LABELS = {
    "queue_latency_ms": "P95 queue latency (ms)",
    "sla_breach_count": "SLA breach count",
    "compute_cost_usd": "Compute cost ($)",
}


def safe_sum(series: pd.Series) -> float:
    return float(pd.to_numeric(series, errors="coerce").fillna(0).sum())


def safe_mean(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.mean()) if not values.empty else 0.0


def format_ms(value: float) -> str:
    value = float(value)
    if value >= 3_600_000:
        return f"{value / 3_600_000:,.2f} hr"
    if value >= 60_000:
        return f"{value / 60_000:,.2f} min"
    if value >= 1_000:
        return f"{value / 1_000:,.2f} sec"
    return f"{value:,.0f} ms"


def filter_by_global_scope(
    df: pd.DataFrame,
    timestamp_column: str,
    selected_warehouse: str,
    start_date,
    end_date,
) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    result = df.copy()
    if selected_warehouse != "All warehouses" and "warehouse_id" in result.columns:
        result = result[result["warehouse_id"].astype(str) == selected_warehouse]
    if timestamp_column in result.columns:
        timestamps = pd.to_datetime(result[timestamp_column], utc=True, errors="coerce")
        result = result[
            timestamps.notna()
            & (timestamps.dt.date >= start_date)
            & (timestamps.dt.date <= end_date)
        ]
    return result


def daily_window_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "window_start_ts" not in df.columns:
        return pd.DataFrame()
    result = df.dropna(subset=["window_start_ts"]).copy()
    result["date"] = result["window_start_ts"].dt.floor("D")
    aggregations = {}
    for source, name, operation in [
        ("target_window_p95_queue_ms", "Mean P95 queue (ms)", "mean"),
        ("target_window_compute_cost_usd", "Compute cost ($)", "sum"),
        ("target_window_total_cost_usd", "Total operational cost ($)", "sum"),
        ("target_window_sla_breach_count", "SLA breaches", "sum"),
    ]:
        if source in result.columns:
            aggregations[name] = (source, operation)
    if not aggregations:
        return pd.DataFrame()
    return result.groupby("date").agg(**aggregations).sort_index()


def find_dimension_label_column(df: pd.DataFrame, key_column: str) -> str | None:
    candidates = [
        f"{key_column.replace('_id', '')}_name",
        "name",
        "display_name",
        "category_name",
        "department_name",
        "workload_name",
        "description",
        "label",
    ]
    for candidate in candidates:
        if candidate in df.columns and candidate != key_column:
            return candidate
    return None


def summarize_dimension(
    facts: pd.DataFrame,
    dimension: pd.DataFrame,
    key_column: str,
    count_name: str,
) -> pd.DataFrame:
    if key_column not in facts.columns:
        return pd.DataFrame()
    summary = facts.groupby(key_column, dropna=False).size().rename(count_name).reset_index()
    if key_column in dimension.columns:
        label_column = find_dimension_label_column(dimension, key_column)
        if label_column:
            labels = dimension[[key_column, label_column]].drop_duplicates(key_column)
            summary = summary.merge(labels, on=key_column, how="left")
            summary = summary.rename(columns={label_column: "Category"})
        else:
            summary = summary.rename(columns={key_column: "Category"})
    else:
        summary = summary.rename(columns={key_column: "Category"})
    return summary.sort_values(count_name, ascending=False)


def predict_all(X: pd.DataFrame) -> dict[str, float]:
    return {
        "queue": max(0.0, float(queue_model.predict(X)[0])),
        "sla": max(0, int(round(float(sla_model.predict(X)[0])))),
        "cost": max(0.0, float(cost_model.predict(X)[0])),
    }


def int_bounds(column: str, baseline: int) -> tuple[int, int]:
    values = pd.to_numeric(model_features_df[column], errors="coerce").dropna()
    if values.empty:
        return baseline, baseline
    return min(int(values.min()), baseline), max(int(values.max()), baseline)


def numeric_value(value: Any) -> int:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return 0


# ============================================================
# GLOBAL SIDEBAR AND FILTERS
# ============================================================

st.sidebar.title("☁️ Cloud Warehouse")
st.sidebar.caption("Enterprise Decision Intelligence")
st.sidebar.markdown("---")

PAGES = [
    "Executive Overview",
    "Warehouse & Workload Intelligence",
    "Decision Intelligence",
    "Model Intelligence & Validation",
    "Data Quality & Assumptions",
]

page = st.sidebar.radio("Navigate", PAGES, index=0)
st.sidebar.markdown("---")

warehouse_ids = sorted(
    decision_df["warehouse_id"].dropna().astype(str).unique().tolist()
)
warehouse_filter = st.sidebar.selectbox(
    "Global warehouse filter",
    ["All warehouses"] + warehouse_ids,
    index=0,
)

valid_dates = decision_df["window_start_ts"].dropna()
if valid_dates.empty:
    min_date = pd.Timestamp.today().date()
    max_date = min_date
else:
    min_date = valid_dates.min().date()
    max_date = valid_dates.max().date()

st.sidebar.caption("Simulation period (UTC)")
start_date = st.sidebar.date_input(
    "Start date",
    value=min_date,
    min_value=min_date,
    max_value=max_date,
    key="global_start_date",
)
end_date = st.sidebar.date_input(
    "End date",
    value=max_date,
    min_value=min_date,
    max_value=max_date,
    key="global_end_date",
)
if start_date > end_date:
    st.sidebar.warning("Start date is after end date. The selected dates will be reversed.")
    start_date, end_date = end_date, start_date

scoped_decisions = filter_by_global_scope(
    decision_df, "window_start_ts", warehouse_filter, start_date, end_date
)
query_timestamp_column = (
    "submitted_at_ts" if "submitted_at_ts" in query_df.columns else "completed_at_ts"
)
scoped_queries = filter_by_global_scope(
    query_df, query_timestamp_column, warehouse_filter, start_date, end_date
)

st.sidebar.markdown("---")
st.sidebar.caption("Local VS Code project artifacts")
st.sidebar.caption(f"Query records in scope: {len(scoped_queries):,}")
st.sidebar.caption(f"Decision windows in scope: {len(scoped_decisions):,}")
st.sidebar.caption("Models: selected and refitted after chronological validation")


# ============================================================
# 01. EXECUTIVE OVERVIEW
# ============================================================

if page == "Executive Overview":
    st.title("Enterprise Cloud Warehouse Intelligence")
    st.caption(
        "An executive view of workload demand, queue performance, SLA exposure, "
        "and modeled operating cost. All underlying project data are synthetic."
    )

    if scoped_decisions.empty:
        st.warning("No decision windows match the selected global filters.")
        st.stop()

    total_queries = len(scoped_queries)
    total_windows = len(scoped_decisions)
    mean_queue = safe_mean(scoped_decisions["target_window_p95_queue_ms"])
    total_breaches = safe_sum(scoped_decisions["target_window_sla_breach_count"])
    total_compute_cost = safe_sum(scoped_decisions["target_window_compute_cost_usd"])
    total_operational_cost = safe_sum(scoped_decisions["target_window_total_cost_usd"])

    st.subheader("Enterprise performance snapshot")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Query records", f"{total_queries:,}")
    c2.metric("Decision windows", f"{total_windows:,}")
    c3.metric("Mean P95 queue", format_ms(mean_queue))
    c4.metric("SLA breaches", f"{total_breaches:,.0f}")
    c5.metric("Total operating cost", f"${total_operational_cost:,.0f}")

    st.caption(
        f"Modeled compute cost in this period: ${total_compute_cost:,.2f}. "
        "Total operating cost includes the total-cost target supplied in the synthetic dataset."
    )
    st.divider()

    st.subheader("Performance and cost trends")
    daily = daily_window_summary(scoped_decisions)
    if not daily.empty:
        left, right = st.columns(2)
        with left:
            if "Mean P95 queue (ms)" in daily.columns:
                st.markdown("**Daily mean P95 queue latency (minutes)**")
                queue_trend = daily[["Mean P95 queue (ms)"]].copy()
                queue_trend["Mean P95 queue (min)"] = (
                    pd.to_numeric(queue_trend["Mean P95 queue (ms)"], errors="coerce")
                    / 60_000
                )
                queue_trend = queue_trend[["Mean P95 queue (min)"]]
                st.line_chart(queue_trend, height=280)
        with right:
            cost_columns = [
                column for column in ["Compute cost ($)", "Total operational cost ($)"]
                if column in daily.columns
            ]
            if cost_columns:
                st.markdown("**Daily modeled cost**")
                st.line_chart(daily[cost_columns], height=280)

    # Compare ETL and ad-hoc queues over the selected date range regardless of
    # the warehouse-specific sidebar filter, so the enterprise observation remains valid.
    period_all_warehouses = filter_by_global_scope(
        decision_df, "window_start_ts", "All warehouses", start_date, end_date
    )
    if not period_all_warehouses.empty:
        warehouse_queue = (
            period_all_warehouses.groupby("warehouse_id")["target_window_p95_queue_ms"]
            .agg(["mean", "sum", "count"])
        )
        etl_id = "wh-etl-batch-03"
        adhoc_id = "wh-adhoc-reporting-02"
        if etl_id in warehouse_queue.index and adhoc_id in warehouse_queue.index:
            etl_mean = float(warehouse_queue.loc[etl_id, "mean"])
            adhoc_mean = float(warehouse_queue.loc[adhoc_id, "mean"])
            total_queue_sum = float(warehouse_queue["sum"].sum())
            etl_queue_sum = float(warehouse_queue.loc[etl_id, "sum"])
            etl_share_pct = (
                etl_queue_sum / total_queue_sum * 100
                if total_queue_sum > 0 else 0.0
            )
            highest_window_ms = float(
                period_all_warehouses["target_window_p95_queue_ms"].max()
            )
            st.info(
                "**Synthetic-data observation (enterprise-wide, all warehouses):** "
                f"{etl_id} has a mean P95 queue of {format_ms(etl_mean)}, compared with "
                f"{format_ms(adhoc_mean)} for {adhoc_id}. ETL accounts for "
                f"{etl_share_pct:.2f}% of the summed window-level P95 queue measurements "
                f"across warehouses in this selected date range, so it dominates the "
                f"enterprise-wide average. The highest window-level P95 queue in the period "
                f"is {format_ms(highest_window_ms)}. These are synthetic results; the ETL "
                "magnitudes require plausibility review and should not be interpreted as a "
                "production benchmark."
            )

    st.divider()
    st.subheader("Warehouse operating profile")
    summary = (
        scoped_decisions.groupby("warehouse_id")
        .agg(
            Decision_windows=("decision_window_id", "count"),
            Mean_P95_queue_ms=("target_window_p95_queue_ms", "mean"),
            SLA_breaches=("target_window_sla_breach_count", "sum"),
            Compute_cost_USD=("target_window_compute_cost_usd", "sum"),
            Total_operating_cost_USD=("target_window_total_cost_usd", "sum"),
        )
        .reset_index()
        .sort_values("Mean_P95_queue_ms", ascending=False)
    )
    summary_display = pd.DataFrame(
        {
            "Warehouse": summary["warehouse_id"].astype(str),
            "Decision windows": summary["Decision_windows"].map(lambda value: f"{int(value):,}"),
            "Mean P95 queue": summary["Mean_P95_queue_ms"].map(format_ms),
            "SLA breaches": summary["SLA_breaches"].map(lambda value: f"{value:,.0f}"),
            "Compute cost": summary["Compute_cost_USD"].map(lambda value: f"${value:,.2f}"),
            "Total operating cost": summary["Total_operating_cost_USD"].map(lambda value: f"${value:,.2f}"),
        }
    )
    st.dataframe(summary_display, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Highest queue-latency windows")
    priority = scoped_decisions.nlargest(
        10, "target_window_p95_queue_ms"
    )[
        [
            "warehouse_id",
            "window_start_ts",
            "target_window_p95_queue_ms",
            "target_window_sla_breach_count",
        ]
    ].copy()
    priority["window_start_ts"] = priority["window_start_ts"].dt.strftime(
        "%Y-%m-%d %H:%M UTC"
    )
    priority["target_window_p95_queue_ms"] = priority[
        "target_window_p95_queue_ms"
    ].map(format_ms)
    priority = priority.rename(
        columns={
            "warehouse_id": "Warehouse",
            "window_start_ts": "Window (UTC)",
            "target_window_p95_queue_ms": "P95 queue wait",
            "target_window_sla_breach_count": "SLA breaches",
        }
    )
    priority["SLA breaches"] = priority["SLA breaches"].map(
        lambda value: f"{value:,.0f}"
    )
    st.dataframe(priority, width="stretch", hide_index=True)

    st.info(
        "Interpretation note: the displayed queue and cost values are synthetic historical "
        "outcomes, not live production telemetry or verified savings."
    )


# ============================================================
# 02. WAREHOUSE & WORKLOAD INTELLIGENCE
# ============================================================

elif page == "Warehouse & Workload Intelligence":
    st.title("Warehouse & Workload Intelligence")
    st.caption(
        "Explore which teams and workload types are using a warehouse, how long "
        "queries wait and run, and how the selected warehouse performs."
    )

    with st.expander("How to read this page", expanded=False):
        help_left, help_right = st.columns(2)
        with help_left:
            st.markdown(
                "**Workload category**  \n"
                "The kind of data work being performed: Ad-hoc Analytics (one-off "
                "analysis), Interactive BI (dashboards and reports), or Batch ETL "
                "(scheduled data movement and transformation)."
            )
            st.markdown(
                "**Department**  \n"
                "The business team associated with the query, such as Finance, "
                "Sales, Engineering, or Data Science."
            )
            st.markdown(
                "**Queue wait**  \n"
                "Time between a query being submitted and its execution starting. "
                "A zero value means no waiting time was recorded."
            )
        with help_right:
            st.markdown(
                "**Execution time**  \n"
                "Time spent running after the query has started. It does not "
                "include the time spent waiting in the queue."
            )
            st.markdown(
                "**P95 queue wait**  \n"
                "The 95th-percentile wait: 95% of measured waits are at or below "
                "this value, while the slowest 5% are above it."
            )
            st.markdown(
                "**Decision window**  \n"
                "A 15-minute operating period summarized for one warehouse. "
                "The detail table below has one row per warehouse window, not "
                "one row per query."
            )
        st.caption(
            "All figures in this prototype come from synthetic project data. "
            "The query-level file is a sample; window-level cost and SLA outcomes "
            "are taken from the complete decision-window table."
        )

    available_warehouses = sorted(
        scoped_decisions["warehouse_id"].dropna().astype(str).unique().tolist()
    )
    if not available_warehouses:
        st.warning("No warehouses match the current global filters.")
        st.stop()

    if warehouse_filter == "All warehouses":
        warehouse_options = ["All warehouses"] + available_warehouses
        default_warehouse = "All warehouses"
    else:
        warehouse_options = available_warehouses
        default_warehouse = (
            warehouse_filter
            if warehouse_filter in available_warehouses
            else available_warehouses[0]
        )

    # A versioned widget key ensures a fresh, correctly scoped default after
    # the global warehouse filter changes. When the global filter is All,
    # Page 2 defaults to an aggregate view but still permits warehouse drill-down.
    workload_warehouse_widget_key = (
        "workload_scope_v8__"
        + str(warehouse_filter).strip().replace(" ", "_")
    )
    selected_warehouse = st.selectbox(
        "Warehouse focus",
        warehouse_options,
        index=warehouse_options.index(default_warehouse),
        key=workload_warehouse_widget_key,
        help=(
            "Choose All warehouses for an aggregate view, or select one warehouse "
            "for a drill-down. The global date filter applies to either view."
        ),
    )

    if selected_warehouse == "All warehouses":
        wh_windows = scoped_decisions.copy()
        wh_queries = scoped_queries.copy()
    else:
        wh_windows = scoped_decisions[
            scoped_decisions["warehouse_id"].astype(str) == selected_warehouse
        ].copy()
        wh_queries = (
            scoped_queries[
                scoped_queries["warehouse_id"].astype(str) == selected_warehouse
            ].copy()
            if "warehouse_id" in scoped_queries.columns
            else pd.DataFrame()
        )

    scope_label = (
        "Selected scope" if selected_warehouse == "All warehouses"
        else "Selected warehouse"
    )

    q_mean = safe_mean(wh_windows["target_window_p95_queue_ms"])
    c_compute = safe_sum(wh_windows["target_window_compute_cost_usd"])
    c_total = safe_sum(wh_windows["target_window_total_cost_usd"])
    breaches = safe_sum(wh_windows["target_window_sla_breach_count"])

    st.caption(
        f"{scope_label}: **{selected_warehouse}** · "
        f"{len(wh_queries):,} query records · {len(wh_windows):,} 15-minute windows "
        "within the current simulation-date filter."
    )

    a, b, c, d = st.columns(4)
    a.metric(
        "15-minute windows",
        f"{len(wh_windows):,}",
        help="Number of 15-minute operating periods in the selected warehouse scope and date range.",
    )
    b.metric(
        "Average P95 queue wait",
        format_ms(q_mean),
        help="For each 15-minute window, the 95th-percentile queue wait is calculated; this card averages those window-level figures. It is not the average wait of individual queries.",
    )
    c.metric(
        "SLA breaches",
        f"{breaches:,.0f}",
        help="Total number of queries recorded as missing their workload's service-level target across the selected windows.",
    )
    d.metric(
        "Compute cost",
        f"${c_compute:,.2f}",
        help="Modeled warehouse compute expenditure. It excludes SLA penalty cost.",
    )
    st.caption(
        f"**Total operating cost: ${c_total:,.2f}.** This combines modeled compute "
        "cost and SLA penalty cost for the selected warehouse scope and period."
    )

    st.divider()
    trend = daily_window_summary(wh_windows)
    left, right = st.columns(2)
    with left:
        st.subheader("Queue wait over time")
        st.caption(
            "Daily average of each 15-minute window's P95 queue wait. "
            "Long waits can make the line rise sharply. In the All warehouses view, each daily point averages the window-level P95 values across warehouses."
        )
        if not trend.empty and "Mean P95 queue (ms)" in trend.columns:
            queue_trend = trend[["Mean P95 queue (ms)"]].copy()
            queue_trend["Mean P95 queue (minutes)"] = queue_trend.pop(
                "Mean P95 queue (ms)"
            ) / 60_000
            st.line_chart(queue_trend, height=300)
            st.caption("Vertical axis: minutes. Each point represents one simulation day.")
        else:
            st.info("No queue-wait trend is available for this selection.")
    with right:
        st.subheader("Daily compute vs. total operating cost")
        st.caption(
            "Compare the modeled cost of running the warehouse with the broader cost "
            "that also includes SLA penalties."
        )
        cost_trend_columns = [
            column for column in ["Compute cost ($)", "Total operational cost ($)"]
            if column in trend.columns
        ]
        if not trend.empty and cost_trend_columns:
            cost_plot = trend[cost_trend_columns].reset_index()
            date_column = cost_plot.columns[0]
            cost_long = cost_plot.melt(
                id_vars=[date_column],
                var_name="Cost measure",
                value_name="Daily cost ($)",
            ).rename(columns={date_column: "Simulation date"})
            cost_long["Simulation date"] = pd.to_datetime(
                cost_long["Simulation date"], utc=True, errors="coerce"
            )
            st.line_chart(
                cost_long,
                x="Simulation date",
                y="Daily cost ($)",
                color="Cost measure",
                height=300,
            )
            st.caption(
                "Legend: Compute cost = warehouse compute expenditure; Total operational "
                "cost = compute expenditure plus modeled SLA penalties."
            )
            st.caption(
                "Compute cost is the modeled warehouse expenditure. Total operating cost "
                "includes compute cost plus the dataset's modeled SLA-penalty cost."
            )
        else:
            st.info("No cost trend is available for this selection.")

    st.divider()
    st.subheader("Query workload profile")
    st.caption(
        "These charts count sampled query records in the selected warehouse scope "
        "and simulation period. When All warehouses is selected, the charts aggregate "
        "the sampled query records across every warehouse in the current date range. "
        "The query fact is a reduced sample, not the complete original query population."
    )
    if wh_queries.empty:
        st.warning(
            "No query records match this warehouse and simulation period, or the "
            "query fact table does not contain a warehouse_id field."
        )
    else:
        q1, q2 = st.columns(2)
        with q1:
            if "workload_category_id" in wh_queries.columns:
                workload_summary = summarize_dimension(
                    wh_queries, workload_df, "workload_category_id", "Query records"
                )
                st.markdown("**What kinds of work are being run?**")
                st.caption(
                    "Ad-hoc Analytics = one-off exploration · Interactive BI = dashboards "
                    "and reports · Batch ETL = scheduled data processing."
                )
                if not workload_summary.empty:
                    display_workload = workload_summary.rename(
                        columns={"Category": "Workload type", "Query records": "Queries"}
                    )
                    total_workload_queries = safe_sum(display_workload["Queries"])
                    display_workload["Share of queries"] = (
                        display_workload["Queries"] / total_workload_queries * 100
                        if total_workload_queries else 0
                    )
                    chart_df = display_workload.sort_values("Queries", ascending=False).copy()
                    workload_chart_spec = {
                        "mark": {"type": "bar", "cornerRadiusEnd": 4},
                        "encoding": {
                            "x": {
                                "field": "Queries",
                                "type": "quantitative",
                                "title": "Number of query records",
                                "axis": {"format": ","},
                            },
                            "y": {
                                "field": "Workload type",
                                "type": "nominal",
                                "title": None,
                                "sort": "-x",
                            },
                            "tooltip": [
                                {"field": "Workload type", "type": "nominal", "title": "Workload"},
                                {"field": "Queries", "type": "quantitative", "title": "Query records", "format": ","},
                                {"field": "Share of queries", "type": "quantitative", "title": "Share (%)", "format": ".1f"},
                            ],
                        },
                        "height": max(150, 48 * len(chart_df)),
                    }
                    st.vega_lite_chart(
                        chart_df,
                        workload_chart_spec,
                        width="stretch",
                    )
                    display_workload_table = display_workload[
                        ["Workload type", "Queries", "Share of queries"]
                    ].copy()
                    display_workload_table["Queries"] = display_workload_table["Queries"].map(
                        lambda value: f"{value:,.0f}"
                    )
                    display_workload_table["Share of queries"] = display_workload_table[
                        "Share of queries"
                    ].map(lambda value: f"{value:.1f}%")
                    st.dataframe(
                        display_workload_table,
                        width="stretch",
                        hide_index=True,
                    )
            else:
                st.caption("Workload category information is not available in the query records.")
        with q2:
            if "department_id" in wh_queries.columns:
                dept_summary = summarize_dimension(
                    wh_queries, department_df, "department_id", "Query records"
                )
                st.markdown("**Which business teams submit queries?**")
                st.caption(
                    "This shows query volume by the department associated with each query."
                )
                if not dept_summary.empty:
                    display_dept = dept_summary.head(12).rename(
                        columns={"Category": "Department", "Query records": "Queries"}
                    )
                    total_dept_queries = safe_sum(display_dept["Queries"])
                    display_dept["Share of shown queries"] = (
                        display_dept["Queries"] / total_dept_queries * 100
                        if total_dept_queries else 0
                    )
                    chart_df = display_dept.sort_values("Queries", ascending=False).copy()
                    department_chart_spec = {
                        "mark": {"type": "bar", "cornerRadiusEnd": 4},
                        "encoding": {
                            "x": {
                                "field": "Queries",
                                "type": "quantitative",
                                "title": "Number of query records",
                                "axis": {"format": ","},
                            },
                            "y": {
                                "field": "Department",
                                "type": "nominal",
                                "title": None,
                                "sort": "-x",
                            },
                            "tooltip": [
                                {"field": "Department", "type": "nominal", "title": "Department"},
                                {"field": "Queries", "type": "quantitative", "title": "Query records", "format": ","},
                                {"field": "Share of shown queries", "type": "quantitative", "title": "Share of shown queries (%)", "format": ".1f"},
                            ],
                        },
                        "height": max(180, 42 * len(chart_df)),
                    }
                    st.vega_lite_chart(
                        chart_df,
                        department_chart_spec,
                        width="stretch",
                    )
                    display_dept_table = display_dept[
                        ["Department", "Queries", "Share of shown queries"]
                    ].copy()
                    display_dept_table["Queries"] = display_dept_table["Queries"].map(
                        lambda value: f"{value:,.0f}"
                    )
                    display_dept_table["Share of shown queries"] = display_dept_table[
                        "Share of shown queries"
                    ].map(lambda value: f"{value:.1f}%")
                    st.dataframe(
                        display_dept_table,
                        width="stretch",
                        hide_index=True,
                    )
            else:
                st.caption("Department information is not available in the query records.")

        duration_columns = [
            col for col in ["queued_duration_ms", "execution_duration_ms"]
            if col in wh_queries.columns
        ]
        if duration_columns:
            st.divider()
            st.subheader("How long do queries wait and run?")
            st.caption(
                "Queue wait measures the time before a query starts. Execution time "
                "measures the time spent running after it starts. These are query-level "
                "measurements, not the 15-minute warehouse-window P95 above."
            )
            duration_rows = []
            duration_labels = {
                "queued_duration_ms": "Wait before execution",
                "execution_duration_ms": "Time spent executing",
            }
            duration_series_by_name = {}
            for column in duration_columns:
                values = pd.to_numeric(wh_queries[column], errors="coerce").dropna()
                duration_series_by_name[column] = values
                if values.empty:
                    continue
                duration_rows.append({
                    "Duration measure": duration_labels[column],
                    "Query records": len(values),
                    "Average": format_ms(values.mean()),
                    "Median (50th percentile)": format_ms(values.quantile(0.50)),
                    "90th percentile": format_ms(values.quantile(0.90)),
                    "95th percentile": format_ms(values.quantile(0.95)),
                    "Longest observed": format_ms(values.max()),
                })
            if duration_rows:
                st.dataframe(
                    pd.DataFrame(duration_rows),
                    width="stretch",
                    hide_index=True,
                )
                queued_values = duration_series_by_name.get("queued_duration_ms", pd.Series(dtype=float))
                if not queued_values.empty:
                    zero_wait_share = float((queued_values <= 0).mean() * 100)
                    if zero_wait_share >= 50:
                        st.info(
                            f"In this filtered query sample, {zero_wait_share:.1f}% of records "
                            "have zero recorded queue wait. This can make the median and "
                            "90th/95th percentiles appear as zero even when a smaller group "
                            "of queries waits much longer."
                        )
            with st.expander("What do the percentiles mean?", expanded=False):
                st.markdown(
                    "- **Median (50th percentile):** half of the measured queries are at or below this duration.  \n"
                    "- **90th percentile:** 9 out of 10 measured queries are at or below this duration.  \n"
                    "- **95th percentile:** 95 out of 100 measured queries are at or below this duration.  \n"
                    "- **Longest observed:** the maximum duration in this filtered query sample."
                )

    # Translate the filtered data into short, evidence-based observations.
    st.divider()
    st.subheader("What stands out in this selection?")
    observations = []

    if not wh_queries.empty:
        if "workload_category_id" in wh_queries.columns and not workload_summary.empty:
            top_workload = workload_summary.iloc[0]
            workload_total = safe_sum(workload_summary["Query records"])
            workload_share = (
                float(top_workload["Query records"]) / workload_total * 100
                if workload_total else 0.0
            )
            observations.append(
                f"**Largest workload:** {top_workload.get('Category', top_workload.get('workload_category_id', 'Unknown'))} "
                f"accounts for {workload_share:.1f}% of the query records in this filtered sample."
            )

        if "department_id" in wh_queries.columns and not dept_summary.empty:
            top_department = dept_summary.iloc[0]
            observations.append(
                f"**Most active department:** {top_department.get('Category', top_department.get('department_id', 'Unknown'))} "
                f"has the highest query count in this selection "
                f"({int(top_department['Query records']):,} records)."
            )

        queued_values = pd.to_numeric(
            wh_queries.get("queued_duration_ms", pd.Series(dtype=float)),
            errors="coerce",
        ).dropna()
        if not queued_values.empty:
            zero_wait_share = float((queued_values <= 0).mean() * 100)
            if zero_wait_share >= 50:
                observations.append(
                    f"**Most queries start without recorded waiting:** {zero_wait_share:.1f}% "
                    "of query records in this sample have zero recorded queue wait. "
                    "The remaining records can still include a small number of long waits."
                )
            else:
                observations.append(
                    f"**Queue waiting is common in this sample:** {(100 - zero_wait_share):.1f}% "
                    "of query records have a positive recorded queue wait."
                )
            observations.append(
                f"**Longest query wait:** {format_ms(float(queued_values.max()))} "
                "is the longest recorded wait in the filtered query sample."
            )

    if not wh_windows.empty:
        mean_window_p95 = safe_mean(wh_windows["target_window_p95_queue_ms"])
        max_window_p95 = float(
            pd.to_numeric(wh_windows["target_window_p95_queue_ms"], errors="coerce").max()
        )
        observations.append(
            f"**Average window-level P95 wait:** {format_ms(mean_window_p95)} across the "
            "selected 15-minute windows. This averages window-level P95 measurements; "
            "it is not the average wait of individual queries."
        )
        if pd.notna(max_window_p95):
            observations.append(
                f"**Highest 15-minute queue measure:** {format_ms(max_window_p95)}. "
                "This identifies a window to investigate; it does not by itself explain the cause."
            )

        penalty_column = "target_window_sla_penalty_cost_usd"
        if penalty_column in wh_windows.columns:
            penalty_total = safe_sum(wh_windows[penalty_column])
            if penalty_total > 0:
                observations.append(
                    f"**SLA penalties are present:** the selected period contains "
                    f"${penalty_total:,.2f} in modeled SLA-penalty cost, in addition to compute expenditure."
                )

    if observations:
        for observation in observations[:5]:
            st.markdown(f"- {observation}")
    else:
        st.caption("There are not enough matching records to generate observations for this selection.")

    st.divider()
    st.subheader("Warehouse performance by 15-minute window")
    st.caption(
        (
            "Each row represents one 15-minute interval for one warehouse. "
            if selected_warehouse == "All warehouses"
            else "Each row represents one 15-minute interval for this warehouse. "
        )
        + "Use the first view to find the largest queue waits, or the second to review "
        "the most recent simulation windows."
    )
    detail_column_candidates = [
        "warehouse_id" if selected_warehouse == "All warehouses" else None,
        "window_start_ts",
        "pit_active_query_count_t0",
            "pit_queued_query_count_t0",
            "target_window_p95_queue_ms",
            "target_window_sla_breach_count",
            "target_window_compute_cost_usd",
            "target_window_sla_penalty_cost_usd",
            "target_window_total_cost_usd",
        ]
    detail_columns = [
        col for col in detail_column_candidates
        if col is not None and col in wh_windows.columns
    ]

    def build_window_display(source: pd.DataFrame) -> pd.DataFrame:
        detail = source[detail_columns].copy()
        display_detail = pd.DataFrame(index=detail.index)
        if selected_warehouse == "All warehouses" and "warehouse_id" in detail.columns:
            display_detail["Warehouse"] = detail["warehouse_id"].astype(str)
        display_detail["Window start (UTC)"] = detail["window_start_ts"].dt.strftime(
            "%Y-%m-%d %H:%M"
        )
        count_columns = [
            ("pit_active_query_count_t0", "Active queries at window start"),
            ("pit_queued_query_count_t0", "Queued queries at window start"),
            ("target_window_sla_breach_count", "SLA breaches"),
        ]
        for source_column, label in count_columns:
            if source_column in detail.columns:
                display_detail[label] = pd.to_numeric(
                    detail[source_column], errors="coerce"
                ).fillna(0).map(lambda value: f"{value:,.0f}")
        if "target_window_p95_queue_ms" in detail.columns:
            display_detail["P95 queue wait"] = detail[
                "target_window_p95_queue_ms"
            ].map(format_ms)
        money_columns = [
            ("target_window_compute_cost_usd", "Compute cost"),
            ("target_window_sla_penalty_cost_usd", "SLA penalty cost"),
            ("target_window_total_cost_usd", "Total operating cost"),
        ]
        for source_column, label in money_columns:
            if source_column in detail.columns:
                display_detail[label] = pd.to_numeric(
                    detail[source_column], errors="coerce"
                ).map(lambda value: f"${value:,.2f}" if pd.notna(value) else "—")
        return display_detail

    if not wh_windows.empty and detail_columns:
        highest_tab, recent_tab = st.tabs(["Highest queue waits", "Most recent windows"])
        with highest_tab:
            highest = wh_windows.nlargest(
                100, "target_window_p95_queue_ms"
            ).sort_values("target_window_p95_queue_ms", ascending=False)
            st.dataframe(build_window_display(highest), width="stretch", hide_index=True)
            st.caption(
                "Top 100 windows ranked by P95 queue wait across the selected warehouse scope and period."
            )
        with recent_tab:
            recent = wh_windows.sort_values(
                "window_start_ts", ascending=False
            ).head(100)
            st.dataframe(build_window_display(recent), width="stretch", hide_index=True)
            st.caption("Latest 100 warehouse windows in the selected simulation period.")
    else:
        st.info("No decision-window records are available for this selection.")

    st.info(
        "Interpretation note: these are synthetic simulation results, not live "
        "production telemetry. High queue waits identify windows worth investigating; "
        "they do not by themselves explain the cause."
    )


# ============================================================
# 03. DECISION INTELLIGENCE
# ============================================================

elif page == "Decision Intelligence":
    st.title("Decision Intelligence")
    st.caption(
        "Prioritize warehouse windows that deserve attention using the selected "
        "Selected models, historical hold-out predictions, and transparent review rules."
    )

    st.info(
        "This page replaces the earlier configuration what-if simulator. "
        "It uses predictions saved from the chronological final-test period "
        "rather than inventing outcomes for arbitrary setting combinations. "
        "The data are synthetic and historical; this is not a live forecast or an "
        "automatic optimizer."
    )

    required_error_columns = {
        "warehouse_id", "window_start_ts", "KPI",
        "actual", "predicted", "absolute_error",
    }
    missing_error_columns = required_error_columns - set(final_test_errors_df.columns)
    if final_test_errors_df.empty or missing_error_columns:
        st.warning(
            "The final-test prediction file is unavailable or incomplete. "
            "The page needs validation/results/final_test_prediction_errors.csv with "
            "warehouse, window, KPI, actual, and predicted columns."
        )
        if missing_error_columns:
            st.caption(
                "Missing columns: " + ", ".join(sorted(missing_error_columns))
            )
        st.stop()

    holdout_errors = final_test_errors_df.copy()
    holdout_errors["warehouse_id"] = holdout_errors["warehouse_id"].astype(str)
    holdout_errors["window_start_ts"] = pd.to_datetime(
        holdout_errors["window_start_ts"], utc=True, errors="coerce"
    )
    holdout_errors["actual"] = pd.to_numeric(
        holdout_errors["actual"], errors="coerce"
    )
    holdout_errors["predicted"] = pd.to_numeric(
        holdout_errors["predicted"], errors="coerce"
    )
    holdout_errors = holdout_errors.dropna(
        subset=["warehouse_id", "window_start_ts", "KPI", "actual", "predicted"]
    )

    kpi_names = {
        "queue_latency_ms": "p95_queue",
        "sla_breach_count": "sla_breaches",
        "compute_cost_usd": "compute_cost",
    }
    available_kpis = set(holdout_errors["KPI"].astype(str).unique())
    missing_kpis = set(kpi_names) - available_kpis
    if missing_kpis:
        st.warning(
            "The final-test file does not contain predictions for all three project KPIs: "
            + ", ".join(sorted(missing_kpis))
        )
        st.stop()

    join_keys = ["warehouse_id", "window_start_ts"]

    predicted_wide = (
        holdout_errors.pivot_table(
            index=join_keys, columns="KPI", values="predicted", aggfunc="first"
        )
        .rename(columns={
            "queue_latency_ms": "predicted_p95_queue_ms",
            "sla_breach_count": "predicted_sla_breaches",
            "compute_cost_usd": "predicted_compute_cost_usd",
        })
        .reset_index()
    )
    actual_wide = (
        holdout_errors.pivot_table(
            index=join_keys, columns="KPI", values="actual", aggfunc="first"
        )
        .rename(columns={
            "queue_latency_ms": "observed_p95_queue_ms",
            "sla_breach_count": "observed_sla_breaches",
            "compute_cost_usd": "observed_compute_cost_usd",
        })
        .reset_index()
    )

    holdout = predicted_wide.merge(actual_wide, on=join_keys, how="inner")

    # Attach the point-in-time context that was available to the model.
    # This describes the operating conditions; it is not a causal explanation.
    context_columns = [
        "pit_active_query_count_t0",
        "pit_queued_query_count_t0",
        "pit_rolling_p95_queue_ms_t0",
        "pit_completed_queries_prev_15m",
        "pit_pending_dag_triggers_count",
        "pit_daily_warehouse_budget_remaining_usd",
        "action_min_clusters",
        "action_max_clusters",
        "action_auto_suspend_sec",
        "action_deferred_dag_count",
        "action_warehouse_size",
    ]
    available_context_columns = [
        column for column in context_columns if column in model_features_df.columns
    ]
    if available_context_columns:
        model_context = model_features_df[
            join_keys + available_context_columns
        ].copy()
        model_context["warehouse_id"] = model_context["warehouse_id"].astype(str)
        model_context["window_start_ts"] = pd.to_datetime(
            model_context["window_start_ts"], utc=True, errors="coerce"
        )
        model_context = model_context.drop_duplicates(subset=join_keys)
        holdout = holdout.merge(
            model_context, on=join_keys, how="left", validate="one_to_one"
        )

    numeric_prediction_columns = [
        "predicted_p95_queue_ms",
        "predicted_sla_breaches",
        "predicted_compute_cost_usd",
        "observed_p95_queue_ms",
        "observed_sla_breaches",
        "observed_compute_cost_usd",
    ]
    for column in numeric_prediction_columns:
        holdout[column] = pd.to_numeric(holdout[column], errors="coerce")

    holdout = holdout.dropna(
        subset=[
            "window_start_ts",
            "predicted_p95_queue_ms",
            "predicted_sla_breaches",
            "predicted_compute_cost_usd",
        ]
    )

    # Apply the same global warehouse and date filters used by the other pages.
    holdout_scope = holdout[
        (holdout["window_start_ts"].dt.date >= start_date)
        & (holdout["window_start_ts"].dt.date <= end_date)
    ].copy()
    if warehouse_filter != "All warehouses":
        holdout_scope = holdout_scope[
            holdout_scope["warehouse_id"] == warehouse_filter
        ].copy()

    if holdout_scope.empty:
        st.warning(
            "No final-test prediction windows match the current global filters. "
            "The final-test period covers only the later chronological portion of the "
            "simulation. Expand the date range or select another warehouse."
        )
        st.stop()

    available_focus_warehouses = sorted(
        holdout_scope["warehouse_id"].dropna().unique().tolist()
    )
    focus_options = ["All warehouses"] + available_focus_warehouses
    default_focus = (
        warehouse_filter
        if warehouse_filter in available_focus_warehouses
        else "All warehouses"
    )
    # Use a filter-scoped widget key so the local focus resets when the global
    # warehouse filter changes. This makes All warehouses synchronize just as
    # reliably as an individual warehouse selection.
    decision_focus_widget_key = (
        "decision_intelligence_warehouse_v9__"
        + str(warehouse_filter).strip().replace(" ", "_")
    )
    focus_warehouse = st.selectbox(
        "Warehouse focus",
        focus_options,
        index=focus_options.index(default_focus),
        key=decision_focus_widget_key,
        help=(
            "Choose one warehouse to investigate, or keep all warehouses "
            "to compare the enterprise-wide hold-out sample. The global date "
            "and warehouse filters determine the available hold-out windows."
        ),
    )

    analysis = holdout_scope.copy()
    if focus_warehouse != "All warehouses":
        analysis = analysis[
            analysis["warehouse_id"] == focus_warehouse
        ].copy()

    analysis = analysis.sort_values(
        ["window_start_ts", "warehouse_id"]
    ).reset_index(drop=True)

    # Quantile thresholds are relative screening rules, not contractual SLAs.
    # They are calculated over the current global scope so warehouse focus
    # can be compared against the same reference population.
    queue_reference = pd.to_numeric(
        holdout_scope["predicted_p95_queue_ms"], errors="coerce"
    ).dropna()
    cost_reference = pd.to_numeric(
        holdout_scope["predicted_compute_cost_usd"], errors="coerce"
    ).dropna()

    queue_top_decile_threshold = (
        float(queue_reference.quantile(0.90))
        if not queue_reference.empty else float("inf")
    )
    cost_top_quartile_threshold = (
        float(cost_reference.quantile(0.75))
        if not cost_reference.empty else float("inf")
    )

    def priority_signals(row: pd.Series) -> str:
        signals = []
        if float(row["predicted_sla_breaches"]) > 0:
            signals.append("Predicted SLA breaches")
        if float(row["predicted_p95_queue_ms"]) > queue_top_decile_threshold:
            signals.append("Above 90th-percentile predicted queue")
        if float(row["predicted_compute_cost_usd"]) > cost_top_quartile_threshold:
            signals.append("Above 75th-percentile predicted compute cost")
        return "; ".join(signals) if signals else "No elevated signal"

    def suggested_follow_up(row: pd.Series) -> str:
        has_sla_risk = float(row["predicted_sla_breaches"]) > 0
        has_queue_risk = (
            float(row["predicted_p95_queue_ms"]) > queue_top_decile_threshold
        )
        has_cost_signal = (
            float(row["predicted_compute_cost_usd"]) > cost_top_quartile_threshold
        )

        if has_sla_risk and has_queue_risk:
            return (
                "Review the workload mix, queue pressure, and capacity available "
                "during this interval. Confirm the affected workload and SLA before "
                "considering an operational change."
            )
        if has_sla_risk:
            return (
                "Review the jobs and workload categories active in this interval. "
                "Check their service targets and scheduling before considering a change."
            )
        if has_queue_risk:
            return (
                "Investigate active and waiting query demand, recent queue history, "
                "and cluster availability around this interval."
            )
        if has_cost_signal:
            return (
                "Review compute spend alongside workload duration and warehouse "
                "activity. Check whether idle capacity or suspend settings merit review."
            )
        return (
            "Continue monitoring. This window did not trigger the current "
            "SLA, queue, or relative-cost screening rules."
        )

    analysis["Priority signals"] = analysis.apply(priority_signals, axis=1)
    analysis["Suggested follow-up"] = analysis.apply(suggested_follow_up, axis=1)

    total_windows = len(analysis)
    windows_with_sla_risk = int(
        (analysis["predicted_sla_breaches"] > 0).sum()
    )
    total_predicted_breaches = safe_sum(analysis["predicted_sla_breaches"])
    mean_predicted_queue = safe_mean(analysis["predicted_p95_queue_ms"])
    total_predicted_compute = safe_sum(analysis["predicted_compute_cost_usd"])

    st.subheader("Hold-out period risk snapshot")
    holdout_start = holdout_scope["window_start_ts"].min()
    holdout_end = holdout_scope["window_start_ts"].max()
    if pd.notna(holdout_start) and pd.notna(holdout_end):
        st.caption(
            f"Prediction coverage in the current global filter: "
            f"{holdout_start.strftime('%Y-%m-%d %H:%M UTC')} to "
            f"{holdout_end.strftime('%Y-%m-%d %H:%M UTC')}."
        )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Windows with predictions",
        f"{total_windows:,}",
        help=(
            "Number of warehouse-level 15-minute windows in the selected "
            "chronological final-test period and current filters."
        ),
    )
    m2.metric(
        "Windows with predicted SLA risk",
        f"{windows_with_sla_risk:,}",
        help=(
            "Count of 15-minute warehouse windows where the selected model predicted "
            "one or more SLA-breach events. This is a count-based model output, not a probability."
        ),
    )
    m3.metric(
        "Mean predicted P95 queue",
        format_ms(mean_predicted_queue),
        help="Average of the predicted 95th-percentile queue wait across these 15-minute windows.",
    )
    m4.metric(
        "Predicted compute cost",
        f"${total_predicted_compute:,.2f}",
        help="Sum of predicted compute cost across the selected hold-out windows; not total operating cost.",
    )
    st.caption(
        f"The selected models predict approximately {total_predicted_breaches:,.0f} "
        "SLA-breach events across this hold-out sample. For each row, the SLA output "
        "is the predicted number of breach events within that 15-minute warehouse window; "
        "it is not a probability, percentage, or live alert. These are model estimates "
        "for historical synthetic windows, not observed future events."
    )

    st.divider()
    st.subheader("Predicted results compared with observed hold-out outcomes")
    st.caption(
        "The final-test period is a later time block kept separate during model "
        "selection. The charts compare each selected model's prediction with the "
        "synthetic outcome that was subsequently recorded for the same window."
    )

    daily = analysis.copy()
    daily["Simulation day (UTC)"] = daily["window_start_ts"].dt.floor("D")
    daily_summary = (
        daily.groupby("Simulation day (UTC)")
        .agg(
            **{
                "Predicted P95 queue (min)": (
                    "predicted_p95_queue_ms",
                    "mean",
                ),
                "Observed P95 queue (min)": (
                    "observed_p95_queue_ms",
                    "mean",
                ),
                "Predicted SLA breach events": (
                    "predicted_sla_breaches",
                    "sum",
                ),
                "Observed SLA breach events": (
                    "observed_sla_breaches",
                    "sum",
                ),
                "Predicted compute cost ($)": (
                    "predicted_compute_cost_usd",
                    "sum",
                ),
                "Observed compute cost ($)": (
                    "observed_compute_cost_usd",
                    "sum",
                ),
            }
        )
        .sort_index()
    )
    for column in [
        "Predicted P95 queue (min)",
        "Observed P95 queue (min)",
    ]:
        daily_summary[column] = daily_summary[column] / 60_000

    chart_queue, chart_sla, chart_cost = st.columns(3)
    with chart_queue:
        st.markdown("**Queue latency**")
        st.line_chart(
            daily_summary[
                ["Predicted P95 queue (min)", "Observed P95 queue (min)"]
            ],
            height=260,
        )
        st.caption("Daily mean P95 queue across 15-minute windows.")
    with chart_sla:
        st.markdown("**SLA breach events**")
        st.line_chart(
            daily_summary[
                ["Predicted SLA breach events", "Observed SLA breach events"]
            ],
            height=260,
        )
        st.caption("Daily sums of predicted and observed breach-event counts.")
    with chart_cost:
        st.markdown("**Compute cost**")
        st.line_chart(
            daily_summary[
                ["Predicted compute cost ($)", "Observed compute cost ($)"]
            ],
            height=260,
        )
        st.caption("Daily compute-cost sums; SLA penalties are excluded.")

    st.subheader("Compute-cost prediction variation check")
    predicted_cost_values = pd.to_numeric(
        analysis["predicted_compute_cost_usd"], errors="coerce"
    ).dropna()
    observed_cost_values = pd.to_numeric(
        analysis["observed_compute_cost_usd"], errors="coerce"
    ).dropna()
    predicted_cost_std = (
        float(predicted_cost_values.std(ddof=0))
        if not predicted_cost_values.empty else 0.0
    )
    observed_cost_std = (
        float(observed_cost_values.std(ddof=0))
        if not observed_cost_values.empty else 0.0
    )
    predicted_cost_unique = int(predicted_cost_values.round(2).nunique())
    observed_cost_unique = int(observed_cost_values.round(2).nunique())

    cost_diag_1, cost_diag_2, cost_diag_3, cost_diag_4 = st.columns(4)
    cost_diag_1.metric(
        "Distinct predicted amounts",
        f"{predicted_cost_unique:,}",
        help="Number of different predicted per-window cost values, rounded to cents, in the selected hold-out sample.",
    )
    cost_diag_2.metric(
        "Predicted cost range",
        (
            f"${predicted_cost_values.min():,.2f}–${predicted_cost_values.max():,.2f}"
            if not predicted_cost_values.empty else "Not available"
        ),
    )
    cost_diag_3.metric(
        "Predicted cost SD",
        f"${predicted_cost_std:,.2f}",
        help="Standard deviation of predicted per-window compute costs in the selected sample.",
    )
    cost_diag_4.metric(
        "Observed cost SD",
        f"${observed_cost_std:,.2f}",
        help="Standard deviation of observed synthetic per-window compute costs in the same sample.",
    )

    warehouse_cost_variation = (
        analysis.groupby("warehouse_id")
        .agg(
            Windows=("predicted_compute_cost_usd", "size"),
            Predicted_mean=("predicted_compute_cost_usd", "mean"),
            Predicted_min=("predicted_compute_cost_usd", "min"),
            Predicted_max=("predicted_compute_cost_usd", "max"),
            Predicted_SD=("predicted_compute_cost_usd", "std"),
            Observed_mean=("observed_compute_cost_usd", "mean"),
            Observed_SD=("observed_compute_cost_usd", "std"),
        )
        .reset_index()
        .rename(
            columns={
                "warehouse_id": "Warehouse",
                "Predicted_mean": "Mean predicted ($)",
                "Predicted_min": "Minimum predicted ($)",
                "Predicted_max": "Maximum predicted ($)",
                "Predicted_SD": "Predicted SD ($)",
                "Observed_mean": "Mean observed ($)",
                "Observed_SD": "Observed SD ($)",
            }
        )
    )
    warehouse_cost_variation = warehouse_cost_variation.round(2)
    st.dataframe(
        warehouse_cost_variation,
        width="stretch",
        hide_index=True,
    )

    flat_prediction_warehouses = int(
        (
            (warehouse_cost_variation["Maximum predicted ($)"]
             - warehouse_cost_variation["Minimum predicted ($)"]).abs() < 0.01
        ).sum()
    )
    warehouse_count_for_cost = len(warehouse_cost_variation)
    if predicted_cost_unique <= 1 and observed_cost_unique > 1:
        st.warning(
            "Predicted compute cost is constant to the nearest cent in this selection, "
            "while observed costs vary. Treat the cost output as low-granularity and "
            "review the final-test error results before relying on it for decisions."
        )
    elif flat_prediction_warehouses > 0:
        st.info(
            f"Predicted per-window cost is constant to the nearest cent within "
            f"{flat_prediction_warehouses} of {warehouse_count_for_cost} warehouse(s) "
            "in this selection. Compare the warehouse-level spread with observed costs "
            "and the chronological final-test errors."
        )
    else:
        st.caption(
            "Predicted costs vary within each warehouse in the selected sample. "
            "The table compares their spread with observed synthetic costs."
        )
    if observed_cost_std > 0:
        predicted_to_observed_spread_pct = predicted_cost_std / observed_cost_std * 100
        if predicted_to_observed_spread_pct < 100:
            spread_interpretation = (
                "The model's per-window predictions vary less than the observed costs, "
                "so individual cost spikes may be understated even when the average is close."
            )
        elif predicted_to_observed_spread_pct > 100:
            spread_interpretation = (
                "The model's per-window predictions vary more than the observed costs "
                "in this selected sample."
            )
        else:
            spread_interpretation = (
                "The overall predicted and observed per-window cost spreads are similar "
                "in this selected sample."
            )
        st.info(
            f"**Prediction spread compared with observed spread:** the predicted "
            f"standard deviation is {predicted_to_observed_spread_pct:,.1f}% of the "
            f"observed standard deviation ({'narrower' if predicted_to_observed_spread_pct < 100 else 'wider' if predicted_to_observed_spread_pct > 100 else 'similar'}). "
            f"{spread_interpretation}"
        )
    else:
        st.info(
            "Observed per-window costs have no variation in this selected sample, "
            "so a predicted-to-observed spread comparison is not informative."
        )

    st.caption(
        "This is a descriptive variation check, not a test of model causality or "
        "proof that predictions are based on warehouse averages. Tree-based models "
        "can produce repeated values when multiple records reach the same model leaf."
    )

    st.divider()
    st.subheader("Windows to investigate first")
    st.caption(
        "Priority flags use transparent rules: any predicted SLA breach is flagged; "
        "queue values above the 90th percentile and compute costs above the 75th percentile of the current "
        "global selection are also flagged. These are relative screening thresholds, "
        "not official service-level limits."
    )

    flagged = analysis[
        analysis["Priority signals"] != "No elevated signal"
    ].copy()

    sort_columns = [
        "predicted_sla_breaches",
        "predicted_p95_queue_ms",
        "predicted_compute_cost_usd",
    ]
    flagged = flagged.sort_values(
        sort_columns, ascending=[False, False, False]
    )

    if flagged.empty:
        st.success(
            "No windows met the current screening rules in this selection. "
            "You can still review the prediction-versus-observation charts above."
        )
    else:
        display_flagged = flagged.head(25).copy()
        display_flagged["Window (UTC)"] = display_flagged[
            "window_start_ts"
        ].dt.strftime("%Y-%m-%d %H:%M")
        display_flagged["Predicted P95 queue"] = display_flagged[
            "predicted_p95_queue_ms"
        ].map(format_ms)
        display_flagged["Predicted SLA breach events"] = display_flagged[
            "predicted_sla_breaches"
        ].map(lambda value: f"{value:,.0f}")
        display_flagged["Predicted compute cost"] = display_flagged[
            "predicted_compute_cost_usd"
        ].map(lambda value: f"${value:,.2f}")
        st.dataframe(
            display_flagged[
                [
                    "warehouse_id",
                    "Window (UTC)",
                    "Priority signals",
                    "Predicted P95 queue",
                    "Predicted SLA breach events",
                    "Predicted compute cost",
                ]
            ].rename(columns={"warehouse_id": "Warehouse"}),
            width="stretch",
            hide_index=True,
        )
        st.caption("Showing up to 25 highest-priority windows in the selected view.")

        st.subheader("Suggested follow-up for the highest-priority windows")
        st.caption(
            "The full investigation table above lists up to 25 windows. The five "
            "highest-priority items are expanded below so each recommendation remains readable."
        )
        recommendation_rows = display_flagged.head(5)
        for _, recommendation in recommendation_rows.iterrows():
            with st.container(border=True):
                recommendation_left, recommendation_right = st.columns([1, 2.4])
                with recommendation_left:
                    st.markdown(f"**{recommendation['warehouse_id']}**")
                    st.caption(
                        recommendation['window_start_ts'].strftime('%Y-%m-%d %H:%M UTC')
                    )
                    st.caption(str(recommendation["Priority signals"]))
                with recommendation_right:
                    metric_breach, metric_queue = st.columns(2)
                    metric_breach.metric(
                        "Predicted SLA breach events",
                        f"{float(recommendation['predicted_sla_breaches']):,.0f}",
                        help="Model-estimated breach-event count for this 15-minute warehouse window; not a probability.",
                    )
                    metric_queue.metric(
                        "Predicted P95 queue",
                        format_ms(float(recommendation["predicted_p95_queue_ms"])),
                        help="Model-estimated P95 queue wait for this 15-minute warehouse window.",
                    )
                    st.write(str(recommendation["Suggested follow-up"]))

    st.divider()
    st.subheader("Inspect the operating context")
    st.caption(
        "Choose a final-test window to see the point-in-time information supplied "
        "to the model. These fields provide context for investigation; they do not "
        "prove what caused a prediction or an observed outcome."
    )

    inspect_pool = (
        flagged.copy() if not flagged.empty
        else analysis.sort_values(
            ["predicted_p95_queue_ms", "predicted_compute_cost_usd"],
            ascending=[False, False],
        ).copy()
    )

    # Apply the warehouse focus again at the inspection control boundary. This
    # defensive filter ensures the inspected window always belongs to the
    # selected focus, even if upstream filtering or widget state changes.
    if focus_warehouse != "All warehouses":
        inspect_pool = inspect_pool[
            inspect_pool["warehouse_id"].astype(str) == str(focus_warehouse)
        ].copy()

    if inspect_pool.empty:
        inspect_pool = analysis.copy()

    inspect_pool = inspect_pool.head(100).reset_index(drop=True)

    def describe_window(index: int) -> str:
        row = inspect_pool.loc[index]
        return (
            f"{row['warehouse_id']} · "
            f"{row['window_start_ts'].strftime('%Y-%m-%d %H:%M UTC')} · "
            f"{row['Priority signals']}"
        )

    # A warehouse-specific widget key resets the selected window whenever
    # Warehouse focus changes, instead of carrying a stale selection forward.
    inspection_widget_key = (
        "decision_intelligence_window_"
        + str(focus_warehouse).strip().replace(" ", "_")
    )
    selected_inspection = st.selectbox(
        "Window to inspect",
        list(range(len(inspect_pool))),
        index=0,
        format_func=describe_window,
        key=inspection_widget_key,
    )
    inspected = inspect_pool.loc[selected_inspection]

    if focus_warehouse != "All warehouses" and str(inspected["warehouse_id"]) != str(focus_warehouse):
        st.error(
            "The selected inspection window does not match the warehouse focus. "
            "Please choose the window again."
        )
        st.stop()

    outcome_left, outcome_middle, outcome_right = st.columns(3)
    outcome_left.metric(
        "Predicted P95 queue wait",
        format_ms(inspected["predicted_p95_queue_ms"]),
    )
    outcome_middle.metric(
        "Predicted SLA breach events",
        f"{inspected['predicted_sla_breaches']:,.0f}",
        help="Predicted number of SLA-breach events in this 15-minute warehouse window; not a probability.",
    )
    outcome_right.metric(
        "Predicted compute cost",
        f"${inspected['predicted_compute_cost_usd']:,.2f}",
    )

    context_rows = [
        (
            "Active queries at window start",
            "Queries already running when the 15-minute window began.",
            "pit_active_query_count_t0",
        ),
        (
            "Queued queries at window start",
            "Queries waiting to start because capacity was not immediately available.",
            "pit_queued_query_count_t0",
        ),
        (
            "Recent queue history",
            "Four-window lagged average proxy based on earlier completed windows; not a current wait measurement.",
            "pit_rolling_p95_queue_ms_t0",
        ),
        (
            "Queries completed in prior 15 minutes",
            "A simple indicator of recent workload throughput.",
            "pit_completed_queries_prev_15m",
        ),
        (
            "Pending scheduled workflow triggers",
            "Scheduled data-workflow starts awaiting processing; DAG refers to a workflow dependency graph.",
            "pit_pending_dag_triggers_count",
        ),
        (
            "Daily warehouse budget remaining",
            "Modeled remaining daily budget at the start of the window.",
            "pit_daily_warehouse_budget_remaining_usd",
        ),
        (
            "Warehouse size",
            "Configured compute size recorded for this window.",
            "action_warehouse_size",
        ),
        (
            "Minimum / maximum clusters",
            "Configured lower and upper bounds on cluster count.",
            None,
        ),
        (
            "Auto-suspend delay",
            "Number of idle seconds before the warehouse can suspend.",
            "action_auto_suspend_sec",
        ),
        (
            "Deferred scheduled workflows",
            "Number of scheduled workflow triggers deferred in this window.",
            "action_deferred_dag_count",
        ),
    ]

    def context_value(row: pd.Series, field: str | None) -> str:
        if field is None:
            minimum = row.get("action_min_clusters", None)
            maximum = row.get("action_max_clusters", None)
            if pd.isna(minimum) or pd.isna(maximum):
                return "Not available"
            return f"{numeric_value(minimum)} / {numeric_value(maximum)}"
        value = row.get(field, None)
        if value is None or pd.isna(value):
            return "Not available"
        if field == "pit_rolling_p95_queue_ms_t0":
            return format_ms(float(value))
        if field == "pit_daily_warehouse_budget_remaining_usd":
            return f"${float(value):,.2f}"
        if field == "action_auto_suspend_sec":
            return f"{numeric_value(value):,} sec"
        if field == "action_warehouse_size":
            return str(value)
        return f"{numeric_value(value):,}"

    context_display = pd.DataFrame(
        [
            {
                "Operating measure": label,
                "Value": context_value(inspected, field),
                "What it means": definition,
            }
            for label, definition, field in context_rows
        ]
    )
    st.dataframe(
        context_display,
        width="stretch",
        hide_index=True,
    )

    st.markdown("**Suggested next step for this window**")
    st.write(inspected["Suggested follow-up"])

    st.caption(
        "Interpretation guardrail: these recommendations identify what an analyst "
        "could investigate next. They do not prove root cause, prescribe a guaranteed "
        "configuration, or estimate realized savings. SLA predictions are event counts "
        "for a 15-minute warehouse window, not breach probabilities."
    )


# ============================================================
# 04. MODEL INTELLIGENCE & VALIDATION
# ============================================================

elif page == "Model Intelligence & Validation":
    st.title("Model Intelligence & Validation")
    st.caption(
        "Understand which models were selected, how they performed on the final test set, "
        "and which predictors were globally informative in the model-training analysis."
    )

    # Display labels and value formatting keep unlike KPI units separate.
    kpi_display = {
        "queue_latency_ms": "P95 queue latency",
        "sla_breach_count": "SLA breach count",
        "compute_cost_usd": "Compute cost",
    }
    model_display = {
        "random_forest_reference": "Random Forest reference configuration",
        "revised_extra_trees": "Revised Extra Trees",
        "training_mean_baseline": "Training-mean baseline",
    }

    def selected_flag(value: Any) -> bool:
        return str(value).strip().lower() in {"true", "1", "yes", "selected"}

    def format_kpi_metric(value: Any, kpi: Any) -> str:
        if value is None or pd.isna(value):
            return "Not available"
        number = float(value)
        if kpi == "queue_latency_ms":
            return format_ms(number)
        if kpi == "sla_breach_count":
            return f"{number:,.3f} events"
        if kpi == "compute_cost_usd":
            return f"${number:,.3f}"
        return f"{number:,.3f}"

    def friendly_kpi(value: Any) -> str:
        return kpi_display.get(str(value), str(value).replace("_", " ").title())

    if not model_comparison_df.empty:
        st.subheader("Model candidate comparison")
        st.caption(
            "Model selection was based on validation MAE. Final-test metrics were calculated "
            "after model selection. The final test set was not used to choose the model. "
            "Queue errors are shown as time, SLA errors as event counts, and cost errors in dollars."
        )

        display_comparison = model_comparison_df.copy()
        if "KPI" in display_comparison.columns:
            display_comparison["KPI"] = display_comparison["KPI"].map(friendly_kpi)
        if "model" in display_comparison.columns:
            display_comparison["model"] = display_comparison["model"].map(
                lambda value: model_display.get(str(value), str(value).replace("_", " ").title())
            )
        if "selected" in display_comparison.columns:
            display_comparison["selected"] = display_comparison["selected"].map(
                lambda value: "Selected" if selected_flag(value) else "Not selected"
            )

        # Validation and test errors are formatted in the native units of each target.
        if "KPI" in model_comparison_df.columns:
            for metric_column in ["validation_MAE", "MAE", "RMSE"]:
                if metric_column in display_comparison.columns:
                    raw_values = model_comparison_df[metric_column]
                    raw_kpis = model_comparison_df["KPI"]
                    display_comparison[metric_column] = [
                        format_kpi_metric(value, kpi)
                        for value, kpi in zip(raw_values, raw_kpis)
                    ]
        if "R2" in display_comparison.columns:
            display_comparison["R2"] = pd.to_numeric(
                display_comparison["R2"], errors="coerce"
            ).map(lambda value: f"{value:.4f}" if pd.notna(value) else "Not available")

        display_comparison = display_comparison.rename(
            columns={
                "model": "Candidate model",
                "selected": "Validation selection",
                "validation_MAE": "Validation MAE",
                "MAE": "Final-test MAE",
                "RMSE": "Final-test RMSE",
                "R2": "Final-test R²",
            }
        )
        st.dataframe(display_comparison, width="stretch", hide_index=True)

        selected_rows = model_comparison_df.copy()
        if "selected" in selected_rows.columns:
            selected_rows = selected_rows[
                selected_rows["selected"].apply(selected_flag)
            ]
        if not selected_rows.empty and "KPI" in selected_rows.columns:
            st.subheader("Selected model final-test error by KPI")
            st.caption(
                "Mean absolute error (MAE) is displayed separately for each target because "
                "the three KPIs use different units and should not share one numeric axis."
            )
            selected_kpi_order = [
                "queue_latency_ms",
                "sla_breach_count",
                "compute_cost_usd",
            ]
            metric_columns = st.columns(3)
            metric_card_labels = {
                "queue_latency_ms": "P95 queue MAE",
                "sla_breach_count": "SLA breach-count MAE",
                "compute_cost_usd": "Compute-cost MAE",
            }
            for index, kpi in enumerate(selected_kpi_order):
                match = selected_rows[selected_rows["KPI"].astype(str) == kpi]
                if match.empty:
                    metric_columns[index].metric(metric_card_labels[kpi], "Not available")
                    continue
                row = match.iloc[0]
                metric_columns[index].metric(
                    metric_card_labels[kpi],
                    format_kpi_metric(row.get("MAE"), kpi),
                    help=(
                        "Mean absolute error on the chronological final-test period. "
                        "This is a synthetic-data evaluation, not a production performance guarantee."
                    ),
                )
                rmse_text = format_kpi_metric(row.get("RMSE"), kpi)
                r2_value = pd.to_numeric(pd.Series([row.get("R2")]), errors="coerce").iloc[0]
                r2_text = f"{r2_value:.4f}" if pd.notna(r2_value) else "Not available"
                metric_columns[index].caption(
                    f"Test RMSE: {rmse_text}  ·  Test R²: {r2_text}"
                )
    else:
        st.warning("Model candidate comparison file is not available.")

    st.divider()
    st.subheader("Global predictor importance")
    st.caption(
        "The supplied permutation-importance artifact was produced by the earlier model-training pipeline. "
        "It represents global predictive usefulness, not causation, and is not a separately "
        "recomputed importance analysis for the chronologically validated models. Larger values indicate "
        "a greater change in the model evaluation score when that predictor is shuffled; "
        "the scores are not percentages."
    )
    if not predictor_importance_df.empty:
        predictor_labels = {
            "warehouse_id": "Warehouse ID",
            "pit_daily_warehouse_budget_remaining_usd": "Daily budget remaining",
            "action_auto_suspend_sec": "Auto-suspend delay",
            "pit_completed_queries_prev_15m": "Queries completed in prior 15 min",
            "pit_rolling_p95_queue_ms_t0": "Recent queue history (lagged)",
            "pit_queued_query_count_t0": "Queued queries at window start",
            "pit_active_query_count_t0": "Active queries at window start",
            "action_warehouse_size": "Warehouse size",
            "pit_pending_dag_triggers_count": "Pending workflow triggers",
            "action_max_clusters": "Maximum clusters",
            "action_min_clusters": "Minimum clusters",
            "action_deferred_dag_count": "Deferred workflow triggers",
        }
        model_options = sorted(predictor_importance_df["model"].dropna().unique().tolist())
        selected_model_name = st.selectbox(
            "Predictive target",
            model_options,
            format_func=lambda value: KPI_LABELS.get(value, value),
            key="importance_model",
        )
        importance_view = predictor_importance_df[
            predictor_importance_df["model"] == selected_model_name
        ].sort_values("importance_mean", ascending=False).copy()
        importance_view["Predictor label"] = importance_view["predictor"].map(
            lambda value: predictor_labels.get(
                str(value), str(value).replace("_", " ").title()
            )
        )

        importance_chart = (
            importance_view[["Predictor label", "importance_mean"]]
            .head(12)
            .set_index("Predictor label")
            .rename(columns={"importance_mean": "Mean importance"})
        )
        st.bar_chart(
            importance_chart,
            horizontal=True,
            height=390,
        )

        importance_display = importance_view.rename(
            columns={
                "model": "Predictive target",
                "Predictor label": "Predictor",
                "importance_mean": "Mean importance",
                "importance_std": "Importance SD",
            }
        )
        display_columns = [
            column for column in [
                "Predictive target", "Predictor", "Mean importance", "Importance SD"
            ] if column in importance_display.columns
        ]
        st.dataframe(
            importance_display[display_columns].round(4),
            width="stretch",
            hide_index=True,
        )
    else:
        st.warning("Global predictor-importance file is not available.")

    st.divider()
    st.subheader("Final-test prediction errors by warehouse")
    if not warehouse_error_segments_df.empty:
        if "KPI" in warehouse_error_segments_df.columns:
            chosen_kpi = st.selectbox(
                "KPI for error segments",
                sorted(warehouse_error_segments_df["KPI"].dropna().unique().tolist()),
                format_func=friendly_kpi,
                key="segment_kpi",
            )
            segment_view = warehouse_error_segments_df[
                warehouse_error_segments_df["KPI"] == chosen_kpi
            ].copy()
        else:
            chosen_kpi = None
            segment_view = warehouse_error_segments_df.copy()

        segment_display = segment_view.copy()
        if chosen_kpi is not None:
            for metric_column in ["MAE", "max_absolute_error", "RMSE"]:
                if metric_column in segment_display.columns:
                    segment_display[metric_column] = segment_view[metric_column].map(
                        lambda value: format_kpi_metric(value, chosen_kpi)
                    )
        segment_display = segment_display.rename(
            columns={
                "KPI": "Target KPI",
                "warehouse_id": "Warehouse",
                "windows": "Final-test windows",
                "MAE": "Mean absolute error",
                "RMSE": "Root mean squared error",
                "max_absolute_error": "Maximum absolute error",
            }
        )
        st.dataframe(segment_display, width="stretch", hide_index=True)
    else:
        st.caption("Warehouse error-segment file is not available.")

    required_error_columns = {"KPI", "actual", "predicted", "absolute_error"}
    if not final_test_errors_df.empty and required_error_columns.issubset(final_test_errors_df.columns):
        st.subheader("Actual versus predicted values")
        error_kpi = st.selectbox(
            "Select KPI",
            sorted(final_test_errors_df["KPI"].dropna().unique().tolist()),
            format_func=friendly_kpi,
            key="actual_predicted_kpi",
        )
        raw_plot_df = final_test_errors_df.loc[
            final_test_errors_df["KPI"] == error_kpi,
            ["actual", "predicted", "absolute_error"],
        ].copy()

        if error_kpi == "queue_latency_ms":
            scale = 60_000.0
            axis_unit = "minutes"
            axis_suffix = "(min)"
        elif error_kpi == "sla_breach_count":
            scale = 1.0
            axis_unit = "breach events per 15-minute window"
            axis_suffix = "(events/window)"
        elif error_kpi == "compute_cost_usd":
            scale = 1.0
            axis_unit = "compute dollars per 15-minute window"
            axis_suffix = "($/window)"
        else:
            scale = 1.0
            axis_unit = "target units"
            axis_suffix = ""

        observed_label = f"Observed {axis_suffix}".strip()
        predicted_label = f"Predicted {axis_suffix}".strip()
        plot_df = pd.DataFrame(
            {
                observed_label: pd.to_numeric(raw_plot_df["actual"], errors="coerce") / scale,
                predicted_label: pd.to_numeric(raw_plot_df["predicted"], errors="coerce") / scale,
            }
        ).dropna()
        st.markdown(f"**{friendly_kpi(error_kpi)} — final-test comparison**")
        st.scatter_chart(
            plot_df,
            x=observed_label,
            y=predicted_label,
            height=320,
        )
        st.caption(
            f"The chart compares observed and predicted {axis_unit} for the held-out final-test rows. "
            "Closer agreement between the two values indicates lower prediction error. "
            "This scatter chart does not draw a separate equality reference line."
        )

        absolute_errors = pd.to_numeric(
            raw_plot_df["absolute_error"], errors="coerce"
        ).dropna()
        if not absolute_errors.empty:
            error_summary_rows = [
                ("Final-test windows", f"{len(absolute_errors):,}"),
                ("Mean absolute error", format_kpi_metric(absolute_errors.mean(), error_kpi)),
                ("Median absolute error", format_kpi_metric(absolute_errors.median(), error_kpi)),
                ("90th percentile absolute error", format_kpi_metric(absolute_errors.quantile(0.90), error_kpi)),
                ("95th percentile absolute error", format_kpi_metric(absolute_errors.quantile(0.95), error_kpi)),
                ("Maximum absolute error", format_kpi_metric(absolute_errors.max(), error_kpi)),
            ]
            st.markdown("**Final-test absolute error summary**")
            st.dataframe(
                pd.DataFrame(error_summary_rows, columns=["Measure", "Value"]),
                width="stretch",
                hide_index=True,
            )

    with st.expander("Model validation protocol and notes"):
        if model_validation_summary:
            st.json(model_validation_summary)
        else:
            st.info("Model validation summary JSON is not available.")

    with st.expander("Training-pipeline evaluation (historical artifact)"):
        st.caption(
            "These are historical training-pipeline evaluation results. Use the model candidate comparison above "
            "for the later validation experiment."
        )
        st.dataframe(model_evaluation_df, width="stretch", hide_index=True)


# ============================================================
# 05. DATA QUALITY & ASSUMPTIONS
# ============================================================

elif page == "Data Quality & Assumptions":
    st.title("Data Quality & Assumptions")
    st.caption(
        "A transparent view of the synthetic dataset, basic structural checks, "
        "feature-engineering notes, and known research limitations."
    )

    decision_start = decision_df["window_start_ts"].min()
    decision_end = decision_df["window_start_ts"].max()
    model_start = model_features_df["window_start_ts"].min()
    model_end = model_features_df["window_start_ts"].max()

    a, b, c, d = st.columns(4)
    a.metric("Query fact rows", f"{len(query_df):,}")
    b.metric("Decision-window rows", f"{len(decision_df):,}")
    c.metric("Warehouses", f"{decision_df['warehouse_id'].nunique():,}")
    d.metric("Corrected model rows", f"{len(model_features_df):,}")

    st.subheader("Data coverage")

    def display_utc_minute(value: Any) -> str:
        timestamp = pd.to_datetime(value, utc=True, errors="coerce")
        if pd.isna(timestamp):
            return "Not available"
        return timestamp.strftime("%Y-%m-%d %H:%M UTC")

    coverage = pd.DataFrame(
        [
            {
                "Dataset": "Query execution fact (reduced sample)",
                "Rows": f"{len(query_df):,}",
                "Start (UTC)": (
                    display_utc_minute(query_df[query_timestamp_column].min())
                    if query_timestamp_column in query_df.columns else "Not available"
                ),
                "End (UTC)": (
                    display_utc_minute(query_df[query_timestamp_column].max())
                    if query_timestamp_column in query_df.columns else "Not available"
                ),
            },
            {
                "Dataset": "Warehouse decision-window fact",
                "Rows": f"{len(decision_df):,}",
                "Start (UTC)": display_utc_minute(decision_start),
                "End (UTC)": display_utc_minute(decision_end),
            },
            {
                "Dataset": "Corrected model-feature table",
                "Rows": f"{len(model_features_df):,}",
                "Start (UTC)": display_utc_minute(model_start),
                "End (UTC)": display_utc_minute(model_end),
            },
        ]
    )
    st.dataframe(coverage, width="stretch", hide_index=True)

    # Reconcile the reduced query sample to the complete decision-window table.
    if "decision_window_id" in query_df.columns and "decision_window_id" in decision_df.columns:
        sampled_window_ids = query_df["decision_window_id"].dropna().unique()
        query_bearing_windows = int(
            decision_df["decision_window_id"].isin(sampled_window_ids).sum()
        )
        windows_without_sampled_queries = max(0, len(decision_df) - query_bearing_windows)
        st.warning(
            "**Reduced query sample and cost-allocation assumptions**  \n"
            f"The query fact contains **{len(query_df):,} sampled records**, while all "
            f"**{len(decision_df):,} decision windows** are retained. The sample represents "
            f"**{query_bearing_windows:,} windows**; **{windows_without_sampled_queries:,} "
            "windows have no sampled query rows.** Their modeled costs remain available at "
            "the decision-window level.  \n"
            "The query-level `credits_consumed` field is a **modeled allocation proxy**, "
            "distributed among sampled queries in proportion to execution duration; it is "
            "not independently measured per-query billing. Window-level cost can also reflect "
            "idle capacity, provisioning, and other warehouse lifecycle charges. Use the "
            "complete decision-window fact as the authoritative source for window-level "
            "cost analysis. The reduced query sample does not recalculate the original "
            "window outcomes."
        )
    else:
        st.warning(
            "**Reduced query sample and cost-allocation assumptions**  \n"
            "The query execution fact is a reduced sample, while the complete decision-window "
            "fact retains the authoritative window-level outcomes. Query-level `credits_consumed` "
            "is a modeled allocation proxy, not independently measured per-query billing. "
            "Use the decision-window fact for cost analysis."
        )

    st.divider()
    st.subheader("Automated structural checks")
    checks: list[dict[str, Any]] = []

    def add_check(name: str, observed: Any, result: str, detail: str) -> None:
        checks.append(
            {"Check": name, "Observed": observed, "Result": result, "Detail": detail}
        )

    decision_duplicates = (
        int(decision_df["decision_window_id"].duplicated().sum())
        if "decision_window_id" in decision_df.columns else None
    )
    add_check(
        "Duplicate decision_window_id values",
        decision_duplicates,
        "PASS" if decision_duplicates == 0 else "REVIEW",
        "Checks uniqueness of the decision-window identifier in the loaded fact table.",
    )

    query_id_column = "query_id" if "query_id" in query_df.columns else None
    query_duplicates = (
        int(query_df[query_id_column].duplicated().sum()) if query_id_column else None
    )
    add_check(
        "Duplicate query identifiers",
        query_duplicates if query_duplicates is not None else "ID column unavailable",
        "PASS" if query_duplicates == 0 else "REVIEW" if query_duplicates is not None else "NOT CHECKED",
        "Checks query_id uniqueness when that identifier is present.",
    )

    key_model_columns = [
        "pit_active_query_count_t0",
        "pit_queued_query_count_t0",
        "pit_rolling_p95_queue_ms_t0",
        "pit_completed_queries_prev_15m",
        "pit_pending_dag_triggers_count",
        "pit_daily_warehouse_budget_remaining_usd",
        "action_min_clusters",
        "action_max_clusters",
        "action_auto_suspend_sec",
        "action_deferred_dag_count",
        "warehouse_id",
        "action_warehouse_size",
    ]
    null_cells = int(model_features_df[key_model_columns].isna().sum().sum())
    add_check(
        "Missing values in model input columns",
        null_cells,
        "PASS" if null_cells == 0 else "REVIEW",
        "Counts missing cells across the 12 required model input columns. Model pipelines also include imputers.",
    )

    timestamp_failures = int(model_features_df["window_start_ts"].isna().sum())
    add_check(
        "Unparsed corrected-feature timestamps",
        timestamp_failures,
        "PASS" if timestamp_failures == 0 else "REVIEW",
        "Counts rows whose window_start_ts could not be parsed as a timestamp.",
    )

    exact_match_fraction = float(
        (
            model_features_df["pit_rolling_p95_queue_ms_t0"]
            == model_features_df.get(
                "target_window_p95_queue_ms",
                pd.Series(index=model_features_df.index, dtype=float),
            )
        ).mean()
    ) if "target_window_p95_queue_ms" in model_features_df.columns else None
    exact_match_review_threshold = 0.10  # App screening threshold; not a formal leakage test.
    exact_match_status = (
        "NOT CHECKED"
        if exact_match_fraction is None
        else "REVIEW"
        if exact_match_fraction >= exact_match_review_threshold
        else "PASS"
    )
    add_check(
        "Corrected lagged queue feature exactly equals current target",
        f"{exact_match_fraction:.4%}" if exact_match_fraction is not None else "Target not present in feature table",
        exact_match_status,
        (
            "The app flags exact-match shares of 10% or more for manual review. "
            "The observed match rate is a screening signal, not proof of leakage: repeated "
            "or rounded values and the feature's historical construction can also produce "
            "matches. Review temporal alignment and feature construction before drawing a conclusion."
        ),
    )

    checks_df = pd.DataFrame(checks)
    st.dataframe(
        checks_df.drop(columns=["Detail"]),
        width="stretch",
        hide_index=True,
    )
    with st.expander("Read the purpose and interpretation of each check", expanded=False):
        for check in checks:
            st.markdown(f"**{check['Check']} — {check['Result']}**")
            st.write(check["Detail"])
    st.caption(
        "These are lightweight checks performed when the app loads. They are not a replacement "
        "for the full data-generation audit or the formal model-validation procedure. REVIEW indicates "
        "that a result deserves investigation; it does not, by itself, establish a data defect."
    )

    st.divider()
    st.subheader("Feature engineering and model assumptions")
    st.markdown(
        "- The original `pit_rolling_p95_queue_ms_t0` feature was identified as target-identical. "
        "The modeling pipeline rebuilds it using prior completed decision-window outcomes.\n"
        "- The corrected lagged feature is a four-window historical mean proxy, not a true "
        "query-level rolling P95 computed from every query event.\n"
        "- The trained models use ten numerical predictors and two categorical predictors.\n"
        "- The model-validation experiment uses chronological training, validation, and final-test periods; "
        "validation MAE is used for candidate selection.\n"
        "- Global permutation importance describes predictive usefulness, not causation.\n"
        "- Decision Intelligence uses saved final-test predictions and transparent review rules; "
        "these outputs do not establish counterfactual savings or causal effects."
    )

    st.subheader("Known limitations requiring interpretation")
    st.warning(
        "All data are synthetic. The ETL workload has unusually large modeled queue latency and "
        "should be investigated before treating its magnitude as realistic. Other point-in-time "
        "fields and action settings also require operational availability confirmation."
    )

    if training_pipeline_report:
        with st.expander("Model-training pipeline report"):
            st.json(training_pipeline_report)
    if model_validation_summary:
        with st.expander("Model-validation summary"):
            st.json(model_validation_summary)

    st.subheader("Project artifact inventory")
    artifact_paths = [
        DATA_DIR / "fact_query_execution.csv",
        DATA_DIR / "fact_warehouse_decision_window.csv",
        RESULTS_DIR / "model_features.csv",
        RESULTS_DIR / "training_pipeline_evaluation.csv",
        RESULTS_DIR / "training_pipeline_predictor_importance.csv",
        VALIDATION_DIR / "model_candidate_comparison.csv",
        VALIDATION_DIR / "final_test_prediction_errors.csv",
        VALIDATION_DIR / "model_validation_summary.json",
        VALIDATION_DIR / "p95_queue_latency_model.joblib",
        VALIDATION_DIR / "sla_breach_count_model.joblib",
        VALIDATION_DIR / "compute_cost_model.joblib",
    ]
    inventory = pd.DataFrame(
        [
            {
                "Artifact": path.name,
                "Location": str(path.relative_to(PROJECT_ROOT)),
                "Status": "Available" if path.exists() else "Missing",
            }
            for path in artifact_paths
        ]
    )
    st.dataframe(inventory, width="stretch", hide_index=True)


# ============================================================
# FOOTER
# ============================================================

st.sidebar.markdown("---")
st.sidebar.caption("Enterprise Cloud Warehouse Research Prototype")
st.sidebar.caption("Synthetic data • Predictive decision support • Read-only")
