"""
FedShield - frontend/analytics.py   (Page 8: historical analytics)

Backend calls: detection_service.get_recent_detections(), alert_service.get_alerts(),
federated_service.get_experiment_history()/get_experiment_rounds()/get_experiment_details(),
model_service.get_available_models(), organization_service.get_organizations().

Only STORED records are plotted. Grouping by day or organization is presentation only. The detection and alert
histories are limited to the most recent N rows (see the selector), and the page says so.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend import (alert_service, detection_service, federated_service, model_service, organization_service)
from frontend import ui

PAGE_TITLE = "Analytics"
PAGE_ICON = "📈"
ALL = "All"


def _frame(rows: list, time_column: str) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame[time_column] = pd.to_datetime(frame[time_column], utc=True, errors="coerce")
    return frame


def _in_range(frame: pd.DataFrame, column: str, dates) -> pd.DataFrame:
    if frame.empty or not dates or len(dates) != 2:
        return frame
    days = frame[column].dt.date
    return frame[(days >= dates[0]) & (days <= dates[1])]


def _daily(frame: pd.DataFrame, column: str, group: str) -> pd.DataFrame:
    return (frame.groupby([frame[column].dt.date, group]).size().unstack(fill_value=0))


def _stacked_daily(frame: pd.DataFrame, column: str, group: str, colors: dict, key: str, title: str) -> None:
    table = _daily(frame, column, group)
    fig = go.Figure()
    for name in table.columns:
        fig.add_trace(go.Bar(x=[str(d) for d in table.index], y=table[name], name=str(name),
                             marker_color=colors.get(name)))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Count")
    ui.show_chart(fig, key, 320, title)
    if len(table) < 2:
        st.caption("Only one day of data so far, so no trend can be shown yet.")


def _detections_tab(frame: pd.DataFrame) -> None:
    if frame.empty:
        ui.empty_state("No detections in the selected range", "Run an analysis on the Threat Detection page.")
        return
    attack = int((frame["predicted_class"] == 1).sum())
    ui.metric_row([("Detections", ui.fmt_int(len(frame))), ("ATTACK", ui.fmt_int(attack)),
                   ("BENIGN", ui.fmt_int(len(frame) - attack)),
                   ("Mean confidence", ui.fmt_pct(frame["confidence"].mean()))])
    left, right = st.columns(2)
    with left:
        ui.show_chart(ui.class_donut(len(frame) - attack, attack), "an_det_donut", 300, "ATTACK vs BENIGN")
    with right:
        by_org = frame.groupby(["organization_name", "predicted_label"]).size().unstack(fill_value=0)
        fig = go.Figure()
        for label in by_org.columns:
            fig.add_trace(go.Bar(x=by_org.index, y=by_org[label], name=label, marker_color=ui.CLASS_COLORS.get(label)))
        fig.update_layout(barmode="stack")
        ui.show_chart(fig, "an_det_org", 300, "Detections per organization")
    _stacked_daily(frame, "detected_at", "predicted_label", ui.CLASS_COLORS, "an_det_daily", "Detections per day")
    fig = go.Figure()
    for label in ("BENIGN", "ATTACK"):
        subset = frame[frame["predicted_label"] == label]
        if not subset.empty:
            fig.add_trace(go.Histogram(x=subset["confidence"], name=label, opacity=0.75, marker_color=ui.CLASS_COLORS[label]))
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title="Confidence (0-1)")
    ui.show_chart(fig, "an_det_conf", 300, "Confidence distribution")


def _alerts_tab(frame: pd.DataFrame) -> None:
    if frame.empty:
        ui.empty_state("No alerts in the selected range")
        return
    left, right = st.columns(2)
    with left:
        ui.show_chart(ui.severity_bar(frame["severity"].value_counts().to_dict()), "an_alert_sev", 300, "Alerts by severity")
    with right:
        counts = frame["status"].value_counts()
        fig = go.Figure(go.Bar(x=list(counts.index), y=list(counts.values), marker_color=ui.COLORS["secondary"]))
        ui.show_chart(fig, "an_alert_status", 300, "Alerts by status")
    _stacked_daily(frame, "created_at", "severity", ui.SEVERITY_COLORS, "an_alert_daily", "Alerts per day")


def _experiments_tab(history: list, selected: str) -> None:
    if not history:
        ui.empty_state("No federated experiments yet")
        return
    shown = [h for h in history if selected == ALL or h["experiment_id"] == selected]
    ui.show_table(pd.DataFrame([{"Experiment": h["experiment_id"], "Status": h["status"], "Dataset": h["dataset_name"],
                                 "Rounds": f"{h['rounds_completed']}/{h['total_rounds']}",
                                 "Accuracy": (h["final_metrics"] or {}).get("accuracy"),
                                 "F1": (h["final_metrics"] or {}).get("f1"),
                                 "Started": ui.fmt_time(h["started_at"])} for h in shown]))
    done = [h for h in reversed(shown) if h["final_metrics"]]
    if done:
        fig = go.Figure()
        for metric, color in (("accuracy", ui.COLORS["primary"]), ("precision", ui.COLORS["secondary"]),
                              ("recall", ui.COLORS["success"]), ("f1", ui.COLORS["warning"])):
            fig.add_trace(go.Bar(x=[h["experiment_id"].replace("exp_", "") for h in done],
                                 y=[h["final_metrics"].get(metric) for h in done], name=ui.METRIC_LABELS[metric],
                                 marker_color=color))
        fig.update_layout(barmode="group")
        ui.show_chart(fig, "an_exp_final", 330, "Final performance per experiment")
    candidates = [h["experiment_id"] for h in done] if done else []
    if candidates:
        chosen = st.multiselect("Compare round-wise performance (max 5)", candidates, default=candidates[-3:],
                                max_selections=5, key="an_exp_compare")
        metric = st.radio("Metric", ["accuracy", "f1", "loss"], horizontal=True, key="an_exp_metric")
        fig = go.Figure()
        for experiment_id in chosen:
            rounds = ui.rounds_frame(ui.call(federated_service.get_experiment_rounds, experiment_id, default=[]))
            if not rounds.empty and rounds[metric].notna().any():
                fig.add_trace(go.Scatter(x=rounds["round"], y=rounds[metric], mode="lines+markers",
                                         name=experiment_id.replace("exp_", "")))
        if fig.data:
            fig.update_xaxes(title="Federated round (0 = untrained model)", dtick=1)
            ui.show_chart(fig, "an_exp_rounds", 330, f"{ui.METRIC_LABELS[metric]} per round")


def _models_tab() -> None:
    models = [m for m in ui.call(model_service.get_available_models, default=[])
              if m["available"] and m.get("metrics_summary")]
    if not models:
        ui.empty_state("No stored model metrics", "Train and evaluate models first.")
        return
    st.warning("Compare models only when they were evaluated on the same dataset and test split. "
               "The dataset of each model is listed below.")
    fig = go.Figure()
    for metric, color in (("accuracy", ui.COLORS["primary"]), ("precision", ui.COLORS["secondary"]),
                          ("recall", ui.COLORS["success"]), ("f1", ui.COLORS["warning"])):
        fig.add_trace(go.Bar(x=[m["model_id"] for m in models],
                             y=[m["metrics_summary"].get(metric) for m in models], name=ui.METRIC_LABELS[metric],
                             marker_color=color))
    fig.update_layout(barmode="group")
    ui.show_chart(fig, "an_models", 340, "Stored model metrics")
    ui.show_table(pd.DataFrame([{"Model": m["model_id"], "Type": m["role"].replace("_", " "),
                                 "Dataset": m["dataset_name"], "Accuracy": m["metrics_summary"].get("accuracy"),
                                 "F1": m["metrics_summary"].get("f1")} for m in models]))


def _organizations_tab(history: list) -> None:
    orgs = ui.call(organization_service.get_organizations, include_statistics=True, default=[])
    if orgs:
        ui.show_table(pd.DataFrame([{"Organization": o["organization_name"],
                                     "Federated client": o["statistics"]["is_federated_participant"],
                                     "Detections": o["statistics"]["detections"]["total"],
                                     "Attacks": o["statistics"]["detections"]["attack"],
                                     "Open alerts": o["statistics"]["alerts"]["open"],
                                     "Training rows": o["statistics"]["local_dataset"].get("train_rows")}
                                    for o in orgs]))
    completed = [h["experiment_id"] for h in history if h["status"] == "completed"]
    if not completed:
        ui.empty_state("No completed experiment yet", "Participation per round appears after federated training.")
        return
    experiment_id = st.selectbox("Participation in experiment", completed, key="an_part_exp")
    details = ui.call(federated_service.get_experiment_details, experiment_id)
    table = pd.DataFrame((details or {}).get("client_table") or [])
    if table.empty:
        ui.empty_state("No per-client records stored for this experiment")
        return
    summary = table.groupby("display_name").agg(rounds=("round", "nunique"), training_examples=("num_examples", "max"),
                                                mean_train_loss=("train_loss", "mean")).reset_index()
    ui.show_table(summary.rename(columns={"display_name": "Client", "rounds": "Rounds taken part in",
                                          "training_examples": "Local training examples",
                                          "mean_train_loss": "Mean local loss"}))
    fig = go.Figure(go.Bar(x=summary["display_name"], y=summary["rounds"], marker_color=ui.COLORS["secondary"]))
    ui.show_chart(fig, "an_part_chart", 280, "Rounds each client took part in")


def render_page() -> None:
    """Render the analytics page."""
    ui.begin_page(PAGE_TITLE, "Historical analysis of stored detections, alerts, experiments and models.", PAGE_ICON)
    orgs = ui.call(organization_service.get_organizations, default=[])
    history = ui.call(federated_service.get_experiment_history, limit=200, default=[])
    org_map = {o["organization_name"]: o["organization_code"] for o in orgs}

    a, b, c = st.columns(3)
    org_name = a.selectbox("Organization", [ALL, *org_map], key="an_org")
    experiment = b.selectbox("Experiment", [ALL, *[h["experiment_id"] for h in history]], key="an_experiment")
    limit = c.number_input("Most recent records to load", 100, 20000, 2000, step=100, key="an_limit")
    org_code = None if org_name == ALL else org_map[org_name]

    detections = _frame(ui.call(detection_service.get_recent_detections, int(limit), org_code, default=[]), "detected_at")
    alerts = _frame(ui.call(alert_service.get_alerts, organization=org_code, limit=int(limit), default=[]), "created_at")
    stamps = [f[col].dropna() for f, col in ((detections, "detected_at"), (alerts, "created_at")) if not f.empty]
    dates = None
    if stamps:
        combined = pd.concat(stamps)
        low, high = combined.min().date(), combined.max().date()
        dates = st.date_input("Date range", value=(low, high), min_value=low, max_value=high, key="an_dates")
    if experiment != ALL and not detections.empty:
        detections = detections[detections["experiment_id"] == experiment]
    detections = _in_range(detections, "detected_at", dates) if not detections.empty else detections
    alerts = _in_range(alerts, "created_at", dates) if not alerts.empty else alerts
    st.caption(f"Based on up to the {int(limit):,} most recent stored detections and alerts.")

    tabs = st.tabs(["Detections", "Alerts", "Federated experiments", "Models", "Organizations"])
    with tabs[0]:
        _detections_tab(detections)
    with tabs[1]:
        _alerts_tab(alerts)
    with tabs[2]:
        _experiments_tab(history, experiment)
    with tabs[3]:
        _models_tab()
    with tabs[4]:
        _organizations_tab(history)