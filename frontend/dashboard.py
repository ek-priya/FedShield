"""
FedShield - frontend/dashboard.py   (Page 1: main dashboard)

Backend calls: dashboard_service.get_dashboard_summary(), federated_service.is_training_running().
Every figure comes from the summary. An empty project shows zeros and empty states, never sample numbers.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend import dashboard_service, federated_service
from frontend import ui

PAGE_TITLE = "Dashboard"
PAGE_ICON = "🛡️"


def _usable(section) -> bool:
    """False when a dashboard section reported an error instead of data."""
    return isinstance(section, dict) and not (section.get("available") is False and "error" in section)


def _count(section, key):
    return section.get(key) if _usable(section) else None


def _brand_banner(summary: dict) -> None:
    running = federated_service.is_training_running()
    model = summary.get("latest_global_model") or {}
    badges = [ui.badge("Backend connected", "success"),
              ui.badge("Federated training running", "info") if running else ui.badge("Training idle", "muted"),
              ui.badge("Global model ready", "success") if model.get("available") or model.get("promoted_model_available")
              else ui.badge("No global model yet", "warning")]
    ui.html_block(f'<div class="fs-brand"><span class="fs-logo">🛡️</span><div><div class="fs-brand-title">'
                  f'{ui.APP_NAME}</div><div class="fs-brand-sub">{ui.TAGLINE}</div></div>'
                  f'<div class="fs-brand-status">{"".join(badges)}</div></div>')


def _latest_experiment(experiments: dict) -> None:
    ui.section("Latest federated experiment")
    latest = experiments.get("latest") if _usable(experiments) else None
    if not latest:
        ui.empty_state("No federated experiment yet", "Start one on the Federated Learning page.")
        return
    ui.html_block(f"<b>{latest['experiment_id']}</b> &nbsp; {ui.status_badge(latest['status'])}")
    st.caption(f"Dataset: {latest.get('dataset_name') or 'n/a'} | rounds {latest.get('rounds_completed')}/"
               f"{latest.get('total_rounds')} | started {ui.fmt_time(latest.get('started_at'))} | "
               f"finished {ui.fmt_time(latest.get('completed_at'))}")
    final = latest.get("final_metrics")
    if final:
        ui.metric_row([("Accuracy", ui.fmt_pct(final.get("accuracy"))), ("Precision", ui.fmt_pct(final.get("precision"))),
                       ("Recall", ui.fmt_pct(final.get("recall"))), ("F1-score", ui.fmt_pct(final.get("f1"))),
                       ("ROC-AUC", ui.fmt_num(final.get("roc_auc")))])
    elif latest.get("possibly_interrupted"):
        st.warning("This experiment never finished. It may have been interrupted.")
    if latest.get("error"):
        st.error(f"Experiment error: {latest['error']}")


def _recent_experiments_chart(experiments: dict) -> None:
    rows = [e for e in (experiments.get("recent") or []) if e.get("final_metrics")] if _usable(experiments) else []
    if not rows:
        ui.empty_state("No completed experiments to compare", "Completed experiments appear here.")
        return
    labels = [e["experiment_id"].replace("exp_", "") for e in reversed(rows)]
    fig = go.Figure()
    for metric, color in (("accuracy", ui.COLORS["primary"]), ("f1", ui.COLORS["secondary"])):
        fig.add_trace(go.Bar(x=labels, y=[e["final_metrics"].get(metric) for e in reversed(rows)],
                             name=ui.METRIC_LABELS[metric], marker_color=color))
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.05])
    ui.show_chart(fig, "dash_recent_exp", 320, "Recent experiments: final performance")


def render_page() -> None:
    """Render the dashboard page."""
    ui.begin_page(PAGE_TITLE, "Overview of organizations, experiments, detections and alerts.", PAGE_ICON)
    if st.button("Refresh", key="dash_refresh"):
        st.rerun()

    summary = ui.call(dashboard_service.get_dashboard_summary)
    if summary is None:
        ui.empty_state("The dashboard could not be loaded", "Check the message above and the application log.", "⚠️")
        return
    _brand_banner(summary)

    organizations, experiments = summary["organizations"], summary["experiments"]
    detections, alerts = summary["detections"], summary["alerts"]
    ui.metric_row([("Total organizations", ui.fmt_int(_count(organizations, "total"))),
                   ("Active organizations", ui.fmt_int(_count(organizations, "active"))),
                   ("Total detections", ui.fmt_int(_count(detections, "total"))),
                   ("Attack detections", ui.fmt_int(_count(detections, "attack"))),
                   ("Open alerts", ui.fmt_int(_count(alerts, "open"))),
                   ("Completed experiments", ui.fmt_int(_count(experiments, "completed")))])
    if summary.get("is_empty"):
        st.info("Nothing has been run yet. Start with the Datasets and Federated Learning pages. "
                "Values here come only from stored results.")

    left, right = st.columns(2)
    with left:
        if _usable(detections) and detections.get("total"):
            ui.show_chart(ui.class_donut(detections["benign"], detections["attack"]), "dash_classes", 320,
                          "Detections: BENIGN vs ATTACK")
        else:
            ui.empty_state("No detections stored yet", "Run an analysis on the Threat Detection page.")
    with right:
        if _usable(alerts) and alerts.get("total"):
            ui.show_chart(ui.severity_bar(alerts["by_severity"]), "dash_severity", 320, "Alerts by severity")
        else:
            ui.empty_state("No alerts yet", "Alerts are raised only for real ATTACK detections.")

    left, right = st.columns(2)
    with left:
        metrics = summary.get("latest_experiment_metrics") or {}
        frame = ui.rounds_frame(metrics.get("rounds")) if metrics.get("available") else pd.DataFrame()
        if not frame.empty:
            ui.show_chart(ui.rounds_figure(frame, ("accuracy", "precision", "recall", "f1")),
                          "dash_rounds", 320, "Latest experiment: global model per round")
        else:
            ui.empty_state("No round-wise metrics yet", "They appear after a federated experiment completes.")
    with right:
        _recent_experiments_chart(experiments)

    left, right = st.columns(2)
    with left:
        _latest_experiment(experiments)
    with right:
        ui.section("Global model status")
        model = summary.get("latest_global_model") or {}
        if model.get("available") and model.get("model"):
            info = model["model"]
            ui.html_block(ui.badge("Available", "success"))
            st.caption(f"From experiment {model['experiment_id']} | {ui.fmt_int(info.get('num_parameters'))} parameters | "
                       f"{ui.fmt_int(info.get('feature_count'))} features | trained {ui.fmt_time(info.get('trained_at'))}")
        else:
            ui.empty_state("No global model yet", model.get("reason") or "Run federated training first.")
        if model.get("promoted_model_available"):
            st.caption("A promoted copy of the newest global model is available as 'global_mlp'.")

    ui.section("Recent security alerts")
    recent = alerts.get("recent") if _usable(alerts) else None
    if recent:
        frame = pd.DataFrame(recent)
        frame["severity"] = frame["severity"].map(lambda s: f"{ui.SEVERITY_ICONS.get(s, '')} {s}")
        frame["created_at"] = frame["created_at"].map(ui.fmt_time)
        ui.show_table(frame[["id", "organization_name", "alert_type", "severity", "status", "created_at", "message"]])
    else:
        ui.empty_state("No alerts to show")

    ui.section("Participating organizations")
    items = organizations.get("items") if _usable(organizations) else None
    if items:
        frame = pd.DataFrame(items).rename(columns={"name": "Organization", "code": "Code", "type": "Type"})
        frame["Status"] = frame["is_active"].map({True: "Active", False: "Inactive"})
        ui.show_table(frame[["Organization", "Code", "Type", "Status"]])
    else:
        ui.empty_state("No organizations found", "They are created automatically on first use of the Organizations page.")

    for note in summary.get("notes", []):
        st.caption(note)