"""
FedShield - frontend/alerts.py   (Page 7: alert management)

Backend calls: alert_service.get_alerts(), get_alert_counts(), get_severity_rules(), acknowledge_alert(),
resolve_alert(); organization_service.get_organizations().
Alerts are created only from real ATTACK detections (Threat Detection page). This page never creates alerts.
"""

import pandas as pd
import streamlit as st

from backend import alert_service, organization_service
from frontend import ui

PAGE_TITLE = "Alerts"
PAGE_ICON = "🚨"
ALL = "All"


def _counts(org_code) -> None:
    counts = ui.call(alert_service.get_alert_counts, org_code)
    if not counts:
        return
    ui.metric_row([("Total", ui.fmt_int(counts["total"])), ("Open", ui.fmt_int(counts["by_status"]["OPEN"])),
                   ("Acknowledged", ui.fmt_int(counts["by_status"]["ACKNOWLEDGED"])),
                   ("Resolved", ui.fmt_int(counts["by_status"]["RESOLVED"]))])
    if counts["total"]:
        ui.show_chart(ui.severity_bar(counts["by_severity"]), "alerts_severity", 260, "Alerts by severity")
    st.caption("Counts follow the organization filter only.")


def _manage(alerts: list) -> None:
    ui.section("Manage an alert")
    by_id = {a["id"]: a for a in alerts}
    alert_id = st.selectbox("Alert", list(by_id), key="alerts_select",
                            format_func=lambda i: f"#{i} - {by_id[i]['severity']} - {by_id[i]['alert_type']} - "
                                                  f"{by_id[i]['organization_name']}")
    alert = by_id[alert_id]
    with st.container(border=True):
        ui.html_block(f"{ui.severity_badge(alert['severity'])} {ui.status_badge(alert['status'])}")
        st.write(alert["message"])
        st.caption(f"Organization: {alert['organization_name']} | type: {alert['alert_type']} | "
                   f"created {ui.fmt_time(alert['created_at'])} | acknowledged {ui.fmt_time(alert['acknowledged_at'])} | "
                   f"resolved {ui.fmt_time(alert['resolved_at'])}"
                   + (f" | detection #{alert['detection_id']}" if alert["detection_id"] else ""))
        ack, resolve = st.columns(2)
        if ack.button("Acknowledge", key="alerts_ack", disabled=alert["status"] != "OPEN"):
            if ui.call(alert_service.acknowledge_alert, alert_id):
                ui.flash(f"Alert #{alert_id} acknowledged.")
                st.rerun()
        if resolve.button("Resolve", key="alerts_resolve", type="primary", disabled=alert["status"] == "RESOLVED"):
            if ui.call(alert_service.resolve_alert, alert_id):
                ui.flash(f"Alert #{alert_id} resolved.")
                st.rerun()


def render_page() -> None:
    """Render the alert management page."""
    ui.begin_page(PAGE_TITLE, "Review, acknowledge and resolve security alerts raised from real detections.", PAGE_ICON)

    orgs = ui.call(organization_service.get_organizations, default=[])
    org_map = {o["organization_name"]: o["organization_code"] for o in orgs}
    a, b, c, d = st.columns(4)
    org_name = a.selectbox("Organization", [ALL, *org_map], key="alerts_org")
    severity = b.selectbox("Severity", [ALL, *ui.SEVERITY_ORDER], key="alerts_severity_filter")
    status = c.selectbox("Status", [ALL, *ui.ALERT_STATUS_ORDER], key="alerts_status_filter")
    limit = d.number_input("Maximum alerts", 1, 2000, 200, key="alerts_limit")
    org_code = None if org_name == ALL else org_map[org_name]

    _counts(org_code)
    alerts = ui.call(alert_service.get_alerts, organization=org_code,
                     severity=None if severity == ALL else severity,
                     status=None if status == ALL else status, limit=int(limit), default=None)
    if alerts is None:
        return
    if not alerts:
        ui.empty_state("No alerts match the filters",
                       "Alerts appear when the Threat Detection page finds ATTACK records and alerts are enabled.", "✅")
    else:
        frame = pd.DataFrame(alerts)
        frame["severity"] = frame["severity"].map(lambda s: f"{ui.SEVERITY_ICONS.get(s, '')} {s}")
        for column in ("created_at",):
            frame[column] = frame[column].map(ui.fmt_time)
        ui.show_table(frame.rename(columns={"id": "ID", "organization_name": "Organization", "alert_type": "Type",
                                            "severity": "Severity", "message": "Message", "created_at": "Created",
                                            "status": "Status"})[["ID", "Organization", "Type", "Severity", "Message",
                                                                  "Created", "Status"]], height=340)
        _manage(alerts)

    with st.expander("How severity is decided"):
        rules = ui.call(alert_service.get_severity_rules)
        if rules:
            st.write(rules["basis"])
            for level in rules["levels"]:
                st.write(f"- **{level['severity']}**: {level['condition']}")
            st.caption(rules["alerts_for"])
            st.caption(rules["limitation"])