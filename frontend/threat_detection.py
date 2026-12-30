"""
FedShield - frontend/threat_detection.py   (Page 6: offline threat detection)

Backend calls: organization_service.get_organizations(), model_service.get_available_models()/get_model_info(),
detection_service.load_uploaded_traffic()/run_threat_detection().

This analyses HISTORICAL records you upload. It does not capture live packets and does not predict future attacks.
Rows are never stored: the database keeps only label, confidence, organization, model type and experiment.
Analysis runs only when you click the button, and the result is kept in session state.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend import detection_service, model_service, organization_service
from frontend import ui

PAGE_TITLE = "Threat Detection"
PAGE_ICON = "🔍"
_STATE = "td_result"


def _show_result(stored: dict) -> None:
    result = stored["result"]
    counts = result["counts"]
    st.success(f"Analysis finished for '{stored['file']}' with model {result['model']['model_id']} "
               f"({result['organization']['name']}).")
    st.caption(result["notice"])
    ui.metric_row([("Records analyzed", ui.fmt_int(counts["total_records"])),
                   ("Classified", ui.fmt_int(counts["classified_records"])),
                   ("BENIGN (0)", ui.fmt_int(counts["benign"])),
                   ("ATTACK (1)", ui.fmt_int(counts["attack"]), f"{counts['attack_percent']}% of classified records"),
                   ("Invalid / skipped", ui.fmt_int(counts["invalid_records"]))])
    if counts["invalid_records"]:
        st.warning(f"{counts['invalid_records']} record(s) had missing, non-numeric or infinite feature values and "
                   f"were not classified (first rows: {[r['row'] for r in result['invalid_rows'][:10]]}).")
    if result["ignored_columns"]:
        st.caption(f"Ignored columns (not model features): {', '.join(result['ignored_columns'][:8])}"
                   f"{' ...' if len(result['ignored_columns']) > 8 else ''}")
    st.caption(ui.LABEL_LEGEND)

    preview = pd.DataFrame(result["predictions_preview"])
    left, right = st.columns(2)
    with left:
        if counts["classified_records"]:
            ui.show_chart(ui.class_donut(counts["benign"], counts["attack"]), "td_donut", 300, "Detection distribution")
    with right:
        valid = preview[preview["confidence_percent"].notna()] if not preview.empty else preview
        if not valid.empty:
            fig = go.Figure()
            for label in ("BENIGN", "ATTACK"):
                subset = valid[valid["prediction"] == label]
                if not subset.empty:
                    fig.add_trace(go.Histogram(x=subset["confidence_percent"], name=label, opacity=0.75,
                                               marker_color=ui.CLASS_COLORS[label], xbins={"size": 5}))
            fig.update_layout(barmode="overlay")
            fig.update_xaxes(title="Confidence in the predicted class (%)")
            ui.show_chart(fig, "td_confidence", 300, "Prediction confidence (shown rows)")

    ui.section("Prediction records")
    show = st.radio("Show", ["All", "ATTACK only", "BENIGN only"], horizontal=True, key="td_filter")
    if not preview.empty:
        if show == "ATTACK only":
            preview = preview[preview["prediction"] == "ATTACK"]
        elif show == "BENIGN only":
            preview = preview[preview["prediction"] == "BENIGN"]
        ui.show_table(preview.rename(columns={"row": "Row", "prediction": "Prediction", "prediction_code": "Class",
                                              "confidence_percent": "Confidence %", "status": "Status",
                                              "detection_id": "Detection ID"}), height=320)
    if result["preview_truncated"]:
        st.caption(f"Only the first {len(result['predictions_preview'])} records are listed. The counts above cover all records.")
    st.caption("Feature values are never shown or stored. Confidence is the model's own score, not a calibrated probability.")

    storage, alerts = result["storage"], result["alerts"]
    if storage["saved"]:
        st.info(f"Saved {storage['saved_detections']} detection(s) (labels and confidence only)."
                + (" Storage was limited to the highest-confidence attacks first." if storage["truncated"] else ""))
    else:
        st.info("Dry run: nothing was saved.")
    if alerts["enabled"]:
        if alerts["created"]:
            st.warning(f"{len(alerts['created'])} alert(s) created for ATTACK detections"
                       f"{', ' + str(alerts['suppressed']) + ' more suppressed by the per-run limit' if alerts['suppressed'] else ''}."
                       " Manage them on the Alerts page.")
            ui.show_table(pd.DataFrame(alerts["created"])[["id", "severity", "message"]])
        else:
            st.success("No alerts were raised.")


def render_page() -> None:
    """Render the threat detection page."""
    ui.begin_page(PAGE_TITLE, "Analyze uploaded network-traffic records with a trained model (offline analysis).",
                  PAGE_ICON)
    st.info("FedShield analyzes historical records. It does not monitor live traffic or predict future attacks.")

    orgs = ui.call(organization_service.get_organizations, active_only=True, default=[])
    models = [m for m in ui.call(model_service.get_available_models, default=[]) if m["available"]]
    if not orgs:
        ui.empty_state("No active organization", "Activate an organization on the Organizations page.")
        return
    if not models:
        ui.empty_state("No trained models available",
                       "Train a Random Forest on the Conventional ML page or run federated training first.")
        return

    org_names = {o["organization_code"]: o["organization_name"] for o in orgs}
    model_labels = {m["model_id"]: f"{m['model_id']} ({'federated global MLP' if m['is_federated'] else m['role'].replace('_', ' ')})"
                    for m in models}
    left, right = st.columns(2)
    org_code = left.selectbox("Organization", list(org_names), format_func=org_names.get, key="td_org")
    model_id = right.selectbox("Model", list(model_labels), format_func=model_labels.get, key="td_model")
    chosen = next(m for m in models if m["model_id"] == model_id)

    info = ui.call(model_service.get_model_info, model_id)
    if info:
        with st.expander(f"Required CSV columns ({info.get('feature_count', 0)} features)"):
            st.caption("The CSV must contain these columns (extra columns such as Label are ignored).")
            st.write(", ".join(info.get("feature_names", [])))

    upload = st.file_uploader("Network traffic CSV", type=["csv"], key="td_upload")
    a, b, c = st.columns(3)
    save = a.checkbox("Save detections", value=True, key="td_save",
                      help="Stores label and confidence only, never the traffic rows.")
    alerts_on = b.checkbox("Create alerts for attacks", value=True, key="td_alerts", disabled=not save)
    skip_invalid = c.checkbox("Skip invalid rows", value=True, key="td_skip")
    d, e = st.columns(2)
    threshold = d.slider("Decision threshold (MLP models only)", 0.05, 0.95, 0.5, 0.05, key="td_threshold",
                         disabled=chosen["model_type"] != "mlp")
    preview_rows = e.number_input("Rows to list", 10, 1000, 100, step=10, key="td_preview")

    if st.button("Analyze Network Traffic", key="td_analyze", type="primary", disabled=upload is None):
        upload.seek(0)
        with st.spinner("Reading and validating the file..."):
            frame = ui.call(detection_service.load_uploaded_traffic, upload)
        if frame is not None:
            with st.spinner(f"Analyzing {len(frame):,} records..."):
                result = ui.call(detection_service.run_threat_detection, org_code, model_id, frame,
                                 threshold=float(threshold), skip_invalid=skip_invalid, save=save,
                                 create_alerts=bool(alerts_on and save), preview_rows=int(preview_rows))
            if result is not None:
                st.session_state[_STATE] = {"file": upload.name, "result": result}
    if upload is None:
        st.caption("Upload a CSV file to enable the analysis.")

    stored = st.session_state.get(_STATE)
    if stored:
        _show_result(stored)