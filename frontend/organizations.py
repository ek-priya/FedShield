"""
FedShield - frontend/organizations.py   (Page 2: organization management)

Backend calls: organization_service.get_organizations(include_statistics=True),
get_organization_statistics(), activate_organization(), deactivate_organization().
Only COUNTS about local datasets are shown; no client records ever reach this page.
"""

import pandas as pd
import streamlit as st

from backend import organization_service
from frontend import ui

PAGE_TITLE = "Organizations"
PAGE_ICON = "🏢"


def _overview(orgs: list) -> None:
    rows = []
    for org in orgs:
        stats = org.get("statistics") or {}
        dataset = stats.get("local_dataset") or {}
        rows.append({"Organization": org["organization_name"], "Code": org["organization_code"],
                     "Type": org["organization_type"], "Status": "Active" if org["is_active"] else "Inactive",
                     "Federated client": "Yes" if stats.get("is_federated_participant") else "No",
                     "Local data": "Prepared" if dataset.get("available") else "Not prepared",
                     "Train rows": dataset.get("train_rows"),
                     "Detections": (stats.get("detections") or {}).get("total"),
                     "Open alerts": (stats.get("alerts") or {}).get("open")})
    ui.show_table(pd.DataFrame(rows))


def _details(code: str) -> None:
    stats = ui.call(organization_service.get_organization_statistics, code)
    if not stats:
        return
    org = stats["organization"]
    ui.html_block(f"<b>{org['organization_name']}</b> &nbsp; "
                  f"{ui.badge('Active', 'success') if org['is_active'] else ui.badge('Inactive', 'muted')} &nbsp; "
                  f"{ui.badge(org['organization_type'], 'info')}")
    if org.get("description"):
        st.caption(org["description"])
    st.caption(f"Code: {org['organization_code']} | created {ui.fmt_time(org.get('created_at'))}")

    ui.metric_row([("Detections", ui.fmt_int(stats["detections"]["total"])),
                   ("Attack detections", ui.fmt_int(stats["detections"]["attack"])),
                   ("Open alerts", ui.fmt_int(stats["alerts"]["open"])),
                   ("Total alerts", ui.fmt_int(stats["alerts"]["total"]))])

    ui.section("Local dataset", "Counts only. The records stay inside the organization.")
    dataset = stats["local_dataset"]
    if not stats["is_federated_participant"]:
        st.info("This organization is not one of the three federated clients, so it has no local training dataset.")
    elif not dataset.get("available"):
        ui.empty_state("No local dataset prepared yet", dataset.get("reason"))
        if dataset.get("command"):
            st.code(dataset["command"], language="powershell")
    else:
        if dataset.get("is_synthetic"):
            st.warning("This dataset is SYNTHETIC (generated for testing). It is not real network traffic.")
        ui.metric_row([("Training rows", ui.fmt_int(dataset["train_rows"])),
                       ("Test rows", ui.fmt_int(dataset["test_rows"])),
                       ("Features", ui.fmt_int(dataset.get("num_features"))),
                       ("Partition", str(dataset.get("partition_strategy")))])
        left, right = st.columns(2)
        train, test = dataset["train_class_distribution"], dataset["test_class_distribution"]
        with left:
            ui.show_chart(ui.class_donut(train["benign"], train["attack"]), f"org_train_{code}", 280, "Training classes")
        with right:
            ui.show_chart(ui.class_donut(test["benign"], test["attack"]), f"org_test_{code}", 280, "Test classes")
        st.caption(f"Source: {dataset.get('source_name')} | {dataset.get('storage')}")

    ui.section("Status")
    if org["is_active"]:
        st.caption("Deactivating keeps all history but blocks new threat-detection runs for this organization.")
        if st.button("Deactivate organization", key=f"org_deactivate_{code}"):
            if ui.call(organization_service.deactivate_organization, code):
                ui.flash(f"{org['organization_name']} was deactivated.", "warning")
                st.rerun()
    elif st.button("Activate organization", key=f"org_activate_{code}", type="primary"):
        if ui.call(organization_service.activate_organization, code):
            ui.flash(f"{org['organization_name']} was activated.")
            st.rerun()


def render_page() -> None:
    """Render the organization management page."""
    ui.begin_page(PAGE_TITLE, "The three simulated organizations participating in federated learning.", PAGE_ICON)
    orgs = ui.call(organization_service.get_organizations, include_statistics=True, default=None)
    if orgs is None:
        ui.empty_state("Organizations could not be loaded", "See the message above.", "⚠️")
        return
    if not orgs:
        ui.empty_state("No organizations found")
        return
    _overview(orgs)
    names = {o["organization_code"]: o["organization_name"] for o in orgs}
    code = st.selectbox("Organization details", list(names), format_func=names.get, key="org_select")
    _details(code)