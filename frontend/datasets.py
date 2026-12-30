"""
FedShield - frontend/datasets.py   (Page 3: dataset management)

Backend calls: dataset_service.get_available_datasets(), get_dataset_metadata(), validate_dataset(),
get_prepared_dataset_info(), get_common_feature_info(), prepare_client_datasets();
detection_service.load_uploaded_traffic() for the non-saving upload inspection.

Heavy analysis runs only when you click a button (a full CICIDS2017 file can take a while). Results are kept in
st.session_state so they survive reruns. Synthetic datasets are always labelled as synthetic.
"""

import pandas as pd
import streamlit as st

from backend import dataset_service, detection_service
from frontend import ui

PAGE_TITLE = "Datasets"
PAGE_ICON = "🗂️"
PREPARED_FILE = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX_prepared.csv"
_STATE = "ds_results"


def _prepared_overview() -> None:
    ui.section("Client datasets (prepared for federated learning)")
    info = ui.call(dataset_service.get_prepared_dataset_info)
    if not info:
        return
    if not info.get("prepared"):
        ui.empty_state("The three client datasets have not been prepared yet",
                       "Use 'Rebuild client datasets' below, or run the command shown.")
        st.code(info.get("command", ""), language="powershell")
        return
    if info.get("is_synthetic"):
        st.warning("The prepared client datasets come from SYNTHETIC data (testing only).")
    ui.metric_row([("Source", str(info["source_name"])), ("Partition", str(info["partition_strategy"])),
                   ("Features", ui.fmt_int(info["num_features"])),
                   ("Global test rows", ui.fmt_int(info["global_test_rows"]))])
    rows = []
    for code, client in info["clients"].items():
        train = client["train_classes"]
        rows.append({"Organization": client["display_name"], "Train rows": client["train_rows"],
                     "Train BENIGN": train["benign"], "Train ATTACK": train["attack"],
                     "Test rows": client["test_rows"]})
    ui.show_table(pd.DataFrame(rows))
    st.caption("Each organization's records are stored only in its own folder. Only counts are shown here.")


def _show_metadata(meta: dict, dataset_id: str) -> None:
    badge_html = ui.badge("Valid", "success") if meta.get("valid") else ui.badge("Problems found", "critical")
    ui.html_block(f"{badge_html} {ui.badge('SYNTHETIC', 'warning') if meta['is_synthetic'] else ui.badge(meta['kind'], 'info')}")
    for error in meta.get("errors", []):
        st.error(error)
    for warning in meta.get("warnings", []):
        st.warning(warning)
    if meta.get("rows") is None:
        return
    distribution = meta["class_distribution"]
    ui.metric_row([("Rows", ui.fmt_int(meta["rows"])), ("Features", ui.fmt_int(meta["num_features"])),
                   ("BENIGN", ui.fmt_int(distribution["benign"])), ("ATTACK", ui.fmt_int(distribution["attack"]),
                                                                   f"{distribution['attack_percent']}% of labelled rows")])
    ui.metric_row([("Missing values", ui.fmt_int(meta["missing_values"]), "Total missing feature cells."),
                   ("Infinite values", ui.fmt_int(meta["infinite_values"])),
                   ("Duplicate rows", ui.fmt_int(meta["duplicate_records"])),
                   ("Unlabelled rows", ui.fmt_int(meta["unlabeled_records"]))])
    left, right = st.columns([1, 2])
    with left:
        ui.show_chart(ui.class_donut(distribution["benign"], distribution["attack"]), f"ds_donut_{dataset_id}", 280)
    with right:
        st.caption(f"Label column: {meta['label_column']}. Identifier columns excluded from features: "
                   f"{', '.join(meta['identifier_columns_excluded']) or 'none'}.")
        with st.expander(f"Feature names ({meta['num_features']})"):
            ui.show_table(pd.DataFrame({"#": range(1, len(meta["feature_names"]) + 1), "feature": meta["feature_names"]}),
                          height=260)


def _catalog_and_actions() -> None:
    datasets = ui.call(dataset_service.get_available_datasets, default=[])
    if not datasets:
        ui.empty_state("No datasets known")
        return
    ui.section("Available datasets")
    table = pd.DataFrame([{"Dataset": d["name"], "Type": "SYNTHETIC" if d["is_synthetic"] else d["kind"],
                           "File found": "Yes" if d["exists"] else "No", "Size (MB)": d["size_mb"],
                           "Prepared for clients": "Yes" if d["is_prepared_for_federated"] else "No",
                           "File": d["path"]} for d in datasets])
    ui.show_table(table)
    st.caption(f"The prepared CICIDS2017 file is {PREPARED_FILE} (in data/processed).")

    by_id = {d["dataset_id"]: d for d in datasets}
    dataset_id = st.selectbox("Select a dataset", list(by_id), key="ds_select",
                              format_func=lambda i: by_id[i]["name"] + (" [synthetic]" if by_id[i]["is_synthetic"] else "")
                              + ("" if by_id[i]["exists"] else " (file missing)"))
    chosen = by_id[dataset_id]
    st.caption(chosen["description"])
    if chosen["is_synthetic"]:
        st.warning(chosen["notice"])
    if not chosen["exists"]:
        ui.empty_state("This dataset file does not exist yet", "Create it with the command below.")
        if chosen.get("command_to_create"):
            st.code(chosen["command_to_create"], language="powershell")
        return

    refresh = st.checkbox("Re-read the file (ignore cached analysis)", key="ds_refresh")
    analyze, validate = st.columns(2)
    results = st.session_state.setdefault(_STATE, {})
    if analyze.button("Analyze dataset", key="ds_analyze", type="primary"):
        with st.spinner("Analyzing the dataset (large files can take a while)..."):
            meta = ui.call(dataset_service.get_dataset_metadata, dataset_id, refresh)
        if meta:
            results[dataset_id] = meta
    if validate.button("Validate dataset", key="ds_validate"):
        with st.spinner("Validating..."):
            check = ui.call(dataset_service.validate_dataset, dataset_id, refresh)
        if check:
            (st.success if check["valid"] else st.error)(
                "Validation passed." if check["valid"] else "Validation found problems: " + " ".join(check["errors"]))
            for warning in check["warnings"]:
                st.warning(warning)
    if dataset_id in results:
        _show_metadata(results[dataset_id], dataset_id)
    else:
        st.caption("Click 'Analyze dataset' to load row counts, class distribution and missing values.")
    return


def _common_features_and_upload() -> None:
    with st.expander("Shared feature list (same names and order for all organizations)"):
        info = ui.call(dataset_service.get_common_feature_info)
        if info and info.get("available"):
            st.caption(f"{info['num_features']} features, fitted on training data only.")
            ui.show_table(pd.DataFrame({"#": range(1, info["num_features"] + 1), "feature": info["feature_names"]}),
                          height=260)
        elif info:
            ui.empty_state("No shared preprocessor yet", info.get("reason"))

    with st.expander("Inspect a CSV file (not saved)"):
        st.caption("Shows only the number of rows and column names, to check compatibility. Nothing is stored. "
                   "Use the Threat Detection page to analyze traffic.")
        upload = st.file_uploader("CSV file", type=["csv"], key="ds_upload")
        if upload is not None:
            upload.seek(0)
            frame = ui.call(detection_service.load_uploaded_traffic, upload)
            if frame is not None:
                ui.metric_row([("Rows", ui.fmt_int(len(frame))), ("Columns", ui.fmt_int(frame.shape[1]))])
                reference = ui.call(dataset_service.get_common_feature_info, show=False)
                if reference and reference.get("available"):
                    names = set(reference["feature_names"])
                    missing = [n for n in reference["feature_names"] if n not in frame.columns]
                    extra = [c for c in frame.columns if c not in names]
                    (st.success if not missing else st.warning)(
                        "All shared features are present." if not missing
                        else f"{len(missing)} shared feature(s) missing, e.g. {missing[:5]}")
                    if extra:
                        st.caption(f"{len(extra)} extra column(s) will be ignored (for example labels or identifiers).")
                else:
                    st.caption("No shared feature list exists yet, so compatibility cannot be checked.")


def _rebuild_panel() -> None:
    with st.expander("Rebuild client datasets (advanced)"):
        st.warning("This re-splits the selected dataset between College A, College B and Organization C and "
                   "OVERWRITES data/clients and the shared preprocessor. Federated models trained on another "
                   "dataset will no longer match.")
        datasets = [d for d in ui.call(dataset_service.get_available_datasets, default=[]) if d["exists"]]
        if not datasets:
            st.info("No dataset file is available to build from.")
            return
        names = {d["dataset_id"]: d["name"] for d in datasets}
        dataset_id = st.selectbox("Build from", list(names), format_func=names.get, key="ds_build_source")
        strategy = st.selectbox("Distribution strategy", ["non_iid", "iid"], key="ds_build_strategy",
                                help="non_iid: organizations see different BENIGN/ATTACK mixes. iid: similar mixes.")
        confirm = st.checkbox("I understand that existing client datasets will be replaced", key="ds_build_confirm")
        if st.button("Rebuild client datasets", key="ds_build", disabled=not confirm):
            with st.spinner("Cleaning, splitting and distributing..."):
                info = ui.call(dataset_service.prepare_client_datasets, dataset_id, strategy, None, True)
            if info:
                ui.flash("Client datasets were rebuilt.")
                st.rerun()


def render_page() -> None:
    """Render the dataset management page."""
    ui.begin_page(PAGE_TITLE, "Inspect, validate and prepare the datasets used for training and detection.", PAGE_ICON)
    _prepared_overview()
    _catalog_and_actions()
    _common_features_and_upload()
    _rebuild_panel()