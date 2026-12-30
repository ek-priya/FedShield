"""
FedShield - frontend/federated_learning.py   (Page 5: federated learning control panel)

Backend calls: federated_service.start_federated_training(), get_federated_readiness(), get_experiment_history(),
get_experiment_details(), is_training_running(); dataset_service.get_prepared_dataset_info();
organization_service.get_organizations().

Training is delegated to the Phase 5/6 Flower workflow (server + three client processes, FedAvg). It is SYNCHRONOUS:
the page waits behind a spinner. Do not click other widgets while it runs: the script stops waiting, but the
experiment keeps running and appears under 'History' when it ends. Completion is reported only when the backend
returns success=True. Nothing is simulated here.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend import dataset_service, federated_service, organization_service
from config.constants import CLIENT_DISPLAY_NAMES, CLIENT_IDS
from config.settings import get_federated_config, get_training_config
from frontend import ui

PAGE_TITLE = "Federated Learning"
PAGE_ICON = "🤝"
DATASET_LABELS = {"current": "Currently prepared client datasets",
                  "synthetic": "Synthetic sample data (testing only)",
                  "cicids2017": "CICIDS2017 - Friday afternoon DDoS (prepared)"}
_LAST_RUN = "fed_last_run"


def _clamp(value, low, high):
    return max(low, min(high, value))


def _defaults() -> dict:
    federated, training = get_federated_config(), get_training_config()
    return {"rounds": _clamp(int(federated["num_rounds"]), 1, 200),
            "epochs": _clamp(int(training["local_epochs"]), 1, 50),
            "batch": _clamp(int(training["batch_size"]), 1, 4096),
            "lr": _clamp(float(training["learning_rate"]), 1e-5, 1.0),
            "seed": _clamp(int(training["random_seed"]), 0, 1_000_000)}


# ---------------------------------------------------------------------------
# A: clients
# ---------------------------------------------------------------------------
def _clients_tab() -> None:
    ui.section("Participating clients", "Each client trains on its own local data. Only model parameters, sample "
                                        "counts and scalar metrics are shared.")
    prepared = ui.call(dataset_service.get_prepared_dataset_info, default={"prepared": False})
    orgs = {o["organization_code"]: o for o in ui.call(organization_service.get_organizations, default=[])}
    if prepared.get("is_synthetic"):
        st.warning("The prepared client data is SYNTHETIC (testing only).")
    for column, code in zip(st.columns(len(CLIENT_IDS)), CLIENT_IDS):
        client = (prepared.get("clients") or {}).get(code)
        org = orgs.get(code)
        with column.container(border=True):
            st.markdown(f"**{CLIENT_DISPLAY_NAMES[code]}**")
            active = org is not None and org["is_active"]
            ui.html_block(ui.badge("Active", "success") if active else ui.badge("Inactive / missing", "muted"))
            if client:
                train = client["train_classes"]
                total = train["benign"] + train["attack"]
                st.caption(f"Local data prepared: {ui.fmt_int(client['train_rows'])} training rows, "
                           f"{ui.fmt_pct(train['attack'] / total if total else None, 1)} ATTACK")
            else:
                st.caption("Local data not prepared yet.")
    if prepared.get("prepared"):
        st.caption(f"Partition strategy: {prepared['partition_strategy']} | source: {prepared['source_name']} | "
                   f"{prepared['num_features']} shared features")

    with st.expander("Readiness check"):
        dataset = st.selectbox("Dataset to check", list(DATASET_LABELS), format_func=DATASET_LABELS.get, key="fed_ready_ds")
        deep = st.checkbox("Deep data check (slower)", key="fed_ready_deep")
        if st.button("Run readiness check", key="fed_ready"):
            with st.spinner("Checking..."):
                result = ui.call(federated_service.get_federated_readiness, dataset, deep)
            if result:
                if result["ok"]:
                    st.success(f"Ready: Flower {result['flower']['version']}, {result['input_dim']} features, "
                               "identical feature order for all clients.")
                else:
                    for problem in result["problems"]:
                        st.error(problem)
                    for command in result["commands"]:
                        st.code(command, language="powershell")


# ---------------------------------------------------------------------------
# B + C: configuration and start
# ---------------------------------------------------------------------------
def _show_last_run() -> None:
    last = st.session_state.get(_LAST_RUN)
    if not last:
        return
    if last["success"]:
        st.success(f"Experiment {last['experiment_id']} completed after {ui.fmt_duration(last.get('duration_seconds'))} "
                   f"({last['rounds_completed']}/{last['rounds_requested']} rounds).")
        final = last.get("final_metrics") or {}
        ui.metric_row([("Accuracy", ui.fmt_pct(final.get("accuracy"))), ("Precision", ui.fmt_pct(final.get("precision"))),
                       ("Recall", ui.fmt_pct(final.get("recall"))), ("F1-score", ui.fmt_pct(final.get("f1"))),
                       ("ROC-AUC", ui.fmt_num(final.get("roc_auc")))])
    else:
        st.error(f"Experiment {last.get('experiment_id') or '(not created)'} did not complete "
                 f"(status: {last.get('status')}). {last.get('error') or ''}")
    for warning in last.get("warnings") or []:
        st.warning(warning)


def _train_tab() -> None:
    defaults = _defaults()
    running = federated_service.is_training_running()
    ui.section("Training configuration", "Defaults come from the project settings.")
    left, right = st.columns(2)
    dataset = left.selectbox("Dataset", list(DATASET_LABELS), format_func=DATASET_LABELS.get, key="fed_dataset")
    seed = right.number_input("Random seed", 0, 1_000_000, defaults["seed"], key="fed_seed")
    a, b, c, d = st.columns(4)
    rounds = a.number_input("Federated rounds", 1, 200, defaults["rounds"], key="fed_rounds")
    epochs = b.number_input("Local epochs per round", 1, 50, defaults["epochs"], key="fed_epochs")
    batch = c.number_input("Batch size", 1, 4096, defaults["batch"], key="fed_batch")
    lr = d.number_input("Learning rate", 0.00001, 1.0, defaults["lr"], step=0.0005, format="%.5f", key="fed_lr")

    with st.expander("Advanced options"):
        x, y = st.columns(2)
        min_clients = x.number_input("Minimum clients per round", 1, 3, 2, key="fed_min_clients",
                                     help="A round with fewer usable client updates is skipped.")
        threshold = y.slider("Final evaluation threshold", 0.05, 0.95, 0.5, 0.05, key="fed_threshold")
        pos_weight = st.checkbox("Weight classes in the local loss", value=True, key="fed_posweight")
        deep = st.checkbox("Run the deep data/leakage check first", value=True, key="fed_deep")
        promote = st.checkbox("Copy the new model to models/global/global_mlp.pt", value=True, key="fed_promote")
        prepare = st.checkbox("Rebuild client datasets from the selected dataset first", key="fed_prepare",
                              disabled=dataset == "current",
                              help="Overwrites data/clients and the shared preprocessor.")
        strategy, confirm = None, False
        if prepare and dataset != "current":
            strategy = st.selectbox("Distribution strategy", ["non_iid", "iid"], key="fed_strategy")
            confirm = st.checkbox("I understand the client datasets will be overwritten", key="fed_confirm")

    if running:
        st.warning("A federated training run is already in progress in this application.")
    if st.button("Start Federated Training", key="fed_start", type="primary", disabled=running):
        with st.spinner("Federated training is running (Flower server + 3 clients, FedAvg). This can take several "
                        "minutes. Please do not interact with the page until it finishes..."):
            result = ui.call(federated_service.start_federated_training, dataset=dataset,
                             prepare=bool(prepare and dataset != "current"), strategy=strategy,
                             rounds=int(rounds), local_epochs=int(epochs), batch_size=int(batch),
                             learning_rate=float(lr), seed=int(seed), min_successful_clients=int(min_clients),
                             use_pos_weight=pos_weight, threshold=float(threshold), promote=promote,
                             deep_check=deep, confirm_overwrite=confirm)
        if result is not None:
            st.session_state[_LAST_RUN] = result
            if result.get("experiment_id"):
                st.session_state["fed_result_select"] = result["experiment_id"]
    _show_last_run()


# ---------------------------------------------------------------------------
# D + E: results and visualizations
# ---------------------------------------------------------------------------
def _results_tab(history: list) -> None:
    if not history:
        ui.empty_state("No federated experiments yet", "Start one on the 'Configure & train' tab.")
        return
    ids = [h["experiment_id"] for h in history]
    if st.session_state.get("fed_result_select") not in ids:
        st.session_state.pop("fed_result_select", None)
    by_id = {h["experiment_id"]: h for h in history}
    experiment_id = st.selectbox("Experiment", ids, key="fed_result_select",
                                 format_func=lambda i: f"{i} - {by_id[i]['status']} - {by_id[i]['dataset_name']}")
    details = ui.call(federated_service.get_experiment_details, experiment_id)
    if not details:
        return
    summary = details["summary"]
    ui.html_block(f"<b>{experiment_id}</b> &nbsp; {ui.status_badge(summary['status'])}")
    st.caption(f"Dataset: {summary['dataset_name']} | partition: {details['dataset'].get('partition_strategy')} | "
               f"started {ui.fmt_time(summary['started_at'])} | finished {ui.fmt_time(summary['completed_at'])}")
    ui.metric_row([("Status", str(summary["status"])),
                   ("Rounds", f"{summary['rounds_completed']}/{summary['total_rounds']}"),
                   ("Local epochs", ui.fmt_int(summary["local_epochs"])),
                   ("Batch size", ui.fmt_int(summary["batch_size"])),
                   ("Learning rate", ui.fmt_num(summary["learning_rate"], 5))])
    if summary["status"] != "completed":
        if summary.get("possibly_interrupted"):
            st.warning("This experiment never finished. It may have been interrupted.")
        if summary.get("error"):
            st.error(summary["error"])
    if str(summary["dataset_name"]).lower().startswith("synthetic"):
        st.warning("Synthetic data: results only show that the software works.")

    final = details["final_evaluation"]
    ui.section("Final evaluation of the global model", "Held-out global test set, never used for local training.")
    if final.get("available"):
        ui.show_evaluation(final.get("metrics") or final.get("summary"), f"fed_final_{experiment_id}")
    else:
        ui.empty_state("No final evaluation", final.get("reason"))

    ui.section("Training visualizations")
    frame = ui.rounds_frame(details["rounds"])
    if frame.empty:
        ui.empty_state("No round-wise metrics stored for this experiment")
    else:
        left, right = st.columns(2)
        with left:
            ui.show_chart(ui.rounds_figure(frame, ["accuracy"], "Accuracy"), f"fed_acc_{experiment_id}", 320,
                          "Accuracy per round")
        with right:
            ui.show_chart(ui.rounds_figure(frame, ["loss"], "Loss"), f"fed_loss_{experiment_id}", 320,
                          "Loss per round")
        ui.show_chart(ui.rounds_figure(frame, ["accuracy", "precision", "recall", "f1"]),
                      f"fed_perf_{experiment_id}", 340, "Global model performance")
        skipped = frame[frame["aggregated"] == 0]["round"].tolist()
        if skipped:
            st.warning(f"Rounds {skipped} were skipped (too few usable client updates); the global model did not change.")
    clients = pd.DataFrame(details["client_table"])
    if not clients.empty and "train_loss" in clients:
        with st.expander("Per-client training results"):
            fig = go.Figure()
            for client_id, group in clients.groupby("client_id"):
                fig.add_trace(go.Scatter(x=group["round"], y=group["train_loss"], mode="lines+markers",
                                         name=str(group["display_name"].iloc[0])))
            fig.update_xaxes(title="Round", dtick=1)
            fig.update_yaxes(title="Local training loss")
            ui.show_chart(fig, f"fed_clients_{experiment_id}", 300)
            ui.show_table(clients)


def _history_tab(history: list) -> None:
    if not history:
        ui.empty_state("No experiment history yet")
        return
    frame = pd.DataFrame([{"Experiment": h["experiment_id"], "Status": h["status"], "Dataset": h["dataset_name"],
                           "Rounds": f"{h['rounds_completed']}/{h['total_rounds']}",
                           "Accuracy": (h["final_metrics"] or {}).get("accuracy"),
                           "F1": (h["final_metrics"] or {}).get("f1"),
                           "Started": ui.fmt_time(h["started_at"])} for h in history])
    ui.show_table(frame)
    done = [h for h in reversed(history) if h["final_metrics"]]
    if done:
        fig = go.Figure()
        for metric, color in (("accuracy", ui.COLORS["primary"]), ("f1", ui.COLORS["secondary"])):
            fig.add_trace(go.Scatter(x=[h["experiment_id"].replace("exp_", "") for h in done],
                                     y=[h["final_metrics"].get(metric) for h in done], mode="lines+markers",
                                     name=ui.METRIC_LABELS[metric], line={"color": color}))
        ui.show_chart(fig, "fed_history_chart", 320, "Final performance per experiment")


def render_page() -> None:
    """Render the federated learning page."""
    ui.begin_page(PAGE_TITLE, "Train a global threat-detection model across three organizations with Flower and "
                              "FedAvg, without sharing raw traffic.", PAGE_ICON)
    st.caption("Federated learning keeps raw records local, but model updates can still leak some information. "
               "It is not a complete privacy guarantee.")
    tabs = st.tabs(["Clients & readiness", "Configure & train", "Results", "History"])
    with tabs[0]:
        _clients_tab()
    with tabs[1]:
        _train_tab()
    history = ui.call(federated_service.get_experiment_history, limit=50, default=[])
    with tabs[2]:
        _results_tab(history)
    with tabs[3]:
        _history_tab(history)