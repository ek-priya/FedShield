"""
FedShield - frontend/ui.py

Shared UI helpers used by every page: styling, headers, metric cards, badges, empty states, safe service
calls, formatters and the Plotly chart builders.

SAFE CALLS
  ui.call(func, *args, default=None, show=True, **kwargs)   -> result, or `default` after showing a message
  ui.attempt(func, *args, show=True, **kwargs)              -> (ok, result)
Only ServiceError messages (already stripped of local folder paths by the backend) are shown to the user.
Any other exception is logged with its traceback and the user sees a generic message.

Colours follow the project palette (dark cybersecurity theme). Plotly charts get a transparent background so they
sit on the dark cards. Nothing here contains data: every number shown by a page comes from a backend service.
"""

import html
import logging
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend import ServiceError

logger = logging.getLogger(__name__)

APP_NAME = "FedShield"
TAGLINE = "Privacy-Preserving Collaborative Cyber Threat Detection"
CSS_PATH = Path(__file__).with_name("styles.css")

COLORS = {"background": "#0B1120", "sidebar": "#111827", "card": "#1E293B", "primary": "#38BDF8",
          "secondary": "#818CF8", "success": "#22C55E", "warning": "#F59E0B", "critical": "#EF4444",
          "text": "#F8FAFC", "muted": "#94A3B8"}
SEVERITY_ORDER = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
SEVERITY_COLORS = {"LOW": COLORS["primary"], "MEDIUM": COLORS["warning"], "HIGH": "#F97316",
                   "CRITICAL": COLORS["critical"]}
SEVERITY_ICONS = {"LOW": "🟦", "MEDIUM": "🟨", "HIGH": "🟧", "CRITICAL": "🟥"}
ALERT_STATUS_ORDER = ("OPEN", "ACKNOWLEDGED", "RESOLVED")
CLASS_COLORS = {"BENIGN": COLORS["success"], "ATTACK": COLORS["critical"]}
METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score",
                 "loss": "Loss", "roc_auc": "ROC-AUC"}
LABEL_LEGEND = "Classes: 0 = BENIGN (normal traffic), 1 = ATTACK (malicious traffic)."


# ---------------------------------------------------------------------------
# Page frame
# ---------------------------------------------------------------------------
def load_css() -> None:
    """Inject frontend/styles.css (safe to call on every rerun)."""
    try:
        css = CSS_PATH.read_text(encoding="utf-8")
    except OSError:
        logger.warning("Could not read %s", CSS_PATH)
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def begin_page(title: str, description: str, icon: str = "") -> None:
    """Load the CSS, show queued flash messages and draw the page header."""
    load_css()
    heading = html.escape(f"{icon} {title}".strip())
    st.markdown(f'<div class="fs-page-header"><h1>{heading}</h1><p>{html.escape(description)}</p></div>',
                unsafe_allow_html=True)
    show_flash()


def section(title: str, caption: Optional[str] = None) -> None:
    """A sub-heading with an optional muted caption."""
    st.subheader(title)
    if caption:
        st.caption(caption)


_FLASH_KEY = "_fs_flash"


def flash(message: str, kind: str = "success") -> None:
    """Queue a message that is shown at the top of the next page render (survives st.rerun())."""
    st.session_state.setdefault(_FLASH_KEY, []).append((kind, message))


def show_flash() -> None:
    """Show and clear the queued flash messages."""
    for kind, message in st.session_state.pop(_FLASH_KEY, []):
        {"success": st.success, "warning": st.warning, "error": st.error}.get(kind, st.info)(message)


# ---------------------------------------------------------------------------
# Safe backend calls
# ---------------------------------------------------------------------------
def show_service_error(error: ServiceError) -> None:
    """Show a ServiceError with a severity that fits its code."""
    code = getattr(error, "code", "service_error")
    text = error.message
    if code == "busy":
        st.warning(text)
    elif code in ("not_found", "unavailable"):
        st.warning(text)
    elif code == "database_error":
        st.error(f"The database could not be used. {text}")
    else:
        st.error(text)


def attempt(func: Callable, *args, show: bool = True, **kwargs) -> tuple:
    """Call a backend function. Returns (True, result) or (False, None); never raises."""
    try:
        return True, func(*args, **kwargs)
    except ServiceError as exc:
        if show:
            show_service_error(exc)
        return False, None
    except Exception:  # noqa: BLE001 - the user gets a generic message, the log gets the traceback
        logger.exception("Unexpected error in %s", getattr(func, "__name__", repr(func)))
        if show:
            st.error("An unexpected error occurred. Details were written to the application log.")
        return False, None


def call(func: Callable, *args, default: Any = None, show: bool = True, **kwargs) -> Any:
    """Like attempt() but returns just the result (or `default` on failure)."""
    ok, result = attempt(func, *args, show=show, **kwargs)
    return result if ok else default


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def fmt_int(value) -> str:
    return "n/a" if value is None else f"{int(value):,}"


def fmt_pct(value, digits: int = 2) -> str:
    """Fraction (0-1) as a percentage text; None -> 'n/a'."""
    return "n/a" if value is None else f"{100.0 * float(value):.{digits}f}%"


def fmt_num(value, digits: int = 4) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def fmt_time(value) -> str:
    """ISO timestamp -> 'YYYY-MM-DD HH:MM UTC' ('-' when missing)."""
    if not value:
        return "-"
    stamp = pd.to_datetime(value, utc=True, errors="coerce")
    return "-" if pd.isna(stamp) else stamp.strftime("%Y-%m-%d %H:%M UTC")


def fmt_duration(seconds) -> str:
    if seconds is None:
        return "n/a"
    seconds = float(seconds)
    return f"{seconds:.1f} s" if seconds < 120 else f"{seconds / 60:.1f} min"


# ---------------------------------------------------------------------------
# Visual building blocks
# ---------------------------------------------------------------------------
def badge(text, tone: str = "info") -> str:
    """HTML for a small coloured badge. tone: info | success | warning | critical | muted | high."""
    return f'<span class="fs-badge fs-{tone}">{html.escape(str(text))}</span>'


def severity_badge(severity: str) -> str:
    tone = {"LOW": "info", "MEDIUM": "warning", "HIGH": "high", "CRITICAL": "critical"}.get(str(severity), "muted")
    return badge(severity, tone)


def status_badge(status: str) -> str:
    tone = {"OPEN": "warning", "ACKNOWLEDGED": "info", "RESOLVED": "success", "completed": "success",
            "running": "info", "created": "muted", "failed": "critical"}.get(str(status), "muted")
    return badge(status, tone)


def html_block(markup: str) -> None:
    """Render trusted HTML (callers must html.escape any dynamic text)."""
    st.markdown(markup, unsafe_allow_html=True)


def metric_row(items: Iterable[tuple]) -> None:
    """items: (label, value_text[, help_text]) tuples shown as native Streamlit metrics."""
    items = list(items)
    for column, item in zip(st.columns(len(items)), items):
        column.metric(item[0], item[1], help=item[2] if len(item) > 2 else None)


def empty_state(title: str, hint: Optional[str] = None, icon: str = "📭") -> None:
    """A friendly 'nothing here yet' panel."""
    hint_html = f"<p>{html.escape(hint)}</p>" if hint else ""
    html_block(f'<div class="fs-empty"><div class="fs-empty-icon">{icon}</div>'
               f"<h4>{html.escape(title)}</h4>{hint_html}</div>")



def show_table(frame: pd.DataFrame, height: Optional[int] = None) -> None:
    """Render a full-width HTML table without requiring PyArrow."""
    table_html = frame.to_html(
        index=False,
        escape=True,
        border=0,
        classes="fs-data-table",
    )

    max_height = f"max-height: {int(height)}px;" if height else ""

    st.markdown(
        f"""
        <div style="width:100%; overflow:auto; {max_height}">
            <style>
                .fs-data-table {{
                    width: 100%;
                    border-collapse: collapse;
                    font-size: 13px;
                }}
                .fs-data-table th,
                .fs-data-table td {{
                    padding: 9px 12px;
                    text-align: left;
                    border-bottom: 1px solid #334155;
                }}
                .fs-data-table th {{
                    font-weight: 600;
                    background-color: #1e293b;
                }}
            </style>
            {table_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def style_figure(fig: go.Figure, height: int = 340, title: Optional[str] = None) -> go.Figure:
    """Apply the dark FedShield look to a Plotly figure."""
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font={"color": COLORS["text"]}, height=height,
                      margin={"l": 10, "r": 10, "t": 45 if title else 15, "b": 10},
                      legend={"orientation": "h", "y": -0.22})
    if title:
        fig.update_layout(title={"text": title, "font": {"size": 15}})
    fig.update_xaxes(gridcolor="#334155", zeroline=False)
    fig.update_yaxes(gridcolor="#334155", zeroline=False)
    return fig


def show_chart(fig: go.Figure, key: str, height: int = 340, title: Optional[str] = None) -> None:
    """Draw a styled figure (a unique key is required when several charts share a page)."""
    st.plotly_chart(style_figure(fig, height, title), use_container_width=True, key=key)


def class_donut(benign: int, attack: int) -> go.Figure:
    """BENIGN vs ATTACK donut chart."""
    fig = go.Figure(go.Pie(labels=["BENIGN", "ATTACK"], values=[benign, attack], hole=0.55,
                           marker={"colors": [CLASS_COLORS["BENIGN"], CLASS_COLORS["ATTACK"]]},
                           textinfo="label+percent", sort=False))
    return fig


def severity_bar(by_severity: dict) -> go.Figure:
    """Alert counts per severity (LOW..CRITICAL)."""
    values = [int(by_severity.get(level, 0)) for level in SEVERITY_ORDER]
    return go.Figure(go.Bar(x=list(SEVERITY_ORDER), y=values, text=values, textposition="outside",
                            marker={"color": [SEVERITY_COLORS[level] for level in SEVERITY_ORDER]}))


_ROUND_KEYS = {"round": "round", "round_number": "round", "accuracy": "accuracy", "global_accuracy": "accuracy",
               "loss": "loss", "global_loss": "loss", "precision": "precision", "global_precision": "precision",
               "recall": "recall", "global_recall": "recall", "f1": "f1", "global_f1_score": "f1",
               "aggregated": "aggregated"}
_ROUND_COLUMNS = ["round", "accuracy", "loss", "precision", "recall", "f1", "aggregated"]


def rounds_frame(rounds: Optional[list]) -> pd.DataFrame:
    """Normalise per-round dictionaries (dashboard or experiment style) into one DataFrame."""
    rows = [{_ROUND_KEYS[k]: v for k, v in item.items() if k in _ROUND_KEYS} for item in (rounds or [])]
    frame = pd.DataFrame(rows, columns=_ROUND_COLUMNS)
    for column in _ROUND_COLUMNS[:-1]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values("round").reset_index(drop=True)


def rounds_figure(frame: pd.DataFrame, metrics: Iterable[str], y_title: str = "Score") -> go.Figure:
    """Line chart of the chosen metric columns per federated round (round 0 = untrained model)."""
    fig = go.Figure()
    palette = [COLORS["primary"], COLORS["secondary"], COLORS["success"], COLORS["warning"]]
    for index, metric in enumerate(metrics):
        if metric in frame and frame[metric].notna().any():
            fig.add_trace(go.Scatter(x=frame["round"], y=frame[metric], mode="lines+markers",
                                     name=METRIC_LABELS.get(metric, metric),
                                     line={"color": palette[index % len(palette)]}))
    fig.update_xaxes(title="Federated round (0 = untrained initial model)", dtick=1)
    fig.update_yaxes(title=y_title)
    return fig


def confusion_matrix_figure(matrix: list) -> go.Figure:
    """Heatmap of a 2 x 2 confusion matrix [[TN, FP], [FN, TP]]."""
    fig = go.Figure(go.Heatmap(z=matrix, x=["Predicted BENIGN", "Predicted ATTACK"],
                               y=["True BENIGN", "True ATTACK"], colorscale="Blues", texttemplate="%{z:,}",
                               showscale=False))
    fig.update_yaxes(autorange="reversed")
    return fig


def show_evaluation(metrics: Optional[dict], key: str, show_report: bool = True) -> None:
    """Metric cards + confusion matrix + report for a metrics dictionary (full or summary-only)."""
    if not metrics:
        empty_state("No evaluation metrics available", "Metrics appear after a model has been evaluated.")
        return
    metric_row([("Accuracy", fmt_pct(metrics.get("accuracy"))),
                ("Precision", fmt_pct(metrics.get("precision")), "Share of ATTACK predictions that were correct."),
                ("Recall", fmt_pct(metrics.get("recall")), "Share of real ATTACK records that were found."),
                ("F1-score", fmt_pct(metrics.get("f1"))),
                ("ROC-AUC", fmt_num(metrics.get("roc_auc")), "'n/a' when it could not be computed.")])
    if metrics.get("false_positive_rate") is not None or metrics.get("num_samples") is not None:
        metric_row([("False positive rate", fmt_pct(metrics.get("false_positive_rate")),
                     "BENIGN records wrongly flagged as ATTACK."),
                    ("False negative rate", fmt_pct(metrics.get("false_negative_rate")),
                     "ATTACK records that were missed."),
                    ("Test records", fmt_int(metrics.get("num_samples")))])
    matrix = metrics.get("confusion_matrix")
    if matrix:
        show_chart(confusion_matrix_figure(matrix), f"{key}_confusion", 330, "Confusion matrix")
    if show_report and metrics.get("classification_report_text"):
        with st.expander("Classification report"):
            st.code(metrics["classification_report_text"])
    for note in metrics.get("notes") or []:
        st.caption(f"Note: {note}")