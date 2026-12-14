"""Front-Door dashboard: classifier results and surgery appointment uploads."""

import csv
import re
from pathlib import Path
from threading import Lock

import gspread

import pandas as pd
import streamlit as st

from typing import get_args

from front_door.primary_care_categories import (
    Destination,
    Intent,
    PRESENTING_COMPLAINTS,
    Urgency,
)

DATA_DIR = Path(__file__).with_name("data")
JUNE_CSV = DATA_DIR / "jun_classification_results.csv"
NOV_CSV = DATA_DIR / "nov_classification_results.csv"
TRUE_APPOINTMENTS_CSV = DATA_DIR / "true_apppointments.csv"
TRUE_APPOINTMENT_FIELDS = (
    "GP acute available",
    "GP acute booked",
    "GP routine available",
    "GP routine booked",
    "Online available",
    "Online booked",
)
WEEK_ID_PATTERN = re.compile(r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)_[0-9]{2}")

MONTHS = ["June", "November"]

METRICS = [
    ("Presenting complaint", "presenting_complaint", "systemone_presenting_complaint"),
    ("Clinical urgency", "clinical_urgency", "systemone_clinical_urgency"),
    ("Appropriate destination", "appropriate_destination", "systemone_appropriate_destination"),
    ("Intent", "intent", "systemone_intent"),
]


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_destination_table() -> pd.DataFrame:
    df = pd.read_csv(Path(__file__).with_name("destinationtable.csv"))
    for col in ["June LLM", "June True Apps", "June Diff", "Nov LLM", "Nov True Apps", "Nov Diff"]:
        df[col] = df[col].astype("Int64")
    return df


ROTA_TYPE_MAP = {
    "Stanhope Mews GP": "GP",
    "Stanhope Mews Registrar": "GP",
    "Med Student Session": "GP",
    "Stanhope Mews Nurse Practitioner": "Nurses",
    "Stanhope Mews Nurse": "Nurses",
    "Stanhope Mews Pharmacist ARRS": "Pharmacist ARRS",
    "HCA Session": "HCA",
    "Stanhope Mews Physicians Associate ARRS": "HCA",
    "Physiotherapy": "Physio",
}


@st.cache_data(show_spinner=False)
def load_mapping() -> dict:
    df = pd.read_csv(Path(__file__).with_name("mapping.csv"))
    return dict(zip(df["LLM Classification"], df["True Appointment classes"].fillna("")))


def rota_counts(df: pd.DataFrame | None) -> dict:
    if df is None or "Rota type" not in df.columns:
        return {}
    raw = df["Rota type"].dropna()
    mapped = raw.map(ROTA_TYPE_MAP).fillna(raw)
    return mapped.value_counts().to_dict()


def build_destination_table(counts, order, june_file, nov_file) -> pd.DataFrame:
    mapping = load_mapping()
    june_rota = rota_counts(june_file)
    nov_rota = rota_counts(nov_file)
    june_llm = counts["June"]["LLM"]
    nov_llm = counts["November"]["LLM"]
    rows = []
    for cat in order:
        cls = mapping.get(cat, "")
        if not cls:
            continue
        j_llm = int(june_llm.get(cat, 0))
        n_llm = int(nov_llm.get(cat, 0))
        j_true = int(june_rota.get(cls, 0)) if june_file is not None else None
        n_true = int(nov_rota.get(cls, 0)) if nov_file is not None else None
        rows.append(
            {
                "LLM Classification": cat,
                "True Appointment classes": cls,
                "June LLM": j_llm,
                "June True Apps": j_true,
                "June Diff": abs(j_true - j_llm) if j_true is not None else None,
                "Nov LLM": n_llm,
                "Nov True Apps": n_true,
                "Nov Diff": abs(n_true - n_llm) if n_true is not None else None,
            }
        )
    df = pd.DataFrame(rows)
    for col in ["June LLM", "June True Apps", "June Diff", "Nov LLM", "Nov True Apps", "Nov Diff"]:
        df[col] = df[col].astype("Int64")
    return df


def paired_counts(frame: pd.DataFrame, llm_col: str, sys_col: str) -> pd.DataFrame:
    """Count paired LLM/System One labels, ignoring blank/unpaired rows."""
    cols = [llm_col, sys_col]
    paired = frame[cols].replace(r"^\s*$", pd.NA, regex=True).dropna()
    counts = paired.apply(lambda col: col.value_counts()).fillna(0).astype(int)
    counts.columns = ["LLM", "System One"]
    return counts


def metric_order(counts_by_month: dict[str, pd.DataFrame], show_systemone: bool) -> list[str]:
    totals = pd.concat(counts_by_month.values()).groupby(level=0).sum()
    cols = ["LLM", "System One"] if show_systemone else ["LLM"]
    return totals.sort_values(cols, ascending=False).index.tolist()


def metric_chart(order: list[str], counts_by_month: dict[str, pd.DataFrame], show_systemone: bool):
    cols = ["LLM", "System One"] if show_systemone else ["LLM"]
    series = []
    for month in MONTHS:
        counts = counts_by_month.get(month)
        for col in cols:
            values = (
                counts[col].reindex(order, fill_value=0).tolist()
                if counts is not None and col in counts
                else [0] * len(order)
            )
            series.append({"name": f"{month} — {col}", "type": "bar", "data": values})
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 0, "left": "center", "type": "scroll"},
        "grid": {"left": "22%", "right": "8%", "top": 56, "bottom": 24},
        "xAxis": {"type": "value", "name": "Number of calls", "nameLocation": "middle", "nameGap": 28},
        "yAxis": {"type": "category", "inverse": True, "data": order},
        "series": series,
    }


def chart_height(n_categories: int) -> int:
    return 60 + 22 * n_categories


def highlight_negative(val):
    if isinstance(val, (int, float)) and pd.notna(val) and val < 0:
        return "background-color: orange"
    return ""


TRANSCRIPTS_DIR = Path(__file__).with_name("transcripts")


@st.cache_data(show_spinner=False)
def load_manifest() -> pd.DataFrame:
    return pd.read_csv(TRANSCRIPTS_DIR / "manifest.csv")


@st.cache_data(show_spinner=False)
def load_transcript_text(month: str, audio: str) -> str:
    path = TRANSCRIPTS_DIR / f"{month}_{audio}.txt"
    return path.read_text(encoding="utf-8") if path.exists() else "(transcript file not found)"


CORRECTION_OPTIONS = {
    "presenting_complaint": sorted(PRESENTING_COMPLAINTS),
    "clinical_urgency": sorted(get_args(Urgency)),
    "appropriate_destination": sorted(get_args(Destination)),
    "intent": sorted(get_args(Intent)),
}

REVIEW_FIELDS = [
    ("presenting_complaint", "Presenting complaint"),
    ("clinical_urgency", "Clinical urgency"),
    ("appropriate_destination", "Appropriate destination"),
    ("intent", "Intent"),
]
REVIEW_OUT = DATA_DIR / "human_review.csv"


@st.cache_resource
def review_spreadsheet():
    config = st.secrets["connections"]["gsheets"]
    client = gspread.service_account_from_dict(dict(config))
    target = config["spreadsheet"]
    if target.startswith("https://"):
        return client.open_by_url(target)
    return client.open(target)


@st.cache_resource
def review_write_lock():
    return Lock()


def sheet_error(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    detail = f"HTTP {status}" if status else type(exc).__name__
    return (
        f"Google Sheets request failed ({detail}). Check the spreadsheet in "
        "connections.gsheets, Google Sheets API access, and the service account's Editor permission."
    )


class ReviewHeaderError(ValueError):
    pass


class TrueAppointmentLayoutError(ValueError):
    pass


def true_appointment_values(week_id: str | None = None, counts: list[int] | None = None):
    with TRUE_APPOINTMENTS_CSV.open(encoding="utf-8-sig", newline="") as source:
        header, *metrics = csv.reader(source)

    labels = [row[0] for row in metrics]
    with review_write_lock():
        book = review_spreadsheet()
        try:
            sheet = book.worksheet("True_appointments")
        except gspread.WorksheetNotFound:
            sheet = book.add_worksheet(title="True_appointments", rows=100, cols=26)

        rows = sheet.get_all_values()
        if not rows:
            sheet.update("A1", [header, *[[label, *map(int, values)] for label, *values in metrics]])
            rows = [header, *metrics]
        elif len(rows) != len(labels) + 1 or [row[0] for row in rows[1:]] != labels:
            raise TrueAppointmentLayoutError("The True_appointments worksheet must use the same metric rows as the seed CSV.")

        if week_id is not None and counts is not None:
            header = rows[0]
            column = header.index(week_id) + 1 if week_id in header else len(header) + 1
            if column > sheet.col_count:
                sheet.resize(cols=column)
            values = [week_id, *map(str, counts)]
            sheet.update(gspread.utils.rowcol_to_a1(1, column), [[week_id], *[[count] for count in counts]])
            if column > len(header):
                for row, value in zip(rows, values):
                    row.append(value)
            else:
                for row, value in zip(rows, values):
                    row[column - 1] = value
    return rows


def render_true_appointments():
    with st.form("true_appointments"):
        week_id = st.text_input(
            "Week identifier",
            placeholder="jun_26",
            help="Use the three-letter month abbreviation, an underscore, and the two-digit year.",
        ).strip().lower()
        fields = [
            st.number_input(label, min_value=0, step=1, value=None)
            for label in TRUE_APPOINTMENT_FIELDS
        ]
        st.caption("Submitting an existing week identifier updates that column.")
        submitted = st.form_submit_button("Submit")

    valid = submitted and WEEK_ID_PATTERN.fullmatch(week_id) and None not in fields
    if submitted and not valid:
        st.error("Enter a week identifier like jun_26 and fill in all six counts.")

    try:
        rows = true_appointment_values(week_id, fields) if valid else true_appointment_values()
    except TrueAppointmentLayoutError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(sheet_error(exc))
        return

    if valid:
        st.success(f"Saved {week_id} to True_appointments.")
    st.dataframe(pd.DataFrame(rows[1:], columns=["Metric", *rows[0][1:]]), hide_index=True)


def save_review_to_sheet(rec: dict):
    book = review_spreadsheet()
    try:
        sheet = book.worksheet("reviews")
    except gspread.WorksheetNotFound:
        sheet = book.add_worksheet(title="reviews", rows=1000, cols=len(rec))

    rows = sheet.get_all_values()
    if not rows:
        sheet.update("A1", [list(rec), list(rec.values())])
        return
    header = rows[0]
    if set(header) != set(rec) or len(header) != len(rec):
        raise ReviewHeaderError("The reviews worksheet headers must match reviews_template.csv.")

    values = [rec[col] for col in header]
    month_col, audio_col = header.index("month"), header.index("audio")
    for number, existing in enumerate(rows[1:], start=2):
        if (existing[month_col], existing[audio_col]) == (rec["month"], rec["audio"]):
            sheet.update(f"A{number}", [values])
            return
    sheet.append_row(values)


def load_reviews() -> tuple[pd.DataFrame | None, set[tuple[str, str]] | None]:
    sheet_keys = set()
    try:
        sheet = review_spreadsheet().worksheet("reviews")
        records = sheet.get_all_records(numericise_ignore=["all"], value_render_option="UNFORMATTED_VALUE")
        if records:
            df = pd.DataFrame(records)
            for field, _ in REVIEW_FIELDS:
                col = f"{field}_correct"
                if col in df:
                    df[col] = df[col].astype(str).str.lower().eq("true")
            return df, set(zip(df["month"], df["audio"]))
    except gspread.WorksheetNotFound:
        pass
    except Exception as exc:
        sheet_keys = None
        st.warning(sheet_error(exc) + " Showing locally available reviews.")
    if REVIEW_OUT.exists():
        return pd.read_csv(REVIEW_OUT), sheet_keys
    return None, sheet_keys


def save_review(row: pd.Series):
    m = row["month"]
    audio = row["audio"]
    rec = {"month": m, "audio": audio}
    for field, _ in REVIEW_FIELDS:
        predicted = row.get(field, "")
        correct = bool(st.session_state.get(f"hr_{field}_{m}_{audio}", True))
        corrected = st.session_state.get(f"hr_fix_{field}_{m}_{audio}")
        rec[field] = predicted
        rec[f"{field}_correct"] = correct
        rec[f"{field}_actual"] = predicted if correct else (corrected or "")
    with review_write_lock():
        try:
            save_review_to_sheet({k: "" if pd.isna(v) else v for k, v in rec.items()})
        except Exception as exc:
            st.error(str(exc) if isinstance(exc, ReviewHeaderError) else sheet_error(exc))
            synced = False
        else:
            synced = True
            st.toast("Review saved to Google Sheets.", icon=":material/cloud_done:")

        try:
            out = pd.DataFrame([rec])
            if REVIEW_OUT.exists():
                prev = pd.read_csv(REVIEW_OUT)
                prev = prev[~((prev["month"] == m) & (prev["audio"] == audio))]
                out = pd.concat([prev, out], ignore_index=True)
            temp = REVIEW_OUT.with_suffix(".csv.tmp")
            out.to_csv(temp, index=False)
            temp.replace(REVIEW_OUT)
        except OSError:
            st.warning("The local review copy could not be written.")
            if not synced:
                st.toast("Review could not be saved. Please retry.", icon=":material/error:")
        else:
            if not synced:
                st.toast("Review saved locally. Submit again to retry Google Sheets.", icon=":material/warning:")
    return synced


@st.dialog("Reset human review?")
def confirm_review_reset():
    st.warning(
        "All human review data for every transcript and reviewer will be deleted "
        "from Google Sheets and the local backup. This cannot be undone."
    )
    with st.container(horizontal=True):
        if st.button("Cancel"):
            st.rerun()
        confirmed = st.button("Delete all human reviews", type="primary")
    if not confirmed:
        return

    with review_write_lock():
        try:
            sheet = review_spreadsheet().worksheet("reviews")
            if sheet.row_count > 1:
                sheet.batch_clear([f"2:{sheet.row_count}"])
        except gspread.WorksheetNotFound:
            pass
        except Exception as exc:
            st.error(sheet_error(exc) + " The local backup was retained.")
            return
        try:
            REVIEW_OUT.with_suffix(".csv.tmp").unlink(missing_ok=True)
            REVIEW_OUT.unlink(missing_ok=True)
        except OSError:
            st.error("Google Sheets is clear, but the local backup could not be deleted. Retry the reset.")
            return

    for key in list(st.session_state):
        if key.startswith("hr_") and key != "hr_month":
            del st.session_state[key]
    st.session_state["review_reset_complete"] = True
    st.rerun()


def render_human_review():
    manifest_path = TRANSCRIPTS_DIR / "manifest.csv"
    if not manifest_path.exists():
        st.info("No review set yet. Run the sampling script to select 100 June + 100 November transcripts.")
        return
    manifest = load_manifest()

    st.markdown("""
**How the scores work**

- **Accuracy** — the share of transcripts where the LLM's classification is correct.
- **Precision** — of all the calls the model assigned to a class, the share that really belong there. High precision means few false alarms.
- **Recall** — of all the calls that really belong to a class, the share the model found. High recall means few misses.
- **F1** — the harmonic mean of precision and recall: a single balanced score that punishes doing badly on either.
""")

    saved = {}
    corrected = {}
    reviewed = set()
    prev, sheet_keys = load_reviews()
    if prev is not None and all(f"{f}_correct" in prev.columns for f, _ in REVIEW_FIELDS):
        for _, r in prev.iterrows():
            reviewed.add((r["month"], r["audio"]))
            for field, _ in REVIEW_FIELDS:
                saved[(r["month"], r["audio"], field)] = bool(r[f"{field}_correct"])
                actual = r.get(f"{field}_actual")
                if not saved[(r["month"], r["audio"], field)] and pd.notna(actual) and actual:
                    corrected[(r["month"], r["audio"], field)] = actual
    for _, row in manifest.iterrows():
        for field, _ in REVIEW_FIELDS:
            m, audio = row["month"], row["audio"]
            key = f"hr_{field}_{m}_{audio}"
            if key not in st.session_state:
                st.session_state[key] = saved.get((m, audio, field), True)
            fix_key = f"hr_fix_{field}_{m}_{audio}"
            if fix_key not in st.session_state:
                st.session_state[fix_key] = corrected.get((m, audio, field))

    month = st.segmented_control("Month", ["June", "Nov"], default="June", key="hr_month")
    progress_slot = st.empty()
    sub = manifest[manifest["month"] == month] if month else manifest
    with st.expander(f"Review transcripts ({len(sub)})", expanded=True):
        st.caption("Submit each transcript to confirm all classifications are correct, or untick a classification and select its correction before submitting.")
        for n, (_, row) in enumerate(sub.iterrows(), start=1):
            m, audio = row["month"], row["audio"]
            header = (
                f"**{n:03d}** — {row.get('topic', '')} | "
                f"{row.get('clinical_urgency', '')} | {row.get('appropriate_destination', '')}"
            )
            with st.expander(header, icon=":material/call:"):
                changed = False
                missing_correction = False
                for field, label in REVIEW_FIELDS:
                    cb_key = f"hr_{field}_{m}_{audio}"
                    checked = st.checkbox(
                        f"**{label}:** {row.get(field, '')}",
                        key=cb_key,
                    )
                    review_key = (m, audio, field)
                    if checked != saved.get(review_key, True):
                        changed = True
                    if not checked:
                        actual = st.selectbox(
                            f"Correct {label.lower()}",
                            CORRECTION_OPTIONS[field],
                            index=None,
                            placeholder="Select the correct label",
                            key=f"hr_fix_{field}_{m}_{audio}",
                        )
                        if actual != corrected.get(review_key):
                            changed = True
                        if actual is None:
                            st.warning("Required field")
                            missing_correction = True
                        st.divider()
                retry_key = f"hr_retry_{m}_{audio}"
                if (m, audio) not in reviewed or changed or st.session_state.get(retry_key):
                    submit = st.empty()
                    if submit.button("Submit review", key=f"hr_submit_{m}_{audio}", type="primary", icon=":material/cloud_upload:"):
                        if missing_correction:
                            st.toast("Select a correction for each unchecked field.", icon=":material/warning:")
                        else:
                            synced = save_review(row)
                            st.session_state[retry_key] = not synced
                            if synced:
                                submit.empty()
                            prev, sheet_keys = load_reviews()
                st.markdown(f"### {row.get('summary', '')}")
                st.divider()
                st.text(load_transcript_text(m, audio))

    if sheet_keys is None:
        progress_slot.caption("Review progress unavailable while Google Sheets is unreachable.")
    else:
        sample = set(zip(sub["month"], sub["audio"]))
        completed = len(sample & sheet_keys)
        total = len(sample)
        progress_slot.progress(
            completed / total if total else 0.0,
            text=f"{completed} of {total} transcripts reviewed · {month or 'All months'}",
        )

    st.divider()
    if prev is not None and all(f"{f}_correct" in prev.columns for f, _ in REVIEW_FIELDS):
        report_review_metrics(prev, manifest)


def render_review_roc(reviews: pd.DataFrame, manifest: pd.DataFrame, field: str, field_label: str):
    st.subheader(f"Can confidence identify {field_label.lower()} errors?")
    st.caption("Each point represents a cutoff for overall call confidence. Calls at or below it are flagged for review.")
    keys = ["month", "audio"]
    flag = f"{field}_correct"
    scored = reviews.drop_duplicates(keys, keep="last").merge(
        manifest[keys + ["confidence"]], on=keys, how="left", validate="one_to_one"
    )
    scored["confidence"] = pd.to_numeric(scored["confidence"], errors="coerce")
    scored = scored[scored["confidence"].between(0, 1)].dropna(subset=[flag])
    needs_fix = scored[flag].eq(False)
    positives = int(needs_fix.sum())
    negatives = len(scored) - positives
    st.caption(f"Of the scored {field_label.lower()} predictions, reviewers corrected {positives} and accepted {negatives}.")
    if not positives or not negatives:
        st.info("The ROC curve needs at least one accepted and one corrected prediction for this field, each with a valid confidence score.")
        return

    counts = needs_fix.groupby(scored["confidence"], sort=True).agg(["sum", "count"])
    tpr = counts["sum"].cumsum() / positives
    fpr = (counts["count"] - counts["sum"]).cumsum() / negatives
    points = [[0.0, 0.0], *map(list, zip(fpr, tpr))]
    auc = sum((x2 - x1) * (y1 + y2) / 2 for (x1, y1), (x2, y2) in zip(points, points[1:]))
    st.metric(f"ROC AUC for {field_label.lower()} errors", f"{auc:.3f}")
    st.caption(
        f"Across pairs of corrected and accepted {field_label.lower()} predictions, "
        f"lower confidence ranked the corrected prediction first {auc:.1%} of the time, "
        "counting ties as half. A value of 50% corresponds to chance ranking."
    )
    st.echarts_chart({
        "grid": {"left": 75, "bottom": 65},
        "xAxis": {"type": "value", "min": 0, "max": 1, "name": "False positive rate", "nameLocation": "middle", "nameGap": 35},
        "yAxis": {"type": "value", "min": 0, "max": 1, "name": "True positive rate", "nameLocation": "middle", "nameGap": 40},
        "series": [
            {"type": "line", "data": [[0, 0], [1, 1]], "symbol": "none", "lineStyle": {"type": "dashed", "color": "#888"}},
            {"type": "line", "data": points, "symbolSize": 5,
             "lineStyle": {"color": "#ec5d4b"}, "itemStyle": {"color": "#ec5d4b"}},
        ],
    }, height=350, alt=f"ROC curve for detecting {field_label.lower()} errors, AUC {auc:.3f}. The dashed diagonal represents chance ranking.")


def report_review_metrics(out: pd.DataFrame, manifest: pd.DataFrame):
    rows = []
    for field, label in REVIEW_FIELDS:
        flagged = out[f"{field}_correct"]
        accuracy = round(flagged.mean(), 3)
        # single-label classification: micro precision = micro recall = accuracy
        rows.append({"field": label, "accuracy": accuracy, "precision": accuracy, "recall": accuracy})
    st.dataframe(pd.DataFrame(rows), alt="Review metrics per classification field")

    st.caption("Per-class precision/recall from corrections — TP = predicted and confirmed, FP = predicted but corrected, FN = corrected to this class from another. Small samples: treat as triage, not final scores.")
    rows = []
    for field, label in REVIEW_FIELDS:
        actual_col = f"{field}_actual"
        if actual_col not in out:
            continue
        sub = out[[field, f"{field}_correct", actual_col]].copy()
        sub[actual_col] = sub[actual_col].fillna("").replace("", pd.NA)
        # actual = prediction when confirmed correct, else the correction (may be unknown/NA)
        sub["actual"] = sub[field].where(sub[f"{field}_correct"], sub[actual_col])
        sub["wrong"] = ~sub[f"{field}_correct"]
        classes = sorted(set(sub[field]) | set(sub["actual"].dropna()))
        for c in classes:
            tp = int(((sub[field] == c) & (sub["actual"] == c)).sum())
            # FP: predicted c but reviewer said wrong, whether or not a correction was given
            fp = int(((sub[field] == c) & sub["wrong"]).sum())
            fn = int(((sub["actual"] == c) & (sub[field] != c)).sum())
            if tp + fp + fn == 0:
                continue
            precision = tp / (tp + fp) if tp + fp else None
            recall = tp / (tp + fn) if tp + fn else None
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision is not None and recall is not None and (precision + recall)
                else None
            )
            rows.append({
                "field": label, "class": c, "TP": tp, "FP": fp, "FN": fn,
                "precision": round(precision, 3) if precision is not None else None,
                "recall": round(recall, 3) if recall is not None else None,
                "F1": round(f1, 3) if f1 is not None else None,
            })
    if rows:
        st.dataframe(pd.DataFrame(rows), height=400, alt="Per-class precision, recall and F1 from corrections")

    # --- Confusion matrix (rows with a known actual label) ---
    st.divider()
    st.header("Confusion matrix")
    field_label = st.selectbox(
        "Field for confusion matrix and ROC curve",
        [label for _, label in REVIEW_FIELDS],
        key="hr_cm_field",
    )
    field = dict((label, field) for field, label in REVIEW_FIELDS)[field_label]
    render_confusion_matrix(out, field, field_label)
    render_review_roc(out, manifest, field, field_label)


def render_confusion_matrix(out: pd.DataFrame, field: str, field_label: str):
    sub = out[[field, f"{field}_actual"]].copy()
    sub[f"{field}_actual"] = sub[f"{field}_actual"].fillna("").replace("", pd.NA)
    sub = sub.dropna(subset=[f"{field}_actual"])
    if sub.empty:
        st.info("No corrected labels yet — untick a classification and pick the correct one to build the confusion matrix.")
        return
    classes = sorted(set(sub[field]) | set(sub[f"{field}_actual"]))
    cm = pd.crosstab(sub[f"{field}_actual"], sub[field]).reindex(index=classes, columns=classes, fill_value=0)
    data = [
        [pred, act, int(cm.loc[act, pred])]
        for act in classes
        for pred in classes
    ]
    # Reserve space for the rotated labels, axis title and legend separately from the cells.
    grid_top = 24
    row_height = 16 if field == "presenting_complaint" else 32
    grid_height = row_height * len(classes)
    height = grid_top + grid_height + 165
    st.echarts_chart(
        {
            "tooltip": {"position": "top", "formatter": "actual {@[1]} predicted {@[0]}: {@[2]}"},
            "grid": {"left": "26%", "right": "6%", "top": grid_top, "height": grid_height, "outerBoundsMode": "none"},
            "xAxis": {"type": "category", "data": classes, "name": "Predicted", "nameLocation": "middle", "nameGap": 90, "axisLabel": {"rotate": 45}},
            "yAxis": {"type": "category", "data": classes, "inverse": True, "name": "Actual", "nameLocation": "middle", "nameGap": 170},
            "visualMap": {"min": 0, "max": int(cm.values.max()) or 1, "orient": "horizontal", "left": "center", "bottom": 0, "textStyle": {"fontSize": 11}},
            "series": [{
                "type": "heatmap",
                "data": data,
                "label": {"show": True, "fontSize": 9},
                "emphasis": {"itemStyle": {"shadowBlur": 8, "shadowColor": "rgba(0,0,0,0.3)"}},
            }],
        },
        height=height,
        alt=f"Confusion matrix for {field_label}: actual vs predicted class counts",
    )


def render_dashboard(show_systemone: bool, june: pd.DataFrame, nov: pd.DataFrame, uploaded: dict):
    # --- Classifier comparisons ---
    metric_data = {}
    for title, llm_col, sys_col in METRICS:
        counts = {m: paired_counts(f, llm_col, sys_col) for m, f in [("June", june), ("November", nov)]}
        metric_data[title] = counts, metric_order(counts, show_systemone)

    for title, (counts, order) in metric_data.items():
        with st.container(border=True):
            st.subheader(title)
            st.caption(
                "Paired LLM / System One labels, counted per call."
                if show_systemone
                else "LLM labels, counted per call."
            )
            st.echarts_chart(
                metric_chart(order, counts, show_systemone),
                height=chart_height(len(order)),
                alt=f"{title}: calls per category, June vs November, LLM"
                + (" vs System One" if show_systemone else ""),
            )
            if title == "Presenting complaint":
                with st.expander("LLM data — June vs November", icon=":material/data_table:"):
                    df = pd.DataFrame(
                        {
                            "Category": order,
                            "June LLM": counts["June"]["LLM"].reindex(order, fill_value=0).tolist(),
                            "November LLM": counts["November"]["LLM"].reindex(order, fill_value=0).tolist(),
                        }
                    )
                    st.dataframe(df, alt=f"{title} LLM data, June vs November")

    with st.expander("Demand / Actual Appointment Analysis", icon=":material/data_table:"):
        counts, order = metric_data["Appropriate destination"]
        june_file = uploaded.get("June 2026")
        nov_file = uploaded.get("November 2026")
        if june_file is not None or nov_file is not None:
            df = build_destination_table(counts, order, june_file, nov_file)
        else:
            df = load_destination_table()
        appointment_table = df.rename(columns={
            "June LLM": "June Demand",
            "June True Apps": "June Actual Appointments",
            "Nov LLM": "Nov Demand",
            "Nov True Apps": "Nov Actual Appointments",
        })
        st.dataframe(appointment_table.style.map(highlight_negative), alt="Appropriate destination data, June vs November")
        chart_df = df.dropna(subset=["June True Apps", "June LLM"])
        if not chart_df.empty:
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "legend": {"top": 0, "left": "center", "type": "scroll"},
                    "grid": {"left": "18%", "right": "6%", "top": 56, "bottom": 40},
                    "xAxis": {"type": "value", "name": "Calls", "nameLocation": "middle", "nameGap": 30},
                    "yAxis": {"type": "category", "inverse": True, "data": chart_df["LLM Classification"].tolist()},
                    "series": [
                        {"name": "June LLM", "type": "bar", "data": chart_df["June LLM"].tolist()},
                        {"name": "June True Apps", "type": "bar", "data": chart_df["June True Apps"].tolist()},
                        {"name": "Nov LLM", "type": "bar", "data": chart_df["Nov LLM"].tolist()},
                        {"name": "Nov True Apps", "type": "bar", "data": chart_df["Nov True Apps"].tolist()},
                    ],
                },
                height=50 + 40 * len(chart_df),
                alt="Appropriate destination: June/November LLM vs True Appointments per category",
            )

    # --- Confidence ---
    with st.expander("Confidence", icon=":material/monitoring:"):
        bands = [f"{i / 10:.1f}–{(i + 1) / 10:.1f}" for i in range(10)]

        paired = june.loc[
            june["status"].eq("ok") & june["systemone_status"].eq("ok"),
            ["presenting_complaint", "confidence", "systemone_urgent_today_probability"],
        ].copy()
        for col in ["confidence", "systemone_urgent_today_probability"]:
            paired[col] = pd.to_numeric(paired[col], errors="coerce")
        paired = paired.loc[
            paired["presenting_complaint"].notna()
            & paired["confidence"].between(0, 1)
            & paired["systemone_urgent_today_probability"].between(0, 1)
        ]

        if paired.empty:
            st.warning("No calls have OK status from both classifiers; heatmap skipped.")
        else:
            st.markdown("**Share of calls within complaint (June, both classifiers OK)**")
            complaint_order = paired["presenting_complaint"].value_counts().index.tolist()
            panels = [("confidence", "LLM confidence", "Confidence")]
            if show_systemone:
                panels.append(("systemone_urgent_today_probability", "System One probability of urgency today", "Urgency probability"))
            cols = st.columns(len(panels))
            for col, (score_col, title, xlabel) in zip(cols, panels):
                with col:
                    band_edges = [i / 10 for i in range(11)]
                    heat = pd.cut(paired[score_col], bins=band_edges, labels=bands, include_lowest=True)
                    heat_counts = pd.crosstab(paired["presenting_complaint"], heat, normalize="index") * 100
                    heat_counts = heat_counts.reindex(index=complaint_order, columns=bands, fill_value=0)
                    data = [
                        [band, c, round(heat_counts.loc[c, band], 1)]
                        for c in complaint_order
                        for band in bands
                    ]
                    height = 50 + 18 * len(complaint_order)
                    st.echarts_chart(
                        {
                            "tooltip": {"position": "top", "formatter": "{@[1]} ({@[0]}): {@[2]}%"},
                            "grid": {"left": "28%", "right": "4%", "top": 40, "bottom": 70},
                            "xAxis": {"type": "category", "data": bands, "name": xlabel, "nameLocation": "middle", "nameGap": 30, "axisLabel": {"rotate": 45}},
                            "yAxis": {"type": "category", "data": complaint_order, "inverse": True},
                            "visualMap": {"min": 0, "max": 100, "orient": "horizontal", "left": "center", "bottom": 0, "text": ["100%", "0%"], "textStyle": {"fontSize": 11}},
                            "series": [
                                {
                                    "type": "heatmap",
                                    "data": data,
                                    "label": {"show": False},
                                    "emphasis": {"itemStyle": {"shadowBlur": 8, "shadowColor": "rgba(0,0,0,0.3)"}},
                                }
                            ],
                            "title": {"text": title, "left": "center", "textStyle": {"fontSize": 16}},
                        },
                        height=height,
                        alt=f"Heatmap: share of {title.lower()} within each presenting complaint, June OK calls",
                    )


def render_method():
    st.markdown("""
## Data preparation

- **Prepared by**: the Front-Door pipeline on the practice computer, from raw `.mp3` recordings of GP surgery telephone calls (a random week in June 2026 and November 2026).
- **Pre-processed**: `.mp3` → `.wav` at 16 kHz mono (librosa), DC offset removed, silence trimmed (`top_db=30`), peak-normalized to 0.95 and written as PCM_16 (`Pre-process Audio Files.ipynb`).
- **Transcribed**: OpenAI Whisper, `turbo` model, English, `task="transcribe"` (`Transcribe.ipynb`) — one `.txt` and `.json` per recording, plus `transcriptions.csv`.
- **Summarized and classified**: each transcript is summarized and classified by the LLM classifier (`classify_llm.py`, model `Inkling-2-Mini-4bit`, served on the same machine) into topic, presenting complaint (26 categories), clinical urgency, appropriate destination, sentiment, intent, confidence and review flag. The same transcripts are classified by System One (BioJev System One, via the local FastAPI endpoint) into the same 26 categories plus the Noul question **"Is this urgent for today?"** (`urgent_today_probability`, `urgent_today` at ≥ 0.5, `review_flag`). Outputs: `classification_results.csv` and `classification_results.jsonl` per batch.

## Interpreting the human review metrics

The scores measure agreement between the LLM and the reviewer on submitted transcripts from both months. Each transcript contributes one judgement for presenting complaint, clinical urgency, appropriate destination and intent. Submitting all four boxes ticked counts as agreement on all four fields. Editing a saved review replaces its earlier judgements.

**Accuracy** is the fraction of reviewed transcripts where the reviewer accepted the model’s label for a given field. An urgency accuracy of 0.90 means the reviewer agreed with 90% of the urgency labels. The field summary shows the same value for precision and recall because it pools counts across all labels (micro-averaging). With one predicted label and one reference label per call, each mistake contributes one false positive and one false negative.

The per-class table shows which labels account for those mistakes. For example, consider how the scores apply to the **prescription team** destination.

| Metric | How to read it |
| --- | --- |
| Precision | Of the calls the model assigned to the prescription team, what fraction belonged there? Divide correct assignments (TP) by all assignments to the team (TP + FP). Low precision means many calls assigned to the team belonged elsewhere. |
| Recall | Of the calls the reviewer assigned to the prescription team, what fraction did the model identify? Divide correct assignments (TP) by all calls that belonged to the team (TP + FN). Low recall means the model missed many of the team’s calls. |
| F1 | The harmonic mean of precision and recall. A high F1 requires both to be high. Use the individual scores to see whether incorrect assignments or missed calls lowered it. |

Read each score alongside its counts. For example, finding 4 of 5 calls and finding 80 of 100 both give 0.80 recall, but one additional missed call has a much larger effect on the smaller sample. A blank means the app could not calculate the score with its formula. F1 is also blank when precision and recall are both zero.

**The confusion matrix** shows call counts for the selected field. Rows are the reviewer’s labels and columns are the model’s predictions. Diagonal cells count agreements. To investigate missed prescription-team calls, read across the prescription-team row. Its off-diagonal cells show where the model assigned those calls instead.

### Using confidence to prioritise reviews

The ROC curve uses the field selected above the confusion matrix. For example, when you select Intent, a call counts as an error only if the reviewer marked its intent prediction incorrect. Every field uses the same overall call confidence score. The curve shows how many errors a low-confidence cutoff catches (true positive rate) and what fraction of accepted predictions it also flags (false positive rate).

| Selected field | What a higher AUC means on the reviewed calls |
| --- | --- |
| Presenting complaint | Lower-confidence calls tend to come first when the model misidentifies the reason for the call. |
| Clinical urgency | Lower confidence helps identify incorrect urgency ratings. This includes both underestimating and overestimating urgency. Use the confusion matrix to distinguish the two. |
| Appropriate destination | Lower confidence helps identify calls assigned to the wrong team or service. The confusion matrix shows which destinations were confused. |
| Intent | Lower confidence helps identify mistakes about what the caller was trying to do, such as confusing a request with a question. |

An AUC of 0.80 means that a corrected prediction for the selected field ranks ahead of an accepted one in 80% of pairs when prioritising lower-confidence calls, counting ties as half. The dashed diagonal represents chance ranking (AUC 0.50). Below 0.50, the corrected prediction more often has higher confidence. Check the counts above the chart when interpreting fields with few corrections.

## Critique of the implementation

- **Manual one-off notebooks**, not a reproducible pipeline: each stage is a notebook with hard-coded absolute input/output paths, model names and batch sizes; reruns are manual and unverified.
- **No checks between stages**: no tests, no CI, no reconciliation of counts (pre-processed vs transcribed vs classified) and no schema validation of the transcripts or outputs.
- **November System One is effectively unusable**: 1,707 of 1,708 November rows failed (`failed_ConnectError`) because the System One endpoint was not running — its columns are empty and the dashboard shows this honestly, but it is a real data-quality gap.
- **Model outputs are audit-grade, not policy-grade**: suggested destinations are model judgements that need staff review before they inform practice policy.
- **Data hygiene is only conventional**: recordings, transcripts and outputs stay on the practice computer or a locally attached drive and are kept out of git, but the notebooks themselves are tracked and contain machine-specific absolute paths.
""")


def main():
    st.set_page_config(page_title="Front-Door Demand Analysis", page_icon=":material/local_hospital:", layout="wide")

    st.title(":material/local_hospital: Front-Door Demand Analysis ")
    st.logo('images/latent.png', size='large')
    st.caption(
        "**Front-Door Surgery Demand Analysis** analyses recorded GP surgery telephone calls to help practices predict incoming demand and identify opportunities to signpost patients."
        " Transcription and model inference run on the practice computer. Recordings, transcripts and call-level results stay on that computer or a locally attached drive."
    )

    with st.sidebar:
        st.header(":material/settings: Settings")
        st.image('images/frontdoorlogo.png')
        show_systemone = st.toggle("Show System One data", value=False)
        st.divider()
        st.subheader("Appointment data")
        st.caption(
            "Upload the real surgery appointment data for June 2026 and November 2026. "
            "Preview only — analysis will be added later."
        )
        uploaded = {}
        for label in ["June 2026", "November 2026"]:
            file = st.file_uploader(label, type=["csv"], key=f"upload_{label}")
            if file is not None:
                df = pd.read_csv(file)
                uploaded[label] = df
                st.metric("Rows", f"{len(df):,}")
                st.dataframe(df, width="stretch", alt=f"{label} surgery appointment data")

        st.divider()
        reset_requested = st.button("Reset human review", icon=":material/delete:")

    if reset_requested:
        confirm_review_reset()
    if st.session_state.pop("review_reset_complete", False):
        st.toast("All human reviews deleted.")

    june = load_csv(str(JUNE_CSV))
    nov = load_csv(str(NOV_CSV))

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("June calls", f"{len(june):,}")
        c2.metric("November calls", f"{len(nov):,}")
        c3.metric("June classified OK", f"{(june['status'] == 'ok').sum():,}")
        c4.metric("November classified OK", f"{(nov['status'] == 'ok').sum():,}")

    tab_dashboard, tab_review, tab_appointments, tab_method = st.tabs(
        ["Dashboard", "Human Review", "True Appointments", "Method"], on_change="rerun"
    )

    with tab_dashboard:
        render_dashboard(show_systemone, june, nov, uploaded)

    with tab_review:
        render_human_review()

    with tab_appointments:
        if tab_appointments.open:
            render_true_appointments()

    with tab_method:
        render_method()
        st.image("images/latent.png", width=300)


if __name__ == "__main__":
    main()
