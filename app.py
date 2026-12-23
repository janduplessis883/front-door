"""Front-Door dashboard: classifier results and surgery appointment uploads."""

import csv
import hmac
from calendar import month_name
from io import StringIO
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
import seaborn as sns
import matplotlib.pyplot as plt
from adtk.data import validate_series
from adtk.detector import SeasonalAD
from adtk.visualization import plot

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

from front_door.appointment_weeks import FIELDS, WEEK_ID, read_columns, week_order

DATA_DIR = Path(__file__).resolve().with_name("data")
METRICS = [
    ("Presenting complaint", "presenting_complaint", "systemone_presenting_complaint"),
    ("Clinical urgency", "clinical_urgency", "systemone_clinical_urgency"),
    ("Appropriate destination", "appropriate_destination", "systemone_appropriate_destination"),
    ("Intent", "intent", "systemone_intent"),
]


def dashboard_sources(root, data_dir):
    sources = {week: path for week, path in (
        ("jun_26", data_dir / "jun_classification_results.csv"),
        ("nov_26", data_dir / "nov_classification_results.csv"),
        ("dec_26", data_dir / "dec_classification_results.csv"),
    ) if path.is_file()}
    for folder in root.glob("*"):
        week = folder.name
        if folder.is_dir() and WEEK_ID.fullmatch(week):
            candidates = [folder / "csv" / f"{week}_inkling_classifications.csv",
                          folder / "csv" / f"{week}.csv"]
            folder_source = next((p for p in candidates if p.is_file()), None)
            if folder_source:
                sources[week] = folder_source
    return dict(sorted(sources.items(), key=lambda item: week_order(item[0])))


def month_label(week):
    year, month = week_order(week)
    return f"{month_name[month]} {2000 + year}"


@st.cache_data(show_spinner=False)
def load_classifications(path, modified_ns):
    columns = ["status", "confidence", "systemone_status", "systemone_urgent_today_probability"]
    for _, llm, systemone in METRICS:
        columns.extend([llm, systemone])
    frame = pd.read_csv(path, usecols=lambda name: name in columns)
    if not {"status", *(llm for _, llm, _ in METRICS)}.issubset(frame.columns):
        return None
    return frame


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


def metric_counts(frame, llm, systemone, compare):
    if compare and systemone in frame:
        labels = frame[[llm, systemone]].replace(r"^\s*$", pd.NA, regex=True).dropna()
        return pd.DataFrame({"LLM": labels[llm].value_counts(),
                             "System One": labels[systemone].value_counts()}).fillna(0).astype(int)
    return frame[llm].replace(r"^\s*$", pd.NA, regex=True).value_counts().to_frame("LLM")


def metric_chart(order, counts_by_month):
    series = []
    for month, counts in counts_by_month.items():
        for col in counts:
            values = counts[col].reindex(order, fill_value=0)
            label = month if col == "LLM" else f"{month} — {col}"
            series.append({"name": label, "type": "bar",
                           "data": [None if pd.isna(v) else int(v) for v in values]})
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


def appointment_columns():
    sheet = review_spreadsheet().worksheet("true_appointments")
    offset, columns = read_columns(sheet.get_all_values())
    return sheet, offset, columns


@st.cache_data(ttl=60, show_spinner=False)
def dashboard_appointment_counts():
    try:
        return appointment_columns()[2], "True Appointments worksheet"
    except Exception:
        snapshot = DATA_DIR / "true_apppointments.csv"
        if snapshot.is_file():
            with snapshot.open(encoding="utf-8-sig", newline="") as source:
                return read_columns(list(csv.reader(source)))[1], "local True Appointments snapshot (worksheet unavailable)"
        return {}, "True Appointments unavailable"


def save_appointments(week, counts, previous):
    with review_write_lock():
        sheet, offset, columns = appointment_columns()
        if columns.get(week) != previous:
            raise ValueError("This week changed in the sheet. Reload it before saving.")
        weeks = list(columns)
        column = offset + (weeks.index(week) if week in columns else len(weeks)) + 1
        if column > sheet.col_count:
            sheet.add_cols(column - sheet.col_count)
        sheet.update(gspread.utils.rowcol_to_a1(1, column), [[week], *[[n] for n in counts]])
        dashboard_appointment_counts.clear()


def submit_appointment_form(week, previous, keys):
    counts = [st.session_state[key] for key in keys]
    if None in counts:
        st.session_state["appointment_error"] = "Fill in all six counts."
        return
    try:
        save_appointments(week, counts, previous)
    except Exception as exc:
        st.session_state["appointment_error"] = str(exc) if isinstance(exc, ValueError) else sheet_error(exc)
        return
    st.session_state["appointment_saved"] = week


def render_true_appointments():
    try:
        _, _, columns = appointment_columns()
    except Exception as exc:
        st.error(str(exc) if isinstance(exc, ValueError) else sheet_error(exc))
        return
    if error := st.session_state.pop("appointment_error", None):
        st.error(error)
    if saved := st.session_state.pop("appointment_saved", None):
        st.success(f"Saved {saved} to true_appointments.")
        st.session_state["appointment_selection"] = saved

    new = "Create a week"
    choice = st.selectbox("Appointment week", [*sorted(columns, key=week_order), new],
                          key="appointment_selection")
    week = choice
    if choice == new:
        week = st.text_input("New week identifier", placeholder="jan_27").strip().lower()
        if not WEEK_ID.fullmatch(week):
            st.caption("Enter a three-letter month and two-digit year, for example jan_27.")
            return
        if week in columns:
            st.info("Select this existing week above to edit its counts.")
            return

    original = columns.get(week)
    values = original or [None] * len(FIELDS)
    upload = st.file_uploader("Import counts for this week (optional CSV)", type="csv", key=f"csv_{week}",
                              help="Use month headers such as jun_26 followed by the six count rows.")
    if upload:
        try:
            _, imported = read_columns(list(csv.reader(StringIO(upload.getvalue().decode("utf-8-sig")))))
            values = imported[week]
        except (ValueError, KeyError) as exc:
            st.error(f"CSV must include {week} in the appointment sheet layout. {exc}")
            return

    # Include the source snapshot so external edits and replacement uploads refresh the form.
    form_key = f"appointments_{week}_{original}_{values}"
    keys = [f"{form_key}_{field}" for field in FIELDS]
    with st.form(form_key):
        for field, value, key in zip(FIELDS, values, keys):
            st.number_input(field, min_value=0, step=1, value=value, key=key)
        st.form_submit_button("Save week", on_click=submit_appointment_form,
                              args=(week, original, keys))


TRIAGE_TITLE = "Accurex Patient Triage"
TRIAGE_TEAMS = ("GP", "Pharmacist", "Nurse", "Admin")
TRIAGE_HEADER = ["Week", *TRIAGE_TEAMS]


def triage_records():
    book = review_spreadsheet()
    try:
        sheet = book.worksheet(TRIAGE_TITLE)
    except gspread.WorksheetNotFound:
        sheet = book.add_worksheet(title=TRIAGE_TITLE, rows=100, cols=len(TRIAGE_HEADER))
    rows = sheet.get_all_values()
    if not rows:
        sheet.update("A1:E1", [TRIAGE_HEADER])
        rows = [TRIAGE_HEADER]
    if rows[0] != TRIAGE_HEADER:
        raise ValueError("Expected worksheet columns Week, GP, Pharmacist, Nurse and Admin.")
    records = {}
    for number, row in enumerate(rows[1:], start=2):
        if not any(row):
            continue
        week = row[0].strip().lower()
        if not WEEK_ID.fullmatch(week) or week in records or len(row) > len(TRIAGE_HEADER):
            raise ValueError(f"Check the week identifier and columns in worksheet row {number}.")
        counts = []
        for cell in (row[1:] + [""] * len(TRIAGE_TEAMS))[:len(TRIAGE_TEAMS)]:
            if cell and not cell.isdecimal():
                raise ValueError(f"Expected a whole-number count in worksheet row {number}.")
            counts.append(int(cell) if cell else None)
        records[week] = (number, counts)
    return sheet, records


def save_triage_counts(week, previous, keys):
    counts = [st.session_state[key] for key in keys]
    try:
        if any(value is None or value < 0 for value in counts):
            raise ValueError("Enter all four weekly counts. Use zero if a team received no requests.")
        with review_write_lock():
            sheet, records = triage_records()
            current = records.get(week)
            if (current[1] if current else None) != previous:
                raise ValueError("This week changed in the worksheet. Review its latest counts before saving.")
            if current:
                sheet.update(f"B{current[0]}:E{current[0]}", [counts])
            else:
                sheet.append_row([week, *counts], table_range="A1:E1")
        st.session_state["triage_saved"] = week
    except Exception as exc:
        st.session_state["triage_error"] = str(exc) if isinstance(exc, ValueError) else sheet_error(exc)


def render_triage():
    st.subheader(TRIAGE_TITLE)
    st.caption("Enter the number of online appointment requests routed to each team during the sampled week.")
    try:
        with review_write_lock():
            _, records = triage_records()
    except Exception as exc:
        st.error(str(exc) if isinstance(exc, ValueError) else sheet_error(exc))
        return
    if error := st.session_state.pop("triage_error", None):
        st.error(error)
    if saved := st.session_state.pop("triage_saved", None):
        st.session_state["triage_week"] = saved
        st.success(f"Saved the weekly triage counts for {saved}.")
    weeks = set(records) | set(dashboard_sources(DATA_DIR.parent.parent / "front-door-data", DATA_DIR))
    week = st.selectbox("Sampled week", sorted(weeks, key=week_order), accept_new_options=True,
                        placeholder="Select or enter a week, for example dec_26", key="triage_week")
    week = (week or "").strip().lower()
    if not WEEK_ID.fullmatch(week):
        if week:
            st.error("Use a three-letter month and two-digit year, for example dec_26.")
        return
    previous = records[week][1] if week in records else None
    form_key = f"triage_{week}_{previous}"
    keys = [f"{form_key}_{team}" for team in TRIAGE_TEAMS]
    with st.form(form_key):
        for team, key, value in zip(TRIAGE_TEAMS, keys, previous or [None] * len(TRIAGE_TEAMS)):
            st.number_input(team, min_value=0, step=1, value=value, key=key)
        st.form_submit_button("Save weekly counts", on_click=save_triage_counts, args=(week, previous, keys))


def render_week_llm(folder):
    from front_door import december_llm

    processing = december_llm.running(folder)

    @st.fragment(run_every="2s" if processing else None)
    def show_llm():
        if december_llm.running(folder) != processing:
            st.rerun()
        files = december_llm.inputs(folder)
        states = december_llm.snapshot(folder)
        st.markdown("#### 3. Classify transcripts with LLM")
        rows = []
        for file in files:
            state = states.get(file.name, "Waiting")
            if not processing and state in ("Queued", "Processing"):
                state = "Interrupted"
            steps = 1 if state == "Processing" else 0 if state in ("Waiting", "Queued", "Interrupted") else 2
            rows.append({"Transcript": file.name, "Status": state, "Steps": steps})
        finished = sum(row["Steps"] == 2 for row in rows)
        st.progress(finished / len(rows) if rows else 0.0,
                    text=f"{finished} of {len(rows)} transcripts processed")
        if rows:
            st.dataframe(rows, hide_index=True, alt="Inkling progress for each transcript",
                         column_config={"Steps": st.column_config.ProgressColumn(
                             "Progress", min_value=0, max_value=2, format="%d / 2")})
        if st.button("Classify with LLM (Inkling)", disabled=processing or not files):
            december_llm.start(folder)
            st.rerun()
        if not processing and december_llm.output_csv(folder).is_file():
            st.caption(f"Classification CSV · {december_llm.output_csv(folder)}")
        if not processing and any(row["Status"] not in december_llm.FINISHED | {"Waiting"} for row in rows):
            st.warning("Some transcripts need another attempt. Check the local Inkling server and run the stage again.")

    show_llm()


def render_pipeline():
    from front_door import local_pipeline

    loopback = ("localhost", "127.0.0.1", "::1")
    local = (st.get_option("server.address") in loopback
             or (urlsplit(st.context.url or "").hostname in loopback and st.context.ip_address is None))
    root = DATA_DIR.parent.parent / "front-door-data"
    title = st.text_input("Week title", placeholder="jan_27",
                          help="Use a three-letter month and two-digit year.", key="pipeline_title")
    week = title.strip().lower()
    folder = local_pipeline.batch_folder(root, week) if WEEK_ID.fullmatch(week) else None
    if title and folder is None:
        st.error("Enter a week title such as jan_27.")
    if not local:
        st.info("Open the dashboard on the practice computer at localhost to create folders and process recordings.")
    opened = st.session_state.get("pipeline_open_week")
    source = None
    if folder:
        default_source = folder / "audio"
        if local and not default_source.exists() and (folder / "recordings").is_dir():
            default_source = folder / "recordings"
        with st.form(f"pipeline_setup_{week}"):
            source_text = st.text_input("Recordings folder for this week", value=str(default_source),
                                        help="Use the proposed audio folder or enter a folder containing the original recordings.")
            st.caption(f"Week folder · {folder}")
            create = st.form_submit_button("Create or open week folders", disabled=not local)
        if create:
            try:
                source = Path(source_text.strip()).expanduser()
                if not source_text.strip() or (source != folder / "audio" and not source.is_dir()):
                    raise ValueError("Enter an existing recordings folder or use the proposed audio folder.")
                local_pipeline.create_week(root, week)
                opened = (week, str(source))
                st.session_state["pipeline_open_week"] = opened
            except (OSError, ValueError) as exc:
                opened = None
                st.session_state.pop("pipeline_open_week", None)
                st.error(str(exc))
    active = bool(local and folder and opened and opened[0] == week)
    state = "Waiting for week setup"
    selected = []
    cleanup_needed = False
    preview = []
    try:
        if active:
            source = Path(opened[1])
            state = local_pipeline.status(folder)
            st.caption("Week folders · audio/ · normalized_audio/ · transcriptions/ · csv/")
            if state not in ("Running", "Complete"):
                audio = folder / "audio"
                if st.button("Delete files with a capital O and all WAV files", key=f"delete_o_and_wav_{week}",
                             help=f"Permanently deletes files directly in {audio} with an uppercase O in the name, "
                                  "then deletes all remaining .wav and .wave files, including those marked I."):
                    removed, remaining = local_pipeline.delete_outgoing_and_wave_files(folder)
                    st.success(f"Files deleted: {removed}. Files remaining in this week’s audio folder: {remaining}.")
                files = local_pipeline.eligible_recordings(source) if source.is_dir() else []
                small = sum(p.stat().st_size < local_pipeline.MIN_AUDIO_BYTES
                            for p in local_pipeline.recordings_in(audio))
                cleanup_needed = small > 0
                st.caption(f"{len(files)} eligible recordings. Starting the pipeline deletes {small} "
                           "recordings smaller than 70,000 bytes from this week’s audio folder.")
                if files:
                    count = st.number_input("Number of recordings", min_value=1, max_value=len(files),
                                            value=len(files), help="Takes the first files in filename order.")
                    selected = files[:count]
                    preview = [dict(name=p.name, prepare="Waiting", transcribe="Waiting") for p in selected]
                else:
                    st.info(f"Add recordings to {source}, then refresh the file count.")
                    st.button("Refresh file count")
        if st.button("Start pipeline", type="primary", disabled=not (selected or cleanup_needed)):
            message = local_pipeline.start(folder, source, selected)
            if message:
                st.session_state["audio_cleanup_message"] = message
            st.rerun()

        if message := st.session_state.pop("audio_cleanup_message", None):
            st.success(message)

        @st.fragment(run_every="2s" if state == "Running" else None)
        def show_progress():
            current = local_pipeline.status(folder) if active else state
            if current != state:
                st.rerun()
            rows = (local_pipeline.read_progress(folder) if active else []) or preview
            st.write(f"Status · {current}")
            for stage, heading, milestones in (
                ("prepare", "1. Preprocess audio", {"Decoded": 1, "Normalized": 2, "Done": 3}),
                ("transcribe", "2. Transcribe audio", {"Saving": 99, "Done": 100}),
            ):
                st.markdown(f"#### {heading}")
                finished = sum(row[stage] in ("Done", "Failed", "Skipped") for row in rows)
                st.progress(finished / len(rows) if rows else float(current == "Complete"),
                            text=f"{finished} of {len(rows)} recordings processed" if rows else current)
                if rows:
                    table = []
                    for row in rows:
                        value = row[stage]
                        table.append({
                            "Recording": row["name"],
                            "Status": "Transcribing" if isinstance(value, int) else value,
                            "Progress": value if isinstance(value, int) else milestones.get(value, 0),
                        })
                    limit = milestones["Done"]
                    st.dataframe(table, hide_index=True, alt=f"{heading} progress for each recording",
                                 column_config={"Progress": st.column_config.ProgressColumn(
                                     "Progress", min_value=0, max_value=limit,
                                     format="%d%%" if stage == "transcribe" else f"%d / {limit}")})
            if current == "Stopped or failed":
                st.error(f"Run stopped. See {folder / 'pipeline.log'} for details before retrying.")
            if current == "Complete":
                st.caption(f"Results CSV · {local_pipeline.output_csv(folder)}")

        show_progress()
        if local and folder and folder.is_dir():
            render_week_llm(folder)
    except (OSError, ValueError) as exc:
        st.error(str(exc))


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


def render_dashboard(show_systemone):
    sources = dashboard_sources(DATA_DIR.parent.parent / "front-door-data", DATA_DIR)
    st.markdown("**Each month represents one sampled week.** Call counts and appointment figures cover that week only.")
    weeks = st.multiselect("Months to compare", options=list(sources), default=list(sources),
                           format_func=month_label, key="dashboard_months")
    if not weeks:
        st.info("Select one or more months to see their results." if sources else "No sampled months found.")
        return

    months = {}
    actuals = {}
    for week in sorted(weeks, key=week_order):
        name = month_label(week)
        path = sources[week]
        try:
            frame = load_classifications(path, path.stat().st_mtime_ns) if path else None
        except (OSError, ValueError) as exc:
            st.warning(f"Could not load {name} classifications: {exc}")
            continue
        if frame is None or frame.empty:
            st.info(f"{name} has no classification results yet.")
            continue
        months[name] = frame
        upload = st.sidebar.file_uploader(f"{name} appointment rota", type="csv", key=f"upload_{week}")
        if upload:
            try:
                rota = pd.read_csv(upload, usecols=["Rota type"])
                actuals[name] = rota_counts(rota)
            except ValueError:
                st.sidebar.error(f"The {name} rota needs a Rota type column.")
        elif week in ("jun_26", "nov_26"):
            filename = "true_apps_june_26.csv" if week == "jun_26" else "true_apps_nov_26.csv"
            if (DATA_DIR / filename).is_file():
                actuals[name] = rota_counts(pd.read_csv(DATA_DIR / filename, usecols=["Rota type"]))
    if not months:
        return
    with st.container(horizontal=True):
        for name, frame in months.items():
            st.metric(f"{name} calls", f"{len(frame):,}", help=f"{frame.status.eq('ok').sum():,} classified OK")
    st.caption("Classified OK · " + " · ".join(f"{name}: {f.status.eq('ok').sum():,}" for name, f in months.items()))

    for title, llm, systemone in METRICS:
        counts = {m: metric_counts(f, llm, systemone, show_systemone) for m, f in months.items()}
        totals = pd.concat(counts.values()).groupby(level=0).sum()
        order = totals.sort_values("LLM", ascending=False).index.tolist()
        with st.container(border=True):
            st.subheader(title)
            st.caption("Paired labels where System One is available. Other months show LLM labels."
                       if show_systemone else "LLM labels, counted per call.")
            minimum_height = {"Clinical urgency": 280, "Intent": 360}.get(title, 0)
            height = max(chart_height(len(order)), minimum_height)
            st.echarts_chart(metric_chart(order, counts), height=height,
                             alt=f"{title} for {', '.join(months)}")
            if title == "Presenting complaint":
                with st.expander("LLM counts by month"):
                    st.dataframe(pd.DataFrame({m: c.LLM.reindex(order, fill_value=0) for m, c in counts.items()}),
                                 alt="Presenting complaint counts by selected month")
    with st.container(border=True):
        st.subheader("Demand / Actual Appointment Analysis")
        mapping = load_mapping()
        tables = {}
        for name, frame in months.items():
            demand = frame["appropriate_destination"].map(mapping).replace("", pd.NA).value_counts()
            tables[name] = demand.to_frame("Demand")
        classes = sorted({v for v in mapping.values() if v})
        for name, table in tables.items():
            tables[name] = table.reindex(classes, fill_value=0)
            if name in actuals:
                tables[name]["Actual appointments"] = [actuals[name].get(c, 0) for c in classes]
        if classes:
            booked, source_label = dashboard_appointment_counts()
            st.caption(f"Demand is grouped by the call’s clinical urgency and suggested appointment class. "
                       f"Actuals use GP routine and GP acute appointments used from the {source_label}. "
                       "Other appointment classes have no recorded urgency breakdown.")
            for urgency, field in (("routine", "GP routine used"), ("urgent same day", "GP acute used")):
                by_month = {}
                for week in weeks:
                    name = month_label(week)
                    if name not in months:
                        continue
                    frame = months[name]
                    destinations = frame.loc[frame["clinical_urgency"].eq(urgency), "appropriate_destination"]
                    demand = destinations.map(mapping).value_counts().reindex(classes, fill_value=0)
                    table = demand.to_frame("Demand")
                    if week in booked and booked[week][FIELDS.index(field)] is not None:
                        table["Actual"] = pd.Series(
                            {"GP": booked[week][FIELDS.index(field)]}, dtype="Int64"
                        )
                    by_month[name] = table
                title = urgency.capitalize()
                st.markdown(f"#### {title}")
                chart = metric_chart(classes, by_month)
                chart["xAxis"]["name"] = "Calls / appointments"
                st.echarts_chart(chart, height=max(300, 65 * len(classes)), key=f"demand_{urgency}",
                                 alt=f"{title} demand by appointment class and recorded GP appointments used")
            st.markdown("#### All urgencies combined")
            for table in tables.values():
                if "Actual appointments" not in table:
                    table["Actual appointments"] = pd.Series(pd.NA, index=table.index, dtype="Int64")
                table["Diff"] = table["Demand"] - table["Actual appointments"]
            st.dataframe(pd.concat(tables, axis=1).rename_axis("Appointment class"),
                         alt="Demand and available actual appointments for the selected months")
        missing = [m for m in months if m not in actuals]
        if missing:
            st.caption("Appointment rota unavailable for " + ", ".join(missing) + ".")

    with st.expander("Confidence", icon=":material/monitoring:"):
        bands = [f"{i / 10:.1f}–{(i + 1) / 10:.1f}" for i in range(10)]
        panels = [("confidence", "LLM confidence", "Confidence")]
        if show_systemone:
            panels.append(("systemone_urgent_today_probability", "System One probability of urgency today", "Urgency probability"))
        for score_col, title, xlabel in panels:
            samples = {}
            for name, frame in months.items():
                status_col = "status" if score_col == "confidence" else "systemone_status"
                if score_col in frame and status_col in frame:
                    subset = frame.loc[frame[status_col].eq("ok"), ["presenting_complaint", score_col]].dropna().copy()
                    subset[score_col] = pd.to_numeric(subset[score_col], errors="coerce")
                    subset = subset.loc[subset[score_col].between(0, 1)]
                    if not subset.empty:
                        samples[name] = subset
            if not samples:
                st.caption(f"No valid {title.lower()} scores for the selected months.")
                continue
            paired = pd.concat(samples.values())
            st.caption(f"{title} · {', '.join(samples)} · share of calls within each complaint")
            complaint_order = paired["presenting_complaint"].value_counts().index.tolist()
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
                alt=f"Heatmap: share of {title.lower()} within each presenting complaint, selected months",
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

def render_call_log():
    st.markdown("Call Log")
    month = st.selectbox("Month", ["jun_dec26", "nov26", "dec26"], key="call_log_month")

    call3 = pd.read_csv(f"data/cl_{month}.csv")
    call3['start_time'] = call3['Call Start Date'] + ' ' + call3['Call Start Time']
    call3['end_time'] = call3['Call End Date'] + ' ' + call3['Call End Time']
    call3['start_time'] = pd. to_datetime(call3['start_time'], yearfirst=True)
    call3['end_time'] = pd. to_datetime(call3['end_time'], yearfirst=True)
    call3['year'] = call3['start_time'].dt.year
    call3['day_of_year'] = call3['start_time'].dt.dayofyear
    call3['hour'] = call3['start_time'].dt.hour
    call3.sort_values(by='start_time', inplace=True, ascending=True)
    call3 = call3[call3['Call Type'] == 'Inbound']
    call3 = call3[call3['Queue'] != 'undefined']

    hourly = call3.resample("h", on="start_time").agg(
        call_count=("Call Length (s)", "size"),
        mean_call_length=("Call Length (s)", "mean"),
        mean_queue_time=("Call Queue Time (s)", "mean"),
        mean_talk_time=("Call Talk Time (s)", "mean"),
        zero_talk_count=("Call Talk Time (s)", lambda x: (x == 0).sum()),
    ).round(2).reset_index('start_time')

    daily = call3.resample("D", on="start_time").agg(
        call_count=("Call Length (s)", "size"),
        mean_call_length=("Call Length (s)", "mean"),
        mean_queue_time=("Call Queue Time (s)", "mean"),
        mean_talk_time=("Call Talk Time (s)", "mean"),
        zero_talk_count=("Call Talk Time (s)", lambda x: (x == 0).sum()),
    ).round(2).reset_index('start_time')

    fig, axes = plt.subplots(2, 1, figsize=(18, 6), sharex=True)
    plot_data = hourly.copy()
    # Top plot — Call volume
    sns.lineplot(data=plot_data, x="start_time", y="call_count",
                label="Call Count", ax=axes[0])
    sns.lineplot(data=plot_data, x="start_time", y="zero_talk_count",
                label="Dropped Calls", ax=axes[0])

    axes[0].set_title("Hourly Call Volume")
    axes[0].set_ylabel("Number of Calls")
    axes[0].set_xlabel("")


    # Bottom plot — Average call times
    for column, label, color in [
    # ("mean_call_length", "Call Length"),
        ("mean_queue_time", "Queue Time", "#cb3f4e"),
        ("mean_talk_time", "Talk Time", "#749857"),
    ]:
        sns.lineplot(data=plot_data, x="start_time", y=column,
                    label=label, color=color, ax=axes[1])

    axes[1].set_title("Hourly Average Call Times")
    axes[1].set_ylabel("Seconds")
    axes[1].set_xlabel("Time")


    # Styling
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.3)
        ax.legend()
        ax.set_facecolor("#fbfbfd")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    st.pyplot(fig)
    st.divider()
    fig, axes = plt.subplots(2, 1, figsize=(18, 6), sharex=True)
    plot_data2 = daily.copy()
    # Top plot — Call volume
    sns.lineplot(data=plot_data2, x="start_time", y="call_count",
                label="Call Count", ax=axes[0])
    sns.lineplot(data=plot_data2, x="start_time", y="zero_talk_count",
                label="Dropped Calls", ax=axes[0])

    axes[0].set_title("Daily Call Volume")
    axes[0].set_ylabel("Number of Calls")
    axes[0].set_xlabel("")

    # Bottom plot — Average call times
    for column, label, color in [
    # ("mean_call_length", "Call Length"),
        ("mean_queue_time", "Queue Time", "#cb3f4e"),
        ("mean_talk_time", "Talk Time", "#749857"),
    ]:
        sns.lineplot(data=plot_data2, x="start_time", y=column,
                    label=label, color=color, ax=axes[1])

    axes[1].set_title("Daily Average Call Times")
    axes[1].set_ylabel("Seconds")
    axes[1].set_xlabel("Time")

    # Styling
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.3)
        ax.legend()
        ax.set_facecolor("#fbfbfd")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    st.pyplot(fig)
    st.divider()


    hrly = hourly.fillna(0)
    hrly["start_time"] = pd.to_datetime(hrly["start_time"])
    hrly = hrly.set_index("start_time").sort_index()
    series = validate_series(
        hrly["zero_talk_count"]
        .sort_index()
        .asfreq("h")
        .fillna(0.0)
    )
    detector = SeasonalAD(
        freq=168,  # Weekly cycle: 24 hours × 7 days
        c=7.0,
        side="both",
    )
    series = series.astype("float64")
    anomalies = detector.fit_detect(series)

    detected = series[anomalies.fillna(False).astype(bool)]

    fig, ax = plt.subplots(figsize=(16, 4))

    sns.lineplot(
        x=series.index,
        y=series.values,
        color="#397a86",
        label="Call volume",
        ax=ax,
    )

    ax.scatter(
        detected.index,
        detected.values,
        color="#cb3f4e",
        s=40,
        zorder=5,
        label="Anomalies",
    )

    ax.set_title("Hourly Call Volume — Anomaly Detection")
    ax.set_xlabel("Time")
    ax.set_ylabel("Number of calls")
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.3)

    sns.despine(ax=ax)
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)

def require_pin():
    try:
        pin = st.secrets.get("PIN")
    except FileNotFoundError:
        pin = None
    if type(pin) not in (str, int) or not str(pin).strip():
        st.error("Access is unavailable. Please contact the administrator.")
        st.stop()

    if st.session_state.get("pin_verified"):
        return

    _, middle, _ = st.columns(3)
    middle.header(":shimmer[Front-Door Project]")
    with middle.form("access", clear_on_submit=True):
        entered = st.text_input("Access PIN", type="password")
        if st.form_submit_button("Unlock", type="primary"):
            if hmac.compare_digest(entered.encode(), str(pin).encode()):
                st.session_state.pin_verified = True
                st.rerun()
            st.error("Incorrect PIN. Please try again.")
    st.stop()


def main():
    st.set_page_config(page_title="Front-Door Demand Analysis", page_icon=":material/local_hospital:", layout="wide")
    require_pin()

    st.title(":orange[:material/phone_callback:] Front-Door Demand Analysis")
    st.logo(':material/phone_callback:', size='large')
    st.caption(
        "**Front-Door Surgery Demand Analysis** analyses recorded GP surgery telephone calls to help practices predict incoming demand and identify opportunities to signpost patients."
        " Transcription and model inference run on the practice computer. Recordings, transcripts and call-level results stay on that computer or a locally attached drive."
    )

    with st.sidebar:
        st.header(":material/settings: Settings")
        st.image('images/frontdoorlogo.png')
        show_systemone = st.toggle("Show System One data", value=False)
        st.divider()
        reset_requested = st.button("Reset human review", icon=":material/delete:")

    if reset_requested:
        confirm_review_reset()
    if st.session_state.pop("review_reset_complete", False):
        st.toast("All human reviews deleted.")

    tab_dashboard, tab_call_log, tab_review, tab_appointments, tab_triage, tab_pipeline, tab_method = st.tabs(
        ["Dashboard", "Call Log Dashboard", "Human Review", "True Appointments", TRIAGE_TITLE, "Pipeline", "Method"], on_change="rerun"
    )

    with tab_pipeline:
        if tab_pipeline.open:
            render_pipeline()

    with tab_dashboard:
        if tab_dashboard.open:
            render_dashboard(show_systemone)

    with tab_call_log:
        if tab_call_log.open:
            render_call_log()

    with tab_review:
        if tab_review.open:
            render_human_review()

    with tab_appointments:
        if tab_appointments.open:
            render_true_appointments()

    with tab_triage:
        if tab_triage.open:
            render_triage()

    with tab_method:
        render_method()



if __name__ == "__main__":
    main()
