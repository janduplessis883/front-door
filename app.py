"""Front-Door dashboard: classifier results and surgery appointment uploads."""

from pathlib import Path

import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).with_name("data")
JUNE_CSV = DATA_DIR / "jun_classification_results.csv"
NOV_CSV = DATA_DIR / "nov_classification_results.csv"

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
        j_true = int(june_rota[cls]) if june_file is not None else None
        n_true = int(nov_rota[cls]) if nov_file is not None else None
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


def render_dashboard(show_systemone: bool, june: pd.DataFrame, nov: pd.DataFrame, uploaded: dict):
    # --- Classifier comparisons ---
    metric_data = []
    for title, llm_col, sys_col in METRICS:
        counts = {m: paired_counts(f, llm_col, sys_col) for m, f in [("June", june), ("November", nov)]}
        metric_data.append((title, counts, metric_order(counts, show_systemone)))

    for title, counts, order in metric_data:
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
            if title in {"Presenting complaint", "Appropriate destination"}:
                with st.expander("LLM data — June vs November", icon=":material/data_table:"):
                    if title == "Appropriate destination":
                        june_file = uploaded.get("June 2026")
                        nov_file = uploaded.get("November 2026")
                        if june_file is not None or nov_file is not None:
                            df = build_destination_table(counts, order, june_file, nov_file)
                        else:
                            df = load_destination_table()
                    else:
                        df = pd.DataFrame(
                            {
                                "Category": order,
                                "June LLM": counts["June"]["LLM"].reindex(order, fill_value=0).tolist(),
                                "November LLM": counts["November"]["LLM"].reindex(order, fill_value=0).tolist(),
                            }
                        )
                    if title == "Appropriate destination":
                        st.dataframe(df.style.map(highlight_negative), alt="Appropriate destination data, June vs November")
                    else:
                        st.dataframe(df, alt=f"{title} LLM data, June vs November")
                    if title == "Appropriate destination":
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

## Critique of the implementation

- **Manual one-off notebooks**, not a reproducible pipeline: each stage is a notebook with hard-coded absolute input/output paths, model names and batch sizes; reruns are manual and unverified.
- **No checks between stages**: no tests, no CI, no reconciliation of counts (pre-processed vs transcribed vs classified) and no schema validation of the transcripts or outputs.
- **November System One is effectively unusable**: 1,707 of 1,708 November rows failed (`failed_ConnectError`) because the System One endpoint was not running — its columns are empty and the dashboard shows this honestly, but it is a real data-quality gap.
- **Model outputs are audit-grade, not policy-grade**: suggested destinations are model judgements that need staff review before they inform practice policy.
- **Data hygiene is only conventional**: recordings, transcripts and outputs stay on the practice computer or a locally attached drive and are kept out of git, but the notebooks themselves are tracked and contain machine-specific absolute paths.
""")


def main():
    st.set_page_config(page_title="Front-Door", page_icon=":material/local_hospital:", layout="wide")

    st.title(":material/local_hospital: Front-Door")
    st.caption(
        "Classifier results for June and November 2026 GP surgery calls, "
        "compared across the LLM classifier and System One (BioJev System One)."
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

    june = load_csv(str(JUNE_CSV))
    nov = load_csv(str(NOV_CSV))

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("June calls", f"{len(june):,}")
        c2.metric("November calls", f"{len(nov):,}")
        c3.metric("June classified OK", f"{(june['status'] == 'ok').sum():,}")
        c4.metric("November classified OK", f"{(nov['status'] == 'ok').sum():,}")

    tab_dashboard, tab_method = st.tabs(["Dashboard", "Method"])

    with tab_dashboard:
        render_dashboard(show_systemone, june, nov, uploaded)

    with tab_method:
        render_method()


if __name__ == "__main__":
    main()
