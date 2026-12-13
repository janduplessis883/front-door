"""Front-Door dashboard: classifier results and surgery appointment uploads."""

from pathlib import Path

import pandas as pd
import streamlit as st

BASE = Path("/Users/janduplessis/code/janduplessis883/front-door-data")
JUNE_CSV = BASE / "june-csv" / "classification_results.csv"
NOV_CSV = BASE / "nov-csv" / "classification_results.csv"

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


def main():
    st.set_page_config(page_title="Front-Door", page_icon=":material/local_hospital:", layout="wide")

    st.title(":material/local_hospital: Front-Door")
    st.caption(
        "Classifier results for June and November 2026 GP surgery calls, "
        "compared across the LLM classifier and System One (BioJev System One)."
    )

    with st.sidebar:
        st.header(":material/settings: Settings")
        st.image('images/logo.png')
        show_systemone = st.toggle("Show System One data", value=False)
        st.divider()
        st.subheader("Appointment data")
        st.caption(
            "Upload the real surgery appointment data for June 2026 and November 2026. "
            "Preview only — analysis will be added later."
        )
        for label in ["June 2026", "November 2026"]:
            file = st.file_uploader(label, type=["csv"], key=f"upload_{label}")
            if file is not None:
                df = pd.read_csv(file)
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
        render_dashboard(show_systemone, june, nov)

    with tab_method:
        render_method()


def render_dashboard(show_systemone: bool, june: pd.DataFrame, nov: pd.DataFrame):
    # --- Classifier comparisons ---
    metric_data = []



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


def main():
    st.set_page_config(page_title="Front-Door", page_icon=":material/local_hospital:", layout="wide")

    st.title(":material/local_hospital: Front-Door")
    st.caption(
        "Classifier results for June and November 2026 GP surgery calls, "
        "compared across the LLM classifier and System One (BioJev System One)."
    )

    with st.sidebar:
        st.header(":material/settings: Settings")
        st.image('images/logo.png')
        show_systemone = st.toggle("Show System One data", value=False)
        st.divider()
        st.subheader("Appointment data")
        st.caption(
            "Upload the real surgery appointment data for June 2026 and November 2026. "
            "Preview only — analysis will be added later."
        )
        for label in ["June 2026", "November 2026"]:
            file = st.file_uploader(label, type=["csv"], key=f"upload_{label}")
            if file is not None:
                df = pd.read_csv(file)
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
        render_dashboard(show_systemone, june, nov)

    with tab_method:
        render_method()


def render_dashboard(show_systemone: bool, june: pd.DataFrame, nov: pd.DataFrame):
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
                            df = load_destination_table()
                        else:
                            df = pd.DataFrame(
                                {
                                    "Category": order,
                                    "June LLM": counts["June"]["LLM"].reindex(order, fill_value=0).tolist(),
                                    "November LLM": counts["November"]["LLM"].reindex(order, fill_value=0).tolist(),
                                }
                            )
                        st.dataframe(df, alt=f"{title} LLM data, June vs November")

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


if __name__ == "__main__":
    main()
