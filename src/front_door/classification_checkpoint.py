"""Persistence shared by the transcript classifiers."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


def csv_safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


CSV_NAME = "classification_results.csv"
JSONL_NAME = "classification_results.jsonl"


def load_results(folder):
    # JSONL preserves literal IDs even when the spreadsheet-safe CSV escapes them.
    records = []
    jsonl_path = folder / JSONL_NAME
    if jsonl_path.exists():
        with jsonl_path.open(encoding="utf-8") as source:
            records = [json.loads(line) for line in source if line.strip()]
    csv_path = folder / CSV_NAME
    if csv_path.exists() and csv_path.stat().st_size:
        frame = pd.read_csv(csv_path, dtype={"audio": str}, keep_default_na=False)
        known = {csv_safe(row["audio"]) for row in records}
        for row in frame.loc[~frame["audio"].isin(known)].to_dict("records"):
            # Reverse the existing CSV writer's formula protection for CSV-only rows.
            for key, value in row.items():
                if isinstance(value, str) and value.startswith("'") and csv_safe(value[1:]) == value:
                    row[key] = value[1:]
            records.append(row)
    return records


def save_results(frame, folder, csv_columns=None):
    # Replace each snapshot atomically. JSONL is written first so a restart
    # can recover the complete batch if interrupted before the CSV replacement.
    for name in (JSONL_NAME, CSV_NAME):
        with NamedTemporaryFile(mode="w", dir=folder, encoding="utf-8", newline="",
                                delete=False) as target:
            temp_path = Path(target.name)
            try:
                if name == JSONL_NAME:
                    for row in frame.to_dict("records"):
                        raw = row.get("raw_response")
                        if pd.api.types.is_scalar(raw) and pd.isna(raw):
                            row.pop("raw_response", None)
                        target.write(json.dumps(row, ensure_ascii=False) + "\n")
                else:
                    columns = frame if csv_columns is None else frame[csv_columns]
                    columns.map(csv_safe).to_csv(target, index=False)
                target.flush()
                os.replace(temp_path, folder / name)
            finally:
                temp_path.unlink(missing_ok=True)
