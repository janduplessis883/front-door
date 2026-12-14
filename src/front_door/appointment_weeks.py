"""Monthly appointment columns shared by the dashboard and local pipeline."""

import re
from datetime import datetime

WEEK_ID = re.compile(r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)_[0-9]{2}")
FIELDS = (
    "GP acute available", "GP acute used", "GP routine available",
    "GP routine used", "Online available", "Online used",
)


def week_order(week):
    return int(week[-2:]), datetime.strptime(week[:3], "%b").month


def read_columns(rows):
    if len(rows) != 7 or not rows[0]:
        raise ValueError("Expected a month header followed by six appointment rows.")
    offset = int(not WEEK_ID.fullmatch(rows[0][0].strip().lower()))
    if offset:
        labels = [row[0].strip().lower().replace("_", " ").replace("avaialble", "available")
                  if row else "" for row in rows[1:]]
        if labels != [field.lower() for field in FIELDS]:
            raise ValueError("The six metric labels must follow the appointment form order.")
    weeks = [cell.strip().lower() for cell in rows[0][offset:]]
    if not weeks or len(set(weeks)) != len(weeks) or any(not WEEK_ID.fullmatch(w) for w in weeks):
        raise ValueError("Each month header must be a unique identifier such as jun_26.")
    if any(any(row[len(rows[0]):]) for row in rows[1:]):
        raise ValueError("Some appointment counts have no month header.")
    columns = {}
    for i, week in enumerate(weeks, offset):
        values = []
        for field, row in zip(FIELDS, rows[1:]):
            cell = row[i].strip() if i < len(row) else ""
            if cell and not re.fullmatch(r"[0-9]+", cell):
                raise ValueError(f"{week} has an invalid count for {field}.")
            values.append(int(cell) if cell else None)
        columns[week] = values
    return offset, columns
