"""Shared categories for retrospective GP call analysis."""

import csv
from pathlib import Path
from typing import Literal


def _load_categories() -> dict[str, str]:
    mapping = {}
    with Path(__file__).with_name("complaint_categories.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        for row in csv.DictReader(file):
            term, category = row["complaint"], row["category"]
            if not term or not category or term in mapping:
                raise ValueError(f"Missing or duplicate complaint mapping: {row}")
            mapping[term] = category
    return mapping


# CSV order determines the order of options in both models.
CATEGORY_BY_COMPLAINT = _load_categories()
PRESENTING_COMPLAINTS = list(dict.fromkeys(CATEGORY_BY_COMPLAINT.values()))
if len(PRESENTING_COMPLAINTS) > 26:
    raise ValueError("Use at most 26 presenting complaint categories")
COMPLAINT_GROUPS = "\n".join(PRESENTING_COMPLAINTS)
REVIEW_CATEGORIES = {"other", "unknown", "safeguarding, care homes and palliative care"}

COMPLAINT_GUIDANCE = """Choose the main current reason for contact.
For an appointment to assess a cough, choose respiratory and breathing problems.
Use child health and development for a child's symptoms. Use the specific service
for requests such as childhood vaccinations, repeat medication or test results.
Use appointments, callbacks and home visits for booking logistics or if no
more specific reason is given. Use other for a clear unlisted reason and unknown
when the reason is unclear or the recording is insufficient."""

Urgency = Literal["emergency", "urgent same day", "routine", "non-clinical", "unknown"]
Destination = Literal[
    "999 ambulance",
    "A&E",
    "NHS 111",
    "urgent treatment centre",
    "duty GP",
    "routine GP",
    "practice nurse",
    "healthcare assistant",
    "clinical pharmacist",
    "prescription team",
    "community pharmacy",
    "first contact physiotherapist",
    "mental health team",
    "midwifery",
    "dentist",
    "optometrist",
    "hospital team",
    "reception",
    "administration",
    "referrals team",
    "practice manager",
    "safeguarding team",
    "clinical review",
    "other",
    "unknown",
]
Sentiment = Literal["positive", "negative", "neutral", "mixed", "unknown"]
Intent = Literal[
    "information", "request", "complaint", "announcement", "question", "other", "unknown"
]
