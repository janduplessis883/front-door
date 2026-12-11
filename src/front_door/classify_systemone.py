"""Retrospective GP call classification through a local System One model.

This is an audit aid only. It must not be used to dispatch calls or make
clinical decisions. Run with Python 3.12, httpx, and pydantic installed.
"""

import argparse
import csv
import json
import math
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from classify_gp_calls import (
    Destination,
    Intent,
    Sentiment,
    Urgency,
)
from primary_care_categories import PRESENTING_COMPLAINT_CATEGORIES

INPUT_DIR = Path("transcription_week")
OUTPUT_DIR = Path("classify_systemone_week")
BATCH_SIZE = 10
MAX_ITEMS = None
API_URL = "http://localhost:11434/v1/systemone"
MODEL = "nimble-v3"
API_KEY = ""
REQUEST_TIMEOUT = 120.0
SYSTEMONE_COLUMNS = [
    "status",
    "presenting_complaint",
    "clinical_urgency",
    "appropriate_destination",
    "sentiment",
    "intent",
    "urgent_today",
    "urgent_today_probability",
    "review_flag",
]

CHOICE_FIELDS = {
    "presenting_complaint": list(PRESENTING_COMPLAINT_CATEGORIES),
    "clinical_urgency": list(Urgency.__args__),
    "appropriate_destination": list(Destination.__args__),
    "sentiment": list(Sentiment.__args__),
    "intent": list(Intent.__args__),
}


class SystemOneClassification(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    presenting_complaint: str
    clinical_urgency: str
    appropriate_destination: str
    sentiment: str
    intent: str
    urgent_today: bool
    urgent_today_probability: float = Field(ge=0, le=1, allow_inf_nan=False)

    @field_validator(
        "presenting_complaint",
        "clinical_urgency",
        "appropriate_destination",
        "sentiment",
        "intent",
    )
    @classmethod
    def validate_choice(cls, value: str, info):
        if value not in CHOICE_FIELDS[info.field_name]:
            raise ValueError(f"Unrecognised {info.field_name}: {value}")
        return value


def _choice_question(instructions: str, values: list[str] | dict[str, str]) -> dict[str, Any]:
    criteria = values if isinstance(values, dict) else {value: value for value in values}
    return {
        "type": "choice",
        "instructions": instructions,
        "criteria": criteria,
    }


def build_payload(transcript: str) -> dict[str, Any]:
    """Build the complete typed System One request for one transcript."""
    return {
        "model": MODEL,
        "state": {"case": transcript},
        "questions": {
            "presenting_complaint": _choice_question(
                "Which single presenting complaint best describes the current reason for the call?",
            PRESENTING_COMPLAINT_CATEGORIES,
            ),
            "clinical_urgency": _choice_question(
                "Which clinical urgency best applies to this call?",
                CHOICE_FIELDS["clinical_urgency"],
            ),
            "appropriate_destination": _choice_question(
                "Which proposed destination is most appropriate for retrospective audit?",
                CHOICE_FIELDS["appropriate_destination"],
            ),
            "sentiment": _choice_question(
                "What sentiment best describes the caller?",
                CHOICE_FIELDS["sentiment"],
            ),
            "intent": _choice_question(
                "What is the caller's primary intent?",
                CHOICE_FIELDS["intent"],
            ),
            "urgent_today": {
                "type": "noul",
                "instructions": "Is this urgent for today?",
            },
        },
    }


def _answer(response: dict[str, Any], name: str) -> dict[str, Any]:
    try:
        answer = response["answers"][name]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing answer: {name}") from exc
    if not isinstance(answer, dict):
        raise ValueError(f"Invalid answer: {name}")
    return answer


def parse_systemone_response(response: dict[str, Any]) -> SystemOneClassification:
    """Validate and flatten the typed System One response."""
    values: dict[str, Any] = {}
    for name in CHOICE_FIELDS:
        answer = _answer(response, name)
        if answer.get("type") != "choice" or not isinstance(answer.get("choice"), str):
            raise ValueError(f"Invalid choice answer: {name}")
        values[name] = answer["choice"]

    urgent = _answer(response, "urgent_today")
    probability = urgent.get("noul")
    if (
        urgent.get("type") != "noul"
        or isinstance(probability, bool)
        or not isinstance(probability, (int, float))
    ):
        raise ValueError("Invalid Noul answer: urgent_today")
    probability = float(probability)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Invalid Noul probability: urgent_today")
    values["urgent_today_probability"] = probability
    values["urgent_today"] = probability >= 0.5
    return SystemOneClassification.model_validate(values)


def _post_systemone(transcript: str, client: httpx.Client) -> httpx.Response:
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    return client.post(
        API_URL,
        headers=headers,
        json=build_payload(transcript),
    )


def classify_transcript(transcript: str, client: httpx.Client) -> SystemOneClassification:
    response = _post_systemone(transcript, client)
    response.raise_for_status()
    return parse_systemone_response(response.json())


def local_client() -> httpx.Client:
    return httpx.Client(
        trust_env=False,
        follow_redirects=False,
        timeout=REQUEST_TIMEOUT,
    )


def _empty_result() -> dict[str, Any]:
    return {
        "presenting_complaint": "unknown",
        "clinical_urgency": "unknown",
        "appropriate_destination": "unknown",
        "sentiment": "unknown",
        "intent": "unknown",
        "urgent_today": False,
        "urgent_today_probability": 0.0,
    }


def _http_failure_status(exc: httpx.HTTPError) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        response = exc.response
        detail = response.text.strip().replace("\n", " ")[:240]
        suffix = f": {detail}" if detail else ""
        return f"failed_http_{response.status_code}{suffix}"
    return f"failed_{type(exc).__name__}"


def classify_file(path: Path, client: httpx.Client) -> dict[str, Any]:
    row = {"audio": path.stem, "status": "pending", **_empty_result()}
    raw_response: dict[str, Any] | None = None
    try:
        transcript = path.read_text(encoding="utf-8-sig").strip()
        if not transcript:
            row["status"] = "skipped_empty"
        else:
            response = _post_systemone(transcript, client)
            response.raise_for_status()
            raw_response = response.json()
            result = parse_systemone_response(raw_response)
            row.update(result.model_dump())
            row["status"] = "ok"
    except (OSError, UnicodeError):
        row["status"] = "read_error"
    except httpx.HTTPError as exc:
        row["status"] = _http_failure_status(exc)
    except (ValidationError, ValueError, TypeError, KeyError):
        row["status"] = "invalid_output"

    row["review_flag"] = (
        row["status"] != "ok"
        or row["clinical_urgency"] in {"emergency", "urgent same day", "unknown"}
        or row["presenting_complaint"] in {"other or unclear", "unknown", "safeguarding and social care"}
        or row["appropriate_destination"] in {"other", "unknown", "clinical review"}
        or abs(row["urgent_today_probability"] - 0.5) < 0.1
    )
    if raw_response is not None:
        row["raw_response"] = raw_response
    return row


def csv_safe(value: Any) -> Any:
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _transcript_path(row: dict[str, str], transcript_dir: Path) -> Path | None:
    """Resolve a CSV row's audio stem to its transcript file."""
    value = (row.get("audio") or row.get("file") or row.get("filename") or "").strip()
    if not value:
        return None
    candidate = Path(value)
    candidates = [
        candidate if candidate.is_absolute() else transcript_dir / candidate,
        transcript_dir / f"{value}.txt" if candidate.suffix != ".txt" else transcript_dir / value,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _write_csv_rows(csv_path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    """Replace a CSV atomically after all rows have been updated."""
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=csv_path.parent,
        prefix=f".{csv_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temp_file:
        temporary_path = Path(temp_file.name)
        writer = csv.DictWriter(temp_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_path, csv_path)


def classify_csv(
    csv_path: Path,
    transcript_dir: Path = INPUT_DIR,
    max_items: int | None = MAX_ITEMS,
    force: bool = False,
    client: httpx.Client | None = None,
) -> Path:
    """Classify transcript files named by CSV rows and update those rows in place."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        if not reader.fieldnames or "audio" not in reader.fieldnames:
            raise ValueError("CSV must contain an audio column")
        fieldnames = list(reader.fieldnames)
        for name in SYSTEMONE_COLUMNS:
            column = f"systemone_{name}"
            if column not in fieldnames:
                fieldnames.append(column)
        rows = list(reader)

    own_client = client is None
    active_client = client or local_client()
    try:
        processed = 0
        for row in rows:
            if max_items is not None and processed >= max_items:
                break
            if not force and row.get("systemone_status") == "ok":
                continue
            path = _transcript_path(row, transcript_dir)
            if path is None:
                result = {"status": "missing_transcript", **_empty_result(), "review_flag": True}
            else:
                result = classify_file(path, active_client)
            for name in SYSTEMONE_COLUMNS:
                row[f"systemone_{name}"] = str(result[name]) if name == "review_flag" else result[name]
            processed += 1
            print(f"[{processed}] {row.get('audio', '')}: {row['systemone_status']}", flush=True)
    finally:
        if own_client:
            active_client.close()

    _write_csv_rows(csv_path, fieldnames, rows)
    return csv_path


def main(
    input_dir: Path = INPUT_DIR,
    output_dir: Path = OUTPUT_DIR,
    max_items: int | None = MAX_ITEMS,
) -> Path:
    files = sorted(input_dir.glob("*.txt"))
    if max_items is not None:
        if max_items < 1:
            raise ValueError("--limit must be at least 1")
        files = files[:max_items]
    folder = output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    fieldnames = [
        "audio",
        "status",
        *SystemOneClassification.model_fields,
        "review_flag",
    ]
    with (
        local_client() as client,
        (folder / "classification_results.jsonl").open("x", encoding="utf-8") as jsonl,
        (folder / "classification_results.csv").open("x", encoding="utf-8", newline="") as csvfile,
    ):
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for index, path in enumerate(files, 1):
            row = classify_file(path, client)
            jsonl.write(json.dumps(row, ensure_ascii=False) + "\n")
            writer.writerow({key: csv_safe(value) for key, value in row.items() if key in fieldnames})
            print(f"[{index}/{len(files)}] {row['status']}", flush=True)
            if index % BATCH_SIZE == 0:
                jsonl.flush()
                csvfile.flush()
            if index < len(files) and row["status"] != "skipped_empty":
                time.sleep(0.2)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Update this existing classification CSV in place")
    parser.add_argument("--input", type=Path, default=INPUT_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=MAX_ITEMS)
    parser.add_argument("--url", default=API_URL, help=f"System One endpoint (default: {API_URL})")
    parser.add_argument("--model", default=MODEL, help=f"System One model (default: {MODEL})")
    parser.add_argument("--api-key", default=API_KEY, help="Optional System One bearer token")
    parser.add_argument("--force", action="store_true", help="Reclassify rows already marked systemone_status=ok")
    args = parser.parse_args()
    API_URL = args.url
    MODEL = args.model
    API_KEY = args.api_key
    if args.csv:
        classify_csv(args.csv, args.input, args.limit, args.force)
    else:
        main(args.input, args.output, args.limit)
