"""Retrospective GP call classification through a local System One model.

This is an audit aid only. It must not be used to dispatch calls or make
clinical decisions. Run with Python 3.12, httpx, pandas, and pydantic installed.
"""

import argparse
import fcntl
import math
import os
import tempfile
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import pandas as pd
import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

if __package__:
    from .classification_checkpoint import csv_safe, load_results, save_results
    from . import primary_care_categories as categories
else:
    from classification_checkpoint import csv_safe, load_results, save_results
    import primary_care_categories as categories

INPUT_DIR = Path("/Users/janduplessis/code/janduplessis883/front-door-data/june-transcript")
OUTPUT_DIR = Path("/Users/janduplessis/code/janduplessis883/front-door-data/june-csv")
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
    "presenting_complaint": categories.PRESENTING_COMPLAINTS,
    "clinical_urgency": list(categories.Urgency.__args__),
    "appropriate_destination": list(categories.Destination.__args__),
    "sentiment": list(categories.Sentiment.__args__),
    "intent": list(categories.Intent.__args__),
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
                categories.COMPLAINT_GUIDANCE,
                CHOICE_FIELDS["presenting_complaint"],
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
        or row["presenting_complaint"] in categories.REVIEW_CATEGORIES
        or row["appropriate_destination"] in {"other", "unknown", "clinical review"}
        or abs(row["urgent_today_probability"] - 0.5) < 0.1
    )
    if raw_response is not None:
        row["raw_response"] = raw_response
    return row


@contextmanager
def _output_lock(path):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another classifier is writing to {path.parent}") from None
        yield


def _transcript_path(row: dict[str, str], transcript_dir: Path) -> Path | None:
    """Resolve a CSV row's audio stem to its transcript file."""
    value = (row.get("audio") or row.get("file") or row.get("filename") or "").strip()
    if not value:
        return None
    if value.startswith("'") and csv_safe(value[1:]) == value:
        value = value[1:]
    candidate = Path(value)
    candidates = [
        candidate if candidate.is_absolute() else transcript_dir / candidate,
        transcript_dir / f"{value}.txt" if candidate.suffix != ".txt" else transcript_dir / value,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _write_csv_frame(csv_path, frame):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                     dir=csv_path.parent, delete=False) as target:
        path = Path(target.name)
        try:
            frame.to_csv(target, index=False)
            target.flush()
            os.replace(path, csv_path)
        finally:
            path.unlink(missing_ok=True)


def classify_csv(
    csv_path: Path,
    transcript_dir: Path = INPUT_DIR,
    max_items: int | None = MAX_ITEMS,
    force: bool = False,
    client: httpx.Client | None = None,
) -> Path:
    """Update an existing CSV in place, checkpointing each batch of new IDs."""
    if max_items is not None and max_items < 1:
        raise ValueError("--limit must be at least 1")
    with _output_lock(csv_path.with_name(f".{csv_path.name}.systemone.lock")):
        frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if "audio" not in frame:
            raise ValueError("CSV must contain an audio column")
        columns = [f"systemone_{name}" for name in SYSTEMONE_COLUMNS]
        dirty = False
        for column in columns:
            if column not in frame:
                frame[column] = ""
                dirty = True
        processed = 0
        with (local_client() if client is None else nullcontext(client)) as active_client:
            for _, group in frame.groupby("audio", sort=False):
                saved = group["systemone_status"].ne("")
                if not force and saved.any():
                    if not saved.all():
                        frame.loc[group.index[~saved], columns] = group.loc[saved, columns].iloc[0].tolist()
                        dirty = True
                    continue
                if max_items is not None and processed >= max_items:
                    break
                path = _transcript_path(group.iloc[0], transcript_dir)
                if path is None:
                    result = {"status": "missing_transcript", **_empty_result(), "review_flag": True}
                else:
                    result = classify_file(path, active_client)
                frame.loc[group.index, columns] = [str(result[name]) for name in SYSTEMONE_COLUMNS]
                processed += 1
                dirty = True
                if processed % BATCH_SIZE == 0:
                    _write_csv_frame(csv_path, frame)
                    dirty = False
                print(f"[{processed}] {result['status']}", flush=True)
        if dirty:
            _write_csv_frame(csv_path, frame)
    return csv_path


def main(
    input_dir: Path = INPUT_DIR,
    output_dir: Path = OUTPUT_DIR,
    max_items: int | None = MAX_ITEMS,
) -> Path:
    if max_items is not None and max_items < 1:
        raise ValueError("--limit must be at least 1")
    # Both classifiers default to the same parent directory.
    folder = output_dir / "systemone"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    columns = ["audio", *SYSTEMONE_COLUMNS]
    with _output_lock(folder / ".classification.lock"):
        records = []
        legacy_pattern = "[0-9]" * 8 + "_" + "[0-9]" * 6
        for legacy in sorted(output_dir.glob(legacy_pattern)):
            records.extend(row for row in load_results(legacy) if "urgent_today" in row)
        records.extend(load_results(folder))
        frame = pd.DataFrame.from_records(records, columns=[*columns, "raw_response"])
        frame = frame.drop_duplicates("audio", keep="last")
        completed = set(frame["audio"])
        pending = [path for path in sorted(input_dir.glob("*.txt")) if path.stem not in completed][:max_items]
        save_results(frame, folder, columns)
        print(f"Processing {len(pending)} new files. Output: {folder}", flush=True)
        if pending:
            with local_client() as client:
                for start in range(0, len(pending), BATCH_SIZE):
                    rows = []
                    for index, path in enumerate(pending[start:start + BATCH_SIZE], start + 1):
                        row = classify_file(path, client)
                        rows.append(row)
                        print(f"[{index}/{len(pending)}] {row['status']}", flush=True)
                        if index < len(pending) and row["status"] != "skipped_empty":
                            time.sleep(0.2)
                    batch = pd.DataFrame.from_records(rows, columns=frame.columns)
                    frame = pd.concat([frame, batch], ignore_index=True) if len(frame) else batch
                    save_results(frame, folder, columns)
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
    parser.add_argument("--force", action="store_true", help="Reclassify IDs with a saved System One status")
    args = parser.parse_args()
    API_URL = args.url
    MODEL = args.model
    API_KEY = args.api_key
    if args.csv:
        classify_csv(args.csv, args.input, args.limit, args.force)
    else:
        main(args.input, args.output, args.limit)
