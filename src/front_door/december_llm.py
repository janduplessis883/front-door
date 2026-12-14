"""Run the local Inkling classifier on the December 2026 transcript batch."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from front_door import classify_llm
from front_door.classification_checkpoint import save_results
from front_door.local_pipeline import busy

CSV_NAME = "dec_26_inkling_classifications.csv"
FINISHED = {"ok", "review_prescription_timing", "skipped_empty"}


def inputs(folder):
    if folder.name != "dec_26":
        raise ValueError("Inkling processing is configured for December 2026.")
    return sorted((folder / "transcriptions").glob("*.txt"))


def running(folder):
    path = folder / "inkling.lock"
    if not path.exists():
        return False
    with path.open("rb") as lock:
        return busy(lock)


def snapshot(folder):
    path = folder / "inkling-progress.json"
    return json.loads(path.read_text()) if path.exists() else {}


def publish_state(folder, states):
    path = folder / "inkling-progress.tmp"
    path.write_text(json.dumps(states), encoding="utf-8")
    path.replace(folder / "inkling-progress.json")


def start(folder):
    files = inputs(folder)
    if not files:
        raise ValueError("No December transcript text files found.")
    with (folder / "inkling.lock").open("ab") as lock:
        if busy(lock):
            raise ValueError("Inkling is already processing December.")
        publish_state(folder, {path.name: "Queued" for path in files})
        with (folder / "inkling.log").open("w") as log:
            return subprocess.Popen(
                [sys.executable, "-m", "front_door.december_llm", str(folder.resolve())],
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                pass_fds=(lock.fileno(),), start_new_session=True,
            )


def run(folder):
    files = inputs(folder)
    work = folder / ".inkling"
    work.mkdir(exist_ok=True, mode=0o700)
    csv_dir = folder / "csv"
    csv_dir.mkdir(exist_ok=True)
    checkpoint = work / "classification_results.jsonl"
    previous = {}
    if checkpoint.exists():
        previous = {row["audio"]: row for row in map(json.loads, checkpoint.read_text().splitlines())}
    states = {p.name: "Queued" for p in files}
    rows = {}
    for path in files:
        row = previous.get(path.stem)
        if row and row["status"] in FINISHED and row["source_hash"] == hashlib.sha256(path.read_bytes()).hexdigest():
            rows[path.stem] = row
            states[path.name] = row["status"]
    publish_state(folder, states)
    with classify_llm.local_client() as client:
        for path in files:
            if path.stem in rows:
                continue
            states[path.name] = "Processing"
            publish_state(folder, states)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            row = classify_llm.classify_file(path, client)
            rows[path.stem] = dict(row, source_hash=digest)
            frame = pd.DataFrame(rows.values())
            save_results(frame, work, csv_columns=classify_llm.COLUMNS)
            states[path.name] = row["status"]
            publish_state(folder, states)
    # Regenerate from the checkpoint even after an interrupted final publication.
    save_results(pd.DataFrame([rows[p.stem] for p in files]), work, csv_columns=classify_llm.COLUMNS)
    (work / "classification_results.csv").replace(csv_dir / CSV_NAME)
    return int(any(state not in FINISHED for state in states.values()))


if __name__ == "__main__":
    raise SystemExit(run(Path(sys.argv[1])))
