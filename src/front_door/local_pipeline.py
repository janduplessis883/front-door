"""Launch the local audio CLI and retain its status across dashboard sessions."""

import fcntl
import filecmp
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from front_door.appointment_weeks import WEEK_ID
from front_door.transcribe import recordings_in


MIN_AUDIO_BYTES = 70_000


def eligible_recordings(source):
    return [p for p in recordings_in(source) if "O" not in p.name and p.stat().st_size >= MIN_AUDIO_BYTES]


def delete_outgoing_and_wave_files(folder):
    audio = folder / "audio"
    if folder.is_symlink() or audio.is_symlink():
        raise ValueError("Cleanup requires the week's own audio folder.")
    with (folder / "pipeline.lock").open("ab") as lock:
        if busy(lock) or output_csv(folder).is_file():
            raise ValueError("This week is already running or complete.")
        removed = 0
        for path in audio.iterdir():
            if "O" in path.name and path.is_file():
                path.unlink()
                removed += 1
        for path in audio.iterdir():
            if path.suffix.lower() in {".wav", ".wave"} and path.is_file():
                path.unlink()
                removed += 1
        return removed, sum(path.is_file() for path in audio.iterdir())


def clean_audio(folder):
    audio = folder / "audio"
    if audio.is_symlink():
        raise ValueError("The week audio folder must be a directory inside the week.")
    removed = 0
    for path in recordings_in(audio):
        if path.stat().st_size < MIN_AUDIO_BYTES:
            path.unlink()
            removed += 1
    return removed


def batch_folder(root, week):
    if not WEEK_ID.fullmatch(week):
        raise ValueError("Invalid week identifier.")
    return root / week


def create_week(root, week):
    folder = batch_folder(root, week)
    for name in ("audio", "normalized_audio", "transcriptions", "csv"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    return folder


def output_csv(folder):
    legacy = folder / "results/transcripts/transcriptions.csv"
    return legacy if legacy.is_file() else folder / "csv" / f"{folder.name}.csv"


def busy(lock):
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    return False


def status(folder):
    if not (folder / "pipeline.lock").exists():
        return "Ready"
    with (folder / "pipeline.lock").open("rb") as lock:
        if busy(lock):
            return "Running"
    if output_csv(folder).is_file():
        return "Complete"
    if not (folder / "progress.jsonl").exists() and not (folder / "pipeline.log").exists():
        return "Ready"
    return "Stopped or failed"


def read_progress(folder):
    path = folder / "progress.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as journal:
        names = json.loads(journal.readline())
        rows = [dict(name=name, prepare="Waiting", transcribe="Waiting") for name in names]
        for line in journal:
            if line.endswith("\n"):
                index, stage, state = json.loads(line)
                rows[index][stage] = state
    return rows


def start(folder, source, selection=None):
    available = eligible_recordings(source) if source.is_dir() else []
    selection = available if selection is None else selection
    if not set(selection).issubset(available):
        raise ValueError("Select available recordings before starting.")
    if len({p.stem.casefold() for p in selection}) != len(selection):
        raise ValueError("Selected recordings must have distinct filenames before the extension.")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "pipeline.lock").open("ab") as lock:
        if busy(lock) or output_csv(folder).is_file():
            raise ValueError("This week is already running or complete.")
        removed = clean_audio(folder)
        if not selection:
            return f"Removed {removed} undersized recordings. No eligible recordings selected."
        if not (folder / "pending-results").exists():
            selection_path = folder / "progress.tmp"
            selection_path.write_text(json.dumps([p.name for p in selection]) + "\n", encoding="utf-8")
            selection_path.replace(folder / "progress.jsonl")
        with (folder / "pipeline.log").open("w") as log:
            subprocess.Popen(
                [sys.executable, "-m", "front_door.local_pipeline", str(source.resolve()), str(folder.resolve())],
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                pass_fds=(lock.fileno(),), start_new_session=True,
            )


def import_recordings(source, audio, names):
    if source.resolve() == audio.resolve():
        return
    for name in names:
        original, target = source / name, audio / name
        if target.exists():
            if filecmp.cmp(original, target, shallow=False):
                continue
            raise ValueError(f"A different recording already exists in audio/{name}.")
        with NamedTemporaryFile(dir=audio) as temp:
            with original.open("rb") as recording:
                shutil.copyfileobj(recording, temp)
            temp.flush()
            os.link(temp.name, target)


def run(source, folder):
    create_week(folder.parent, folder.name)
    pending = folder / "pending-results"
    if not pending.exists():
        with (folder / "progress.jsonl").open(encoding="utf-8") as journal:
            names = json.loads(journal.readline())
        import_recordings(source, folder / "audio", names)
        clean_audio(folder)
        if not all((folder / "audio" / name).is_file() for name in names):
            raise ValueError("Selected recordings changed size. Refresh the file count and retry.")
        attempts = sorted(folder.glob("attempt-*"))
        staging = attempts[-1] if attempts else folder / "attempt"
        staging.mkdir(exist_ok=True)
        script = Path(__file__).with_name("transcribe.py")
        result = subprocess.run(
            ["uv", "run", "--with", "openai-whisper", "python", str(script), str(folder / "audio"),
             str(staging), "--journal", str(folder / "progress.jsonl")],
            cwd=script.parents[2],
        )
        if result.returncode:
            return result.returncode
        (staging / "csv").mkdir(exist_ok=True)
        (staging / "transcripts/transcriptions.csv").rename(staging / "csv" / f"{folder.name}.csv")
        staging.rename(pending)
    # Publish the CSV last so a retry can finish moving the remaining files.
    (pending / ".DS_Store").unlink(missing_ok=True)
    for src, dest in (("wav", "normalized_audio"), ("transcripts", "transcriptions"), ("csv", "csv")):
        staged = pending / src
        if staged.is_symlink() or (folder / dest).is_symlink():
            raise ValueError("Publication requires directories inside the week.")
        if staged.exists():
            (staged / ".DS_Store").unlink(missing_ok=True)
            for path in staged.iterdir():
                target = folder / dest / path.name
                if target.exists():
                    if not filecmp.cmp(path, target, shallow=False):
                        raise FileExistsError(f"A different result already exists at {target}.")
                    path.unlink()
                else:
                    path.rename(target)
            staged.rmdir()
    pending.rmdir()
    return 0


if __name__ == "__main__":
    raise SystemExit(run(*map(Path, sys.argv[1:])))
