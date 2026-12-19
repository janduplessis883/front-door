"""Prepare a directory of call recordings and transcribe them locally."""

from contextlib import redirect_stderr
import argparse
import csv
import json
import re
from pathlib import Path
import sys

EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}
FIELDS = ("audio", "language", "text", "duration", "segments", "status")


def recordings_in(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def prepare_audio(source: Path, destination: Path, report=None) -> None:
    import librosa
    import numpy as np
    import soundfile as sf

    samples, _ = librosa.load(source, sr=16000, mono=True)
    if not samples.size:
        raise ValueError("Recording contains no samples")
    if report:
        report("Decoded")
    samples = samples - np.mean(samples)
    samples, _ = librosa.effects.trim(samples, top_db=30)
    peak = np.max(np.abs(samples))
    if peak > 0:
        samples = samples / peak * 0.95
    if report:
        report("Normalized")
    sf.write(destination, samples, 16000, subtype="PCM_16")


class WhisperProgress:
    """Forward Whisper's frame progress to the job journal and retain its stderr log."""

    def __init__(self, report):
        self.stream = sys.stderr
        self.report = report
        self.percent = -1

    def write(self, message):
        match = re.search(r"(\d+)/(\d+) \[", message)
        if match and ("frames/s" in message or "s/frames" in message):
            frames, total = map(int, match.groups())
            if total:
                percent = min(99, frames * 100 // total)
                if percent != self.percent:
                    self.report(percent)
                    self.percent = percent
        return self.stream.write(message)

    def flush(self):
        self.stream.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="directory of source recordings")
    parser.add_argument("output_dir", type=Path, help="batch directory for wav/ and transcripts/")
    parser.add_argument("--model", default="turbo", help="Whisper model (default: turbo)")
    parser.add_argument("--language", default="en", help="spoken language (default: en)")
    parser.add_argument("--journal", type=Path, help="local pipeline selection and progress journal")
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")

    if args.journal:
        with args.journal.open(encoding="utf-8") as journal:
            names = json.loads(journal.readline())
        if any(Path(name).name != name or Path(name).suffix.lower() not in EXTENSIONS for name in names):
            parser.error("Invalid recording name in selection")
        recordings = [args.input_dir / name for name in names]
    else:
        recordings = recordings_in(args.input_dir)
    if not recordings:
        parser.error("No supported recordings found (.mp3, .wav, .m4a, .flac, .ogg)")
    stems = set()
    for source in recordings:
        if source.stem.casefold() in stems:
            parser.error(f"Multiple recordings share the output name {source.stem!r}")
        stems.add(source.stem.casefold())

    wav_dir = args.output_dir / "wav"
    transcript_dir = args.output_dir / "transcripts"
    if wav_dir.resolve() == args.input_dir.resolve():
        parser.error("Prepared WAVs would overwrite source recordings")

    wav_dir.mkdir(parents=True, exist_ok=True)
    transcript_dir.mkdir(parents=True, exist_ok=True)
    def progress(index, stage, state):
        if args.journal:
            with args.journal.open("a", encoding="utf-8") as journal:
                journal.write(json.dumps([index, stage, state]) + "\n")

    preparation_errors = {}
    for i, source in enumerate(recordings):
        txt = transcript_dir / f"{source.stem}.txt"
        result_json = transcript_dir / f"{source.stem}.json"
        if txt.exists() and result_json.exists():
            progress(i, "prepare", "Done")
            continue
        progress(i, "prepare", "Decoding")
        try:
            prepare_audio(source, wav_dir / f"{source.stem}.wav",
                          lambda state: progress(i, "prepare", state))
            progress(i, "prepare", "Done")
        except Exception as exc:
            preparation_errors[i] = str(exc)
            progress(i, "prepare", "Failed")
            progress(i, "transcribe", "Skipped")

    failures = 0
    model = None
    with (transcript_dir / "transcriptions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for i, source in enumerate(recordings):
            wav = wav_dir / f"{source.stem}.wav"
            print(f"Processing {source.name}", flush=True)
            try:
                if i in preparation_errors:
                    raise ValueError(preparation_errors[i])
                txt = transcript_dir / f"{source.stem}.txt"
                result_json = transcript_dir / f"{source.stem}.json"
                if txt.exists() and result_json.exists():
                    result = json.loads(result_json.read_text(encoding="utf-8"))
                    text = result.get("text", "").strip()
                    row = {
                        "audio": wav.name,
                        "language": result.get("language"),
                        "text": text,
                        "duration": result.get("duration"),
                        "segments": len(result.get("segments", [])),
                        "status": "ok",
                    }
                    writer.writerow(row)
                    file.flush()
                    progress(i, "transcribe", "Done")
                    continue
                if model is None:
                    import whisper

                    print(f"Loading Whisper model {args.model}", flush=True)
                    model = whisper.load_model(args.model)
                progress(i, "transcribe", "Transcribing")
                stream = WhisperProgress(lambda percent: progress(i, "transcribe", percent)) if args.journal else sys.stderr
                with redirect_stderr(stream):
                    result = model.transcribe(
                        str(wav), language=args.language, task="transcribe", verbose=False
                    )
                progress(i, "transcribe", "Saving")
                text = result.get("text", "").strip()
                (transcript_dir / f"{source.stem}.json").write_text(
                    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                (transcript_dir / f"{source.stem}.txt").write_text(text, encoding="utf-8")
                row = {
                    "audio": wav.name,
                    "language": result.get("language"),
                    "text": text,
                    "duration": result.get("duration"),
                    "segments": len(result.get("segments", [])),
                    "status": "ok",
                }
            except Exception as exc:
                failures += 1
                print(f"Failed {source.name}: {exc}", file=sys.stderr)
                row = dict(audio=source.name, segments=0, status=f"failed: {exc}")
            writer.writerow(row)
            file.flush()
            if i not in preparation_errors:
                progress(i, "transcribe", "Done" if row["status"] == "ok" else "Failed")

    print(f"Processed {len(recordings)} recordings with {failures} failures. Results in {transcript_dir}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
