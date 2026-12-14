"""Prepare a directory of call recordings and transcribe them locally."""

import argparse
import csv
import json
from pathlib import Path
import sys

EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}
FIELDS = ("audio", "language", "text", "duration", "segments", "status")


def prepare_audio(source: Path, destination: Path) -> None:
    import librosa
    import numpy as np
    import soundfile as sf

    samples, _ = librosa.load(source, sr=16000, mono=True)
    if not samples.size:
        raise ValueError("Recording contains no samples")
    samples = samples - np.mean(samples)
    samples, _ = librosa.effects.trim(samples, top_db=30)
    peak = np.max(np.abs(samples))
    if peak > 0:
        samples = samples / peak * 0.95
    sf.write(destination, samples, 16000, subtype="PCM_16")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="directory of source recordings")
    parser.add_argument("output_dir", type=Path, help="batch directory for wav/ and transcripts/")
    parser.add_argument("--model", default="turbo", help="Whisper model (default: turbo)")
    parser.add_argument("--language", default="en", help="spoken language (default: en)")
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")

    recordings = sorted(
        p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS
    )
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

    import whisper

    print(f"Loading Whisper model {args.model}", flush=True)
    model = whisper.load_model(args.model)
    wav_dir.mkdir(parents=True, exist_ok=True)
    transcript_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    with (transcript_dir / "transcriptions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for source in recordings:
            wav = wav_dir / f"{source.stem}.wav"
            print(f"Processing {source.name}", flush=True)
            try:
                prepare_audio(source, wav)
                result = model.transcribe(
                    str(wav), language=args.language, task="transcribe", verbose=False
                )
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

    print(f"Processed {len(recordings)} recordings with {failures} failures. Results in {transcript_dir}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
