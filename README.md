# Front-Door
![Front-Door](./images/frontdoorlogo.png)
**Front-Door** analyses recorded GP surgery telephone calls to help practices predict incoming demand and identify opportunities to signpost patients. Transcription and model inference run on the practice computer. Recordings, transcripts and call-level results stay on that computer or a locally attached drive.

## What the practice wants to learn

- **When will patients call, and what will they need?** Group incoming calls by weekday, hour and reason for contact. For example, a practice could use several weeks of Monday morning calls to estimate how many appointment and prescription requests to expect next Monday, then check that estimate against actual volumes. Recordings cover calls that reached the practice. Estimating total demand also requires telephony counts for unanswered and abandoned calls.
- **Where could signposting help patients?** Review recurring requests alongside the destination suggested by the model. For example, if many callers are chasing referrals, the practice can sample those calls to see whether clearer instructions or a direct route to the referrals team would have helped. Staff review the circumstances and available local services before changing a pathway.

## How the analysis works

1. Prepare recordings and transcribe them locally with the [audio pipeline](src/front_door/transcribe.py). Each recording produces a text transcript for classification.
2. Analyse the transcripts with the [local LLM classifier](src/front_door/classify_llm.py) or the [JEV (BioJev System One) classifier](src/front_door/classify_systemone.py). Both label the reason for contact, urgency, suggested destination, sentiment and caller intent.
3. Review the CSV results in a spreadsheet or dataframe. Each batch also produces JSONL for more detailed inspection. Use aggregated counts for service planning and review a sample of transcripts to check how accurately the labels reflect the calls.

The current workflow produces retrospective classifications. Demand forecasting and evaluation of signposting opportunities are downstream analysis goals. A suggested destination is a model judgement for audit and needs staff review before it can inform practice policy.

## Reasons for contact

Both classifiers use the same 26 categories for `presenting_complaint`. The [lookup table](src/front_door/complaint_categories.csv) maps the 415 original terms to these categories. In older exports, join the detailed label to the `complaint` column to get its `category`. Keep the original label for more detailed analysis.

Classify the reason for contact. A patient asking to see someone about a cough counts towards respiratory demand. A patient chasing an inhaler prescription counts towards prescriptions. Use the appointments category for booking logistics or when the caller gives no further reason. The LLM also records the specific issue in `topic`. Urgency and suggested destination are separate fields.

Use `other` when the caller gives a clear reason outside the list and `unknown` when the reason cannot be established. Check `status` before counting unknowns because failed classifications also use that label.

## Working locally

The project uses Python 3.12 and `uv`. From the repository root, run `uv sync` to install the declared notebook dependencies and `uv run jupyter notebook` to open the notebooks. Set input and output paths to your local data folders before running any cells.

### Run the audio pipeline

The pipeline combines the pre-processing and transcription notebooks into one command. You can run it directly from the terminal.

Install FFmpeg (on macOS, `brew install ffmpeg`), then run the following from the repository root with your recordings folder and a fresh batch output folder.

```sh
uv run --with openai-whisper python src/front_door/transcribe.py ../front-door-data/nov ../front-door-data/nov-output
```

The pipeline reads MP3, WAV, M4A, FLAC and OGG files directly inside the input folder. It saves 16 kHz mono PCM WAVs in `wav/` after removing DC offset, trimming silence and normalising peaks. Whisper defaults to English and the `turbo` model. Use `--language` or `--model` to change either. The first run downloads the model if needed.

For a recording named `call-001.mp3`, the example command writes the following files under `nov-output/`.

| File | Contents |
|---|---|
| `wav/call-001.wav` | Prepared audio used by Whisper |
| `transcripts/call-001.txt` | Plain-text transcript for classification |
| `transcripts/call-001.json` | Full Whisper result, including timestamped segments |
| `transcripts/transcriptions.csv` | Batch summary with one row per recording |

If a recording fails, the pipeline writes the error to the CSV’s `status` column and continues with the next recording. The command exits with a nonzero status if any recording failed. This behaviour was verified with the cached `turbo` model using synthetic audio and a deliberately invalid recording.

### Run the classifiers

The classifiers require `httpx` and `pydantic`, and the LLM classifier uses the `openai` Python client to reach a model served on the same machine. See the [System One setup notes](src/front_door/README_systemone.md) for local model configuration.

Keep patient data outside the Git working tree, including transcript filenames, CSV exports and saved notebook outputs that may contain identifying details.
