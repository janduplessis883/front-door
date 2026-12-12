# System One GP call classifier

`classify_systemone.py` is a retrospective audit tool for GP call transcripts. It sends each non-empty `.txt` transcript to the local Ollama System One endpoint and writes typed classifications to JSONL and CSV.

## Local setup

The Ollama service must be running on `http://localhost:11434` with this model available:

```bash
ollama pull Gabriel382/biojev-systemone:9b
```

Run a small sample first:

```bash
python classify_systemone.py \
  --input transcription_week \
  --output classify_systemone_week \
  --limit 1
```

Results are saved under `<output>/systemone/` after every 10 new transcripts and after the final partial batch. Reruns also pick up saved IDs from earlier timestamped System One runs in the output directory. The two output files are

- `classification_results.jsonl`: flattened fields plus the raw System One response
- `classification_results.csv`: scalar fields suitable for spreadsheet review

The classifier uses the same [26 categories](complaint_categories.csv) as `classify_llm.py` and also asks the Noul question **“Is this urgent for today?”**. It saves the raw Noul probability as `urgent_today_probability` and sets `urgent_today` to `True` when that probability is at least `0.5`. Boundary and high-risk cases are marked with `review_flag` for human audit.

This tool is for retrospective analysis only. It does not dispatch calls, triage patients, provide medical advice, or replace clinician review.

## Update an existing classification CSV

If an existing CSV has an `audio` column containing transcript stems, update it in place:

```bash
python classify_systemone.py \
  --csv classify_week/20261208_151021_067375/classification_results.csv \
  --input transcription_week
```

The matching transcript is `<audio>.txt`. Existing columns are preserved and the corresponding row receives `systemone_status`, `systemone_presenting_complaint`, `systemone_clinical_urgency`, `systemone_appropriate_destination`, `systemone_sentiment`, `systemone_intent`, `systemone_urgent_today`, `systemone_urgent_today_probability`, and `systemone_review_flag`. In this mode, the CSV is saved every 10 processed IDs and at completion. Any saved System One status, including an error, skips that ID on restart. Pass `--force` to reclassify saved IDs.

## BioJev compatibility server

If Ollama rejects the GGUF format, use the author’s Python compatibility bridge. The bridge is documented for the BioJev-4B Hugging Face checkpoint and exposes the same `/v1/systemone` route:

```bash
git clone https://github.com/Gabriel382/BioJev.git
cd BioJev
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install fastapi uvicorn
python scripts/serve_systemone.py \
  --checkpoint /absolute/path/to/BioJev \
  --model-name biojev-4b \
  --load-in-4bit \
  --host 127.0.0.1 \
  --port 8000
```

In another terminal, check it with `curl http://127.0.0.1:8000/health`, then point this classifier at it with `--url http://127.0.0.1:8000/v1/systemone --model biojev-4b`.
