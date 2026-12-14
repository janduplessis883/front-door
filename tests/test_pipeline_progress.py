import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from front_door import local_pipeline, transcribe


class PipelineProgressTest(unittest.TestCase):
    def test_only_selected_files_run_in_two_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            names = ["broken.wav", "selected.wav"]
            for name in [*names, "other.wav"]:
                (folder / name).touch()
            journal = folder / "progress.jsonl"
            journal.write_text(json.dumps(names) + "\n")
            args = ["transcribe", str(folder), str(folder / "out"), "--journal", str(journal)]

            def prepare(source, destination, report):
                if source.name == "broken.wav":
                    raise ValueError("invalid recording")
                report("Decoded")
                report("Normalized")

            with patch.object(sys, "argv", args), patch.object(transcribe, "prepare_audio", side_effect=prepare), \
                    patch.dict(sys.modules, {"whisper": unittest.mock.Mock()}):
                model = sys.modules["whisper"].load_model.return_value
                model.transcribe.return_value = {"text": "test"}
                self.assertEqual(transcribe.main(), 1)
                self.assertEqual(model.transcribe.call_count, 1)
            rows = local_pipeline.read_progress(folder)
            self.assertEqual([(row["name"], row["prepare"], row["transcribe"]) for row in rows],
                             [("broken.wav", "Failed", "Skipped"), ("selected.wav", "Done", "Done")])
            events = [json.loads(line) for line in journal.read_text().splitlines()[1:]]
            self.assertLess(events.index([1, "prepare", "Done"]), events.index([1, "transcribe", "Transcribing"]))
