import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import app
from front_door import local_pipeline


class PipelineSetupTest(unittest.TestCase):
    def test_controls_and_idempotent_week_creation(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(app, "DATA_DIR", Path(temp) / "repo/data"):
            ui = AppTest.from_string(
                "import streamlit as st\nfrom app import render_pipeline\n"
                "with st.tabs(['Pipeline'])[0]: render_pipeline()"
            )
            with patch("streamlit.get_option", return_value="localhost"):
                ui.run()
                self.assertEqual(len(ui.get("progress")), 2)
                self.assertTrue(ui.button[0].disabled)
                ui.text_input[0].set_value("JAN_27").run()
                ui.button[0].click().run()
                week = Path(temp) / "front-door-data/jan_27"
                self.assertEqual({p.name for p in week.iterdir()},
                                 {"audio", "normalized_audio", "transcriptions", "csv"})
                (week / "audio/call.wav").write_bytes(bytes(70_000))
                ui.button[0].click().run()
                self.assertFalse(ui.exception)
                self.assertFalse(next(b for b in ui.button if b.label == "Start pipeline").disabled)
                self.assertEqual(ui.number_input[0].value, 1)

                audio = week / "audio"
                (audio / "call_I.WAV").touch()
                (audio / "another.wave").touch()
                (audio / "call_I.mp3").write_bytes(bytes(70_000))
                (audio / "call_O.mp3").touch()
                (audio / "call_O.wav").write_bytes(bytes(70_000))
                (audio / "other_o.mp3").touch()
                (audio / "nested_O").mkdir()
                (audio / "nested_O/call_O.wav").touch()
                ui.button(key="delete_o_and_wav_jan_27").click().run()
                self.assertFalse(ui.exception)
                self.assertEqual(ui.success[0].value,
                                 "Files deleted: 5. Files remaining in this week’s audio folder: 2.")
                self.assertFalse((audio / "call_O.wav").exists())
                self.assertFalse((audio / "call_I.WAV").exists())
                self.assertTrue((audio / "call_I.mp3").exists())
                self.assertTrue((audio / "other_o.mp3").exists())
                self.assertTrue((audio / "nested_O/call_O.wav").exists())
                self.assertEqual(ui.number_input[0].value, 1)

                label = "Classify with LLM (Inkling)"
                self.assertTrue(next(b for b in ui.button if b.label == label).disabled)
                (week / "transcriptions/call_I.txt").write_text("example")
                (week / "csv/jan_27.csv").touch()
                ui.run()
                classify = next(b for b in ui.button if b.label == label)
                self.assertFalse(classify.disabled)
                with patch("front_door.december_llm.start") as start:
                    classify.click().run()
                    start.assert_called_once_with(week)
                self.assertFalse(ui.exception)

    def test_resume_publication_into_nonempty_week_folders(self):
        with tempfile.TemporaryDirectory() as temp:
            week = local_pipeline.create_week(Path(temp), "jan_27")
            pending = week / "pending-results"
            pending.mkdir()
            (pending / ".DS_Store").touch()
            (week / "normalized_audio/first.wav").touch()
            (week / "transcriptions/.DS_Store").touch()
            (week / "csv/other.csv").write_text("keep")
            for path in ("wav/second.wav", "transcripts/second.txt", "csv/jan_27.csv"):
                (pending / path).parent.mkdir()
                (pending / path).write_text("new")
            (pending / "transcripts/.DS_Store").write_text("staged metadata")
            with patch.object(local_pipeline.subprocess, "run") as transcribe:
                self.assertEqual(local_pipeline.run(week / "audio", week), 0)
                transcribe.assert_not_called()
            self.assertFalse(pending.exists())
            self.assertTrue((week / "normalized_audio/first.wav").exists())
            self.assertEqual((week / "csv/other.csv").read_text(), "keep")
            for path in ("normalized_audio/second.wav", "transcriptions/second.txt", "csv/jan_27.csv"):
                self.assertEqual((week / path).read_text(), "new")

    def test_successful_run_publishes_into_week_folders(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            week = local_pipeline.create_week(root, "jan_27")
            (root / "call.wav").write_bytes(bytes(70_000))
            (week / "progress.jsonl").write_text('["call.wav"]\n')
            (week / "audio/tiny.MP3").write_bytes(bytes(69_999))
            (week / "audio/notes.txt").touch()
            (week / "normalized_audio/.DS_Store").touch()
            (week / "transcriptions/call.txt").write_text("earlier result")
            def transcribe(command, cwd):
                self.assertFalse((week / "audio/tiny.MP3").exists())
                self.assertTrue((week / "audio/notes.txt").exists())
                staging = Path(command[7])
                self.assertEqual(Path(command[6]), week / "audio")
                (staging / "wav").mkdir()
                (staging / "wav/call.wav").touch()
                (staging / "transcripts").mkdir()
                (staging / "transcripts/call.txt").touch()
                (staging / "transcripts/transcriptions.csv").write_text("audio,status\ncall.wav,ok\n")
                from subprocess import CompletedProcess
                return CompletedProcess(command, 0)
            with patch.object(local_pipeline.subprocess, "run", side_effect=transcribe):
                with self.assertRaises(FileExistsError):
                    local_pipeline.run(root, week)
            self.assertTrue((week / "normalized_audio/.DS_Store").is_file())
            self.assertEqual((week / "transcriptions/call.txt").read_text(), "earlier result")
            self.assertFalse(local_pipeline.output_csv(week).exists())
            (week / "transcriptions/call.txt").write_text("")
            with patch.object(local_pipeline.subprocess, "run") as retry:
                self.assertEqual(local_pipeline.run(root, week), 0)
                retry.assert_not_called()
            self.assertFalse((week / "pending-results").exists())
            self.assertEqual((week / "audio/call.wav").read_bytes(), bytes(70_000))
            for path in ("normalized_audio/call.wav", "transcriptions/call.txt", "csv/jan_27.csv"):
                self.assertTrue((week / path).is_file())
