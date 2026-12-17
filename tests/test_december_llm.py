import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from front_door import december_llm


class DecemberInklingTest(unittest.TestCase):
    def test_reuses_successful_records_and_retries_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "jan_27"
            source = folder / "transcriptions"
            source.mkdir(parents=True)
            for name in ("a.txt", "b.txt"):
                (source / name).write_text("example")
            statuses = iter(["ok", "invalid_output", "ok"])

            def classify(path, client):
                row = dict.fromkeys(december_llm.classify_llm.COLUMNS)
                row.update(audio=path.stem, status=next(statuses))
                return row

            with patch.object(december_llm.classify_llm, "local_client"), patch.object(
                december_llm.classify_llm, "classify_file", side_effect=classify
            ) as classifier:
                self.assertEqual(december_llm.run(folder), 1)
                self.assertEqual(december_llm.run(folder), 0)
                self.assertEqual([args.args[0].name for args in classifier.call_args_list],
                                 ["a.txt", "b.txt", "b.txt"])
            frame = pd.read_csv(folder / "csv" / "jan_27_inkling_classifications.csv")
            self.assertEqual(frame.status.tolist(), ["ok", "ok"])
            self.assertEqual(december_llm.snapshot(folder), {"a.txt": "ok", "b.txt": "ok"})
