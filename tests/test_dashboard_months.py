import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import app


class DashboardMonthsTest(unittest.TestCase):
    def test_data_folder_december_classifications_are_discovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            data.mkdir()
            december = data / "dec_classification_results.csv"
            december.touch()

            self.assertEqual(app.dashboard_sources(Path(tmp) / "front-door-data", data)["dec_26"], december)

    def test_empty_month_folder_does_not_hide_data_folder_classifications(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            data.mkdir()
            november = data / "nov_classification_results.csv"
            november.touch()
            (Path(tmp) / "front-door-data/nov_26/csv").mkdir(parents=True)

            self.assertEqual(app.dashboard_sources(Path(tmp) / "front-door-data", data)["nov_26"], november)

    def test_folder_discovery_and_month_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "repo/data"
            data.mkdir(parents=True)
            root = Path(tmp) / "front-door-data"
            for week in ("dec_26", "jan_27", "feb_27"):
                folder = root / week / "csv"
                folder.mkdir(parents=True)
                (folder / f"{week}.csv").write_text("audio,status,text\na,ok,example\n")
                if week != "feb_27":
                    (folder / f"{week}_inkling_classifications.csv").write_text(
                        "audio,status,confidence,presenting_complaint,clinical_urgency,appropriate_destination,intent\n"
                        "a,ok,0.8,other,routine,routine GP,unknown\n"
                    )
            with patch.object(app, "DATA_DIR", data), patch.object(
                app, "dashboard_appointment_counts", return_value=({"jan_27": [8, 5, 10, 7, 3, 2]}, "test worksheet")
            ):
                ui = AppTest.from_string("from app import render_dashboard\nrender_dashboard(True)").run()
                self.assertFalse(ui.exception)
                self.assertEqual(ui.multiselect[0].value, ["dec_26", "jan_27", "feb_27"])
                self.assertEqual(len(ui.metric), 2)
                self.assertIn("February 2027", ui.info[0].value)
                ui.multiselect[0].set_value(["jan_27"]).run()
                self.assertFalse(ui.exception)
                self.assertEqual([m.label for m in ui.metric], ["January 2027 calls"])
                charts = ui.get("echarts_chart")
                self.assertEqual(len(charts), 7)
                for chart, demand, actual in zip(charts[4:6], (1, 0), (7, 5)):
                    option = json.loads(chart.proto.spec)
                    gp = option["yAxis"]["data"].index("GP")
                    self.assertEqual(option["series"][1]["name"], "January 2027 — Actual")
                    self.assertEqual(option["series"][0]["data"][gp], demand)
                    self.assertEqual(option["series"][1]["data"][gp], actual)
                ui.multiselect[0].set_value([]).run()
                self.assertFalse(ui.exception)
                self.assertEqual(len(ui.get("echarts_chart")), 0)
