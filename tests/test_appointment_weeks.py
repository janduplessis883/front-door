import csv
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import app
from front_door.appointment_weeks import read_columns


class AppointmentWeeksTest(unittest.TestCase):
    def test_forms_load_update_and_append_live_layout(self):
        rows = [["jun_26", "nov_26"], *[["10", "20"] for _ in range(6)]]
        with patch.object(app, "review_spreadsheet") as book:
            sheet = book.return_value.worksheet.return_value
            sheet.get_all_values.side_effect = lambda: rows
            sheet.col_count = 26

            def update(cell, values):
                col = {"B1": 1, "C1": 2}[cell]
                for row, (value,) in zip(rows, values):
                    row[col:col + 1] = [str(value)]

            sheet.update.side_effect = update
            ui = AppTest.from_string("from app import render_true_appointments\nrender_true_appointments()").run()
            ui.selectbox[0].select("nov_26").run()
            self.assertEqual([field.value for field in ui.number_input], [20] * 6)
            ui.number_input[1].set_value(0)
            ui.button[0].click().run()
            self.assertEqual(rows[2], ["10", "0"])
            ui.selectbox[0].select("Create a week").run()
            ui.text_input[0].set_value("jan_27").run()
            for i, field in enumerate(ui.number_input):
                field.set_value(i)
            ui.button[0].click().run()
            self.assertEqual(ui.selectbox[0].value, "jan_27")
            self.assertEqual([row[-1] for row in rows], ["jan_27", "0", "1", "2", "3", "4", "5"])
            self.assertFalse(ui.exception)

    def test_labelled_csv_and_missing_count(self):
        with (app.DATA_DIR / "true_apppointments.csv").open(encoding="utf-8-sig") as file:
            rows = list(csv.reader(file))
        rows[-1].pop()
        offset, columns = read_columns(rows)
        self.assertEqual(offset, 1)
        self.assertEqual(columns["dec_26"], [551, 424, 369, 362, 10, None])
