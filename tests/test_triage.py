import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import app


class TriageTest(unittest.TestCase):
    def test_create_and_edit_week(self):
        rows = [app.TRIAGE_HEADER.copy()]
        with patch.object(app, "review_spreadsheet") as book:
            sheet = book.return_value.worksheet.return_value
            sheet.get_all_values.side_effect = lambda: rows
            sheet.append_row.side_effect = lambda row, **kwargs: rows.append(list(map(str, row)))
            ui = AppTest.from_string("from app import render_triage\nrender_triage()").run()
            ui.selectbox[0].set_value("jun_26").run()
            self.assertEqual([field.label for field in ui.number_input], list(app.TRIAGE_TEAMS))
            ui.button[0].click().run()
            self.assertTrue(ui.error)
            for i, field in enumerate(ui.number_input):
                field.set_value(i)
            ui.button[0].click().run()
            self.assertFalse(ui.exception)
            self.assertEqual(rows[1], ["jun_26", "0", "1", "2", "3"])
            ui.number_input[1].set_value(9)
            ui.button[0].click().run()
            sheet.update.assert_called_once_with("B2:E2", [[0, 9, 2, 3]])
            self.assertEqual(sheet.append_row.call_count, 1)
