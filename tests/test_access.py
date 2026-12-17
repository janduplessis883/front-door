import unittest

from streamlit.testing.v1 import AppTest


class AccessTest(unittest.TestCase):
    def test_pin_access(self):
        ui = AppTest.from_string("""
import streamlit as st
from app import require_pin
require_pin()
st.title("Protected")
""")
        ui.secrets["PIN"] = "0123"
        ui.run()
        self.assertEqual([title.value for title in ui.title], ["Secret Front-Door Project"])
        ui.text_input[0].input("123")
        ui.button[0].click().run()
        self.assertTrue(ui.error)
        self.assertEqual([title.value for title in ui.title], ["Secret Front-Door Project"])
        ui.text_input[0].input("0123")
        ui.button[0].click().run()
        self.assertEqual(ui.title[0].value, "Protected")
        self.assertFalse(ui.text_input)
        self.assertTrue(ui.run().title)

    def test_blank_pin_blocks_dashboard(self):
        ui = AppTest.from_file("../app.py")
        ui.secrets["PIN"] = ""
        ui.run()
        self.assertTrue(ui.error)
        self.assertFalse(ui.title)
        self.assertFalse(ui.sidebar.button)
