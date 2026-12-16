"""Run with installed Streamlit dependencies; no live SegFormer download required."""
import importlib.util
from pathlib import Path
import unittest

@unittest.skipUnless(importlib.util.find_spec('streamlit'), 'Streamlit tidak terpasang')
class UITest(unittest.TestCase):
    def test_home_and_navigation(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=30).run()
        self.assertFalse(app.exception)
        for page in ['Prediksi','Evaluasi','About','Login','Home']:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception, page)
        self.assertNotIn('Admin',app.sidebar.radio[0].options)
        self.assertNotIn('Retraining',app.sidebar.radio[0].options)
