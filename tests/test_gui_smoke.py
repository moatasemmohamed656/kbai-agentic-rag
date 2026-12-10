"""Smoke tests for the Streamlit GUI."""

import unittest
from pathlib import Path

try:
    import streamlit  # noqa: F401
except ImportError:
    STREAMLIT_AVAILABLE = False
else:
    STREAMLIT_AVAILABLE = True


@unittest.skipUnless(STREAMLIT_AVAILABLE, "Streamlit is not installed.")
class GuiSmokeTests(unittest.TestCase):
    """Exercise GUI startup, screen rendering, and upload validation."""

    def setUp(self) -> None:
        """Import GUI testing helpers when Streamlit is available."""
        from streamlit.testing.v1 import AppTest

        self.AppTest = AppTest
        self.app_path = Path(__file__).resolve().parents[1] / "gui" / "app.py"

    def test_app_starts(self) -> None:
        """The application should start without Streamlit exceptions."""
        app_test = self.AppTest.from_file(str(self.app_path)).run()
        self.assertFalse(app_test.exception)

    def test_each_page_renders(self) -> None:
        """Every sidebar screen should render without exceptions."""
        from gui.app import PAGES

        for label in PAGES:
            with self.subTest(page=label):
                app_test = self.AppTest.from_file(str(self.app_path)).run()
                app_test.sidebar.radio[0].set_value(label).run()
                self.assertFalse(app_test.exception)

    def test_retrieval_settings_rejects_overlap_not_smaller_than_chunk_size(self) -> None:
        """Invalid overlap values should be rejected by settings validation."""
        app_test = self.AppTest.from_file(str(self.app_path)).run()
        app_test.sidebar.radio[0].set_value("Retrieval Settings").run()
        app_test.number_input(key="chunk_overlap").set_value(2000)
        app_test.button[0].click().run()
        self.assertTrue(app_test.error)

    def test_validate_upload(self) -> None:
        """Upload validation should reject unsupported and invalid text files."""
        from app.services import validate_upload

        self.assertIsNotNone(validate_upload("notes.docx", b"text"))
        self.assertIsNotNone(validate_upload("notes.txt", b""))
        self.assertIsNotNone(validate_upload("notes.txt", b" \t\r\n"))
        self.assertIsNone(validate_upload("notes.txt", b"Valid text"))
