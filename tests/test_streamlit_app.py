"""Tests for Streamlit application syntax and runtime page rendering."""

from __future__ import annotations

import ast
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_pages_parse_cleanly():
    app_dir = Path(__file__).resolve().parents[1] / "app"
    py_files = [app_dir / "Home.py"] + sorted((app_dir / "pages").glob("*.py"))
    assert len(py_files) == 7
    for p in py_files:
        source = p.read_text(encoding="utf-8")
        ast.parse(source, filename=str(p))


def test_streamlit_home_and_prediction_render():
    app_dir = Path(__file__).resolve().parents[1] / "app"
    at_home = AppTest.from_file(str(app_dir / "Home.py"), default_timeout=15)
    at_home.run()
    assert not at_home.exception

    at_pred = AppTest.from_file(str(app_dir / "pages" / "4_Resistance_Prediction.py"), default_timeout=15)
    at_pred.run()
    assert not at_pred.exception
