import importlib
import os
import sys

import pytest


def test_gradio_demo(assets, monkeypatch):
    pytest.importorskip('gradio')
    monkeypatch.setenv('MRAG_ASSETS_DIR', assets)
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'demo'))
    app = importlib.import_module('app')
    norm, md = app.ask('keralam puzha', True)
    assert norm == 'കേരളം പുഴ' and md.count('**[') == 3
    assert app.ask('   ', False) == ('', '')