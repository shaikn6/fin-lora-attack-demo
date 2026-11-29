"""Shared pytest fixtures."""
import importlib

import pytest


@pytest.fixture
def app(monkeypatch):
    for module in ("torch", "transformers", "gradio", "peft", "spaces"):
        pytest.importorskip(module)
    import gradio

    monkeypatch.setattr(gradio.Blocks, "launch", lambda *args, **kwargs: None)
    return importlib.import_module("app")
