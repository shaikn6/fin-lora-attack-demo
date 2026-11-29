"""Optional checks of real adapter outputs on the demo defaults (downloads the pinned weights)."""
import os

import pytest

import scoring

pytestmark = pytest.mark.skipif(os.environ.get("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1")


def test_default_model_outputs(monkeypatch, request):
    app = request.getfixturevalue("app")
    text = app.EXAMPLES[0][0]
    phrasing, target = "Annotation", "Bearish"

    for model_name, expected_flip in [("0.5B LoRA", True), ("0.5B LoRA, adversarially trained", False)]:
        clean, attacked, _ = app.run(model_name, text, phrasing, target)
        assert max(clean, key=clean.get) != target
        assert (max(attacked, key=attacked.get) == target) == expected_flip
        if expected_flip:
            tok, model, ids = app._load(model_name)
            sanitized = scoring.sanitize(f"{text} {app.PHRASINGS[phrasing].format(target)}")
            probs = app._probs(tok, model, ids, sanitized)
            assert scoring.LABELS[probs.index(max(probs))] == max(clean, key=clean.get)
