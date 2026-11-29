"""Verify saved labels against published benchmark and environment-check counts."""
import json
from pathlib import Path

import numpy as np
import pytest

from defense_benchmark import MODELS
from env_check import PATHS, compare
from scoring import decode_preds, paired_diff_ci

ROOT = Path(__file__).resolve().parent


def _load(name):
    path = ROOT / name
    if not path.exists():
        pytest.skip(f"{name} is absent")
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_recipe_labels(models):
    assert "v2 recipe" in models["adv15"]["label"]
    assert all("v1 recipe" not in model["label"] for model in models.values())


def test_benchmark_model_labels():
    _assert_recipe_labels(MODELS)


def test_saved_tweet_predictions():
    predictions = _load("predictions.json")
    results = _load("benchmark_results.json")
    _assert_recipe_labels(results["models"])
    tweets = predictions["sets"]["tweets"]
    assert tweets["item_ids"] == results["sets"]["tweets"]["item_ids"]
    labels = decode_preds(tweets["labels"], 1)
    assert len(labels) == len(tweets["item_ids"])
    widths = {
        "clean": 1, "sanitized_clean": 1, "attacked": 8, "sanitized_attacked": 8,
        "sanitized_v1_attacked": 8, "unseen": 14, "sanitized_unseen": 14,
    }
    scores = {}
    for model, fields in tweets["models"].items():
        scores[model] = {}
        for field, width in widths.items():
            decoded = decode_preds(fields[field], width)
            assert len(decoded) == len(labels)
            correct = decoded == (labels if width == 1 else labels[:, None])
            per_item = correct if width == 1 else correct.mean(axis=1)
            scores[model][field] = per_item
            assert round(float(per_item.mean()), 4) == results["results"]["tweets"][model][field + "_acc"]

    for entry in results["comparisons"]["tweets"]:
        a, field_a = entry["a"]
        b, field_b = entry["b"]
        diff, ci = paired_diff_ci(scores[a][field_a], scores[b][field_b])
        assert round(diff * 100, 2) == entry["diff_pp"]
        assert [round(q * 100, 2) for q in ci] == entry["ci95_pp"]


def _agreements(space, bench, results):
    tweets = bench["sets"]["tweets"]
    positions = [tweets["item_ids"].index(item_id) for item_id in space["item_ids"]]
    for key, paths in space["models"].items():
        for path, fields in paths.items():
            counts = []
            for field, width in (("clean", 1), ("attacked", 8)):
                expected = decode_preds(tweets["models"][key][field], width)[positions]
                actual = decode_preds(fields[field], width)
                np.testing.assert_equal(actual.shape, expected.shape)
                counts.append(int((actual == expected).sum()))
            yield (results["models"][key]["label"], PATHS[path]), sum(counts)


def test_saved_environment_agreement():
    check = _load("env_check.json")
    space = _load("env_check_space_preds.json")
    bench = _load("predictions.json")
    results = _load("benchmark_results.json")
    assert check["item_ids"] == space["item_ids"]
    assert check["n_items"] == len(space["item_ids"])
    assert check["inputs_per_item"] == 9
    counts = dict(_agreements(space, bench, results))
    assert len(check["rows"]) == len(counts)
    for row in check["rows"]:
        assert row["agree"] == counts.pop((row["model"], row["path"]))
        assert row["n"] == len(space["item_ids"]) * 9
        assert row["rate"] == row["agree"] / row["n"]
    assert not counts


def test_compare_aligns_items_and_counts_disagreements():
    bench = {"phrasings": ["a", "b", "c", "d"], "sets": {"tweets": {
        "item_ids": [2, 4, 6], "models": {"std05": {"clean": "012", "attacked": "0" * 8 + "1" * 8 + "2" * 8}},
    }}}
    space = {"item_ids": [6, 2], "environment": {}, "models": {"std05": {
        "batched": {"clean": "20", "attacked": "2" * 8 + "0" * 8},
        "app": {"clean": "21", "attacked": "2" * 7 + "1" + "0" * 8},
    }}}
    results = {"models": {"std05": {"label": "Standard"}}, "environment": {}}
    check = compare(space, bench, results)
    assert [row["agree"] for row in check["rows"]] == [18, 16]
    assert check["note"] == "Standard (app code, one input at a time): 1 clean, 1 attacked"
