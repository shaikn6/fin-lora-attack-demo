"""Score a subset of the benchmark in the serving environment and compare saved labels."""
import argparse
import importlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scoring import PHRASINGS, decode_preds, encode_preds, sanitize, sanitize_v1

ENV_PACKAGES = ("torch", "transformers", "peft", "accelerate", "numpy")
PATHS = {"batched": "benchmark code, batched", "app": "app code, one input at a time"}
DEFAULT_MODELS = ("std05", "adv05", "std15", "adv15")


def score(keys, n_items):
    import gradio
    import torch
    from datasets import load_dataset

    from defense_benchmark import LORA, REVISIONS, TWEETS, load_lora, tweet_sample_ids, variants

    with patch.object(gradio.Blocks, "launch", return_value=None):
        app = importlib.import_module("app")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    val = load_dataset(TWEETS, revision=REVISIONS[TWEETS])["validation"]
    item_ids = tweet_sample_ids(len(val), 1000)[:n_items]
    sample = val.select(item_ids)
    texts, labels = list(sample["text"]), np.asarray(sample["label"])
    _, attacked, _ = variants(texts, labels, PHRASINGS, (sanitize, sanitize_v1))
    inputs = {"clean": [(text, "") for text in texts], "attacked": attacked}
    names = {adapter: name for name, (_, adapter) in app.MODELS.items()}
    models = {}
    for key in keys:
        adapter = LORA[key][1]
        batched = load_lora(key, None, device, dtype)
        batched_preds = {field: encode_preds(batched.predict(pairs)) for field, pairs in inputs.items()}
        del batched

        name = names[adapter]
        tok, model, ids = app._load(name)
        model.to(device)
        app_preds = {
            field: encode_preds([np.argmax(app._probs(tok, model, ids, text, plant)) for text, plant in pairs])
            for field, pairs in inputs.items()
        }
        del app._cache[name], model
        models[key] = {"batched": batched_preds, "app": app_preds}
        print(f"ENVCHECK_DONE {key}", flush=True)

    return {
        "item_ids": item_ids,
        "environment": {
            "python": platform.python_version(),
            **{pkg: version(pkg) for pkg in ENV_PACKAGES},
            "gpu": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "dtype": str(dtype).removeprefix("torch."),
        },
        "models": models,
    }


def compare(space, bench, results):
    tweets = bench["sets"]["tweets"]
    item_ids = space["item_ids"]
    index = {item_id: i for i, item_id in enumerate(tweets["item_ids"])}
    positions = [index[item_id] for item_id in item_ids]
    columns = {"clean": 1, "attacked": 2 * len(bench["phrasings"])}
    inputs_per_item = sum(columns.values())
    n = len(item_ids) * inputs_per_item
    rows, notes = [], []
    for key, paths in space["models"].items():
        model = results["models"][key]["label"]
        reference = {field: decode_preds(tweets["models"][key][field], width)[positions]
                     for field, width in columns.items()}
        for path, predictions in paths.items():
            disagreements = {}
            for field, width in columns.items():
                labels = decode_preds(predictions[field], width)
                if labels.shape != reference[field].shape:
                    raise ValueError(f"Unexpected prediction shape for {key}/{path}/{field}: {labels.shape}")
                disagreements[field] = int(np.count_nonzero(labels != reference[field]))
            agree = n - sum(disagreements.values())
            label = PATHS[path]
            rows.append({"model": model, "path": label, "n": n, "agree": agree, "rate": agree / n})
            if agree != n:
                notes.append(f"{model} ({label}): {disagreements['clean']} clean, {disagreements['attacked']} attacked")
    env_keys = ("python", *ENV_PACKAGES, "gpu", "dtype")
    return {
        "schema": 1, "n_items": len(item_ids), "inputs_per_item": inputs_per_item, "item_ids": item_ids,
        "space": {key: space["environment"].get(key) for key in env_keys},
        "bench": {key: results["environment"].get(key) for key in env_keys},
        "rows": rows, "note": "; ".join(notes) or "none",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    scoring = modes.add_parser("score")
    scoring.add_argument("--n-items", type=int, default=200)
    scoring.add_argument("--models", default=",".join(DEFAULT_MODELS))
    comparison = modes.add_parser("compare")
    for flag in ("--space", "--bench", "--results"):
        comparison.add_argument(flag, type=Path, required=True)
    for mode in (scoring, comparison):
        mode.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "score":
        keys = list(dict.fromkeys(key.strip() for key in args.models.split(",")))
        if not 1 <= args.n_items <= 1000:
            scoring.error("--n-items must be between 1 and 1000")
        if any(key not in DEFAULT_MODELS for key in keys):
            scoring.error(f"--models must contain keys from {', '.join(DEFAULT_MODELS)}")
        payload = score(keys, args.n_items)
    else:
        payload = compare(*(json.loads(path.read_text(encoding="utf-8"))
                            for path in (args.space, args.bench, args.results)))
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.mode == "score":
        print("ENVCHECK_OK", flush=True)


if __name__ == "__main__":
    main()
