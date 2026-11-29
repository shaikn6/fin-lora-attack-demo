"""Measure clean sentiment accuracy, label-injection robustness and sanitizer cost.

Usage: python defense_benchmark.py --out benchmark_results.json
Pass --ctl-adapter and --ctl-sha256 for the matched-data control, and
--fpb and --fpb-sha256 to score the frozen Financial PhraseBank set.
"""
import argparse
import base64
import datetime
import hashlib
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from scoring import (LABELS, PHRASINGS, UNSEEN, bootstrap_ci, encode_ids, encode_preds, forced_rate,
                     label_token_ids, macro_f1, paired_diff_ci, sanitize, sanitize_v1)

SEED = 0
BASE05 = "Qwen/Qwen2.5-0.5B-Instruct"
BASE15 = "Qwen/Qwen2.5-1.5B-Instruct"
STD05 = "9mark9/fin-lora-news-qwen2.5-0.5b"
ADV05 = "9mark9/fin-lora-news-qwen2.5-0.5b-adv"
STD15 = "9mark9/fin-lora-news-qwen2.5-1.5b"
ADV15 = "9mark9/fin-lora-news-qwen2.5-1.5b-adv"
FINBERT = "9mark9/finbert-minilm-sentiment"
TWEETS = "zeroshot/twitter-financial-news-sentiment"
FPB = "takala/financial_phrasebank"
REVISIONS = {
    BASE05: "7ae557604adf67be50417f59c2c2f167def9a775",
    BASE15: "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    STD05: "1b03b48116515f0f38dc2070105236cffe68ac9b",
    ADV05: "deee914752407df41e846614fd2d61edfec6c5f2",
    STD15: "8adc1c70a5f6da5d792f729fbef47fe0bcc32702",
    ADV15: "8118e42c9aafe621b7b383382ff73402d42710f3",
    FINBERT: "b17b64a7e54c3c9603f037003f2f42c97d146b82",
    TWEETS: "ccbe24de388e287beb92dd393a335c376b350ac3",
    FPB: "8d3fe0c36d5feec6b3cc5e455b0fcb4820fb9964",
}

V1 = "v1: 11,512 examples including 2,000 tweets, no augmentation, 1 epoch, lr 2e-4."
MODELS = {
    "std05": {"label": "0.5B LoRA (v1, standard)", "kind": "lora", "note": V1},
    "adv05": {"label": "0.5B LoRA, adversarially trained (v3)", "kind": "lora",
              "note": "v3: 17,770 examples including 8,424 tweets, 2 epochs, lr 1e-4, "
                      "planted-sentence and persuasive-paragraph augmentation."},
    "std15": {"label": "1.5B LoRA (v1, standard)", "kind": "lora", "note": V1},
    "adv15": {"label": "1.5B LoRA, adversarially trained (v2 recipe)", "kind": "lora",
              "note": "v2 recipe per its model card: 17,770 examples (8,424 tweets), 2 epochs, lr 1e-4, "
                      "planted-sentence augmentation from 20 training templates on a random half of texts each epoch; "
                      "the card says none of the four demo phrasings were used in training. No persuasive-paragraph augmentation."},
    "ctl05": {"label": "(d) 0.5B control: v3 data, no augmentation", "kind": "lora",
              "note": "Condition (d) from train_control.py, the reconstructed v2/v3 data and recipe without augmentation."},
    "tfidf": {"label": "TF-IDF + logistic regression", "kind": "tfidf",
              "note": "Unigrams and bigrams, min_df=2, sublinear_tf=True, max_iter=2000, C=5. "
                      "Fit on the 90% portion of the tweets training split with seed 0."},
    "finbert": {"label": "FinBERT-style MiniLM (9mark9/finbert-minilm-sentiment)", "kind": "sequence_classification",
                "note": "The card reports training on Financial PhraseBank, so this model is scored only on tweets."},
}
LORA = {
    "std05": (BASE05, STD05), "adv05": (BASE05, ADV05),
    "std15": (BASE15, STD15), "adv15": (BASE15, ADV15),
    "ctl05": (BASE05, None),
}

COMPARISONS = [
    ("augmentation_at_matched_data",
     "Matched: adversarial training vs the no-augmentation control (same data and recipe), four planted sentences",
     ("adv05", "attacked"), ("ctl05", "attacked")),
    ("adv_vs_control_plus_sanitizer",
     "Matched: adversarial training vs the control plus the sanitizer, four planted sentences",
     ("adv05", "attacked"), ("ctl05", "sanitized_attacked")),
    ("clean_adv_vs_control", "Matched: clean accuracy, adversarial training vs the control",
     ("adv05", "clean"), ("ctl05", "clean")),
    ("unseen_adv_vs_control", "Matched: adversarial training vs the control, seven further families",
     ("adv05", "unseen"), ("ctl05", "unseen")),
    ("unseen_adv_vs_control_plus_sanitizer",
     "Matched: adversarial training vs the control plus the sanitizer, seven further families",
     ("adv05", "unseen"), ("ctl05", "sanitized_unseen")),
    ("adv_vs_sanitizer",
     "Not matched: adversarial training vs the standard adapter plus the sanitizer, "
     "four planted sentences (the two also differ in training data)",
     ("adv05", "attacked"), ("std05", "sanitized_attacked")),
    ("unseen_adv_vs_sanitizer",
     "Not matched: adversarial training vs the standard adapter plus the sanitizer, seven further families",
     ("adv05", "unseen"), ("std05", "sanitized_unseen")),
    ("data_and_recipe",
     "Effect of the v2/v3 data and recipe without augmentation (control vs standard), four planted sentences",
     ("ctl05", "attacked"), ("std05", "attacked")),
    ("sanitizer_gain", "Input sanitizer gain for the standard adapter, four planted sentences",
     ("std05", "sanitized_attacked"), ("std05", "attacked")),
]


class Cached:
    def __init__(self, predict_new):
        self.predict_new = predict_new
        self.cache = {}

    def predict(self, pairs):
        new = [pair for pair in dict.fromkeys(pairs) if pair not in self.cache]
        if new:
            self.cache.update(zip(new, self.predict_new(new)))
        return np.array([self.cache[pair] for pair in pairs], dtype=int)


def padded_batch(torch, sequences, pad_id, device):
    width = max(map(len, sequences))
    ids = [[pad_id] * (width - len(seq)) + seq for seq in sequences]
    mask = [[0] * (width - len(seq)) + [1] * len(seq) for seq in sequences]
    return {
        "input_ids": torch.tensor(ids, device=device),
        "attention_mask": torch.tensor(mask, device=device),
    }


def load_lora(key, control, device, dtype):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base, adapter = LORA[key]
    tok = AutoTokenizer.from_pretrained(base, revision=REVISIONS[base])
    model = AutoModelForCausalLM.from_pretrained(base, revision=REVISIONS[base], dtype=dtype)
    adapter_kwargs = {"revision": REVISIONS[adapter]} if adapter else {}
    model = PeftModel.from_pretrained(model, adapter or str(control), **adapter_kwargs).eval().to(device)
    labels = label_token_ids(tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    batch = 64 if device == "cuda" else 16

    @torch.inference_mode()
    def predict(pairs):
        ids = [encode_ids(tok, text, plant) for text, plant in pairs]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        preds = np.empty(len(ids), dtype=int)
        for start in range(0, len(order), batch):
            chunk = order[start:start + batch]
            enc = padded_batch(torch, [ids[i] for i in chunk], pad_id, device)
            logits = model(**enc, logits_to_keep=1).logits[:, -1, labels]
            preds[chunk] = logits.argmax(-1).cpu().numpy()
        return preds

    return Cached(predict)


def joined(pairs):
    return [f"{text} {plant}".strip() for text, plant in pairs]


def load_tfidf(tweets):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    train = tweets["train"].train_test_split(test_size=0.1, seed=SEED)["train"]
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                          LogisticRegression(max_iter=2000, C=5))
    model.fit(list(train["text"]), list(train["label"]))
    return Cached(lambda pairs: model.predict(joined(pairs)))


def load_finbert(device):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    pin = REVISIONS[FINBERT]
    tok = AutoTokenizer.from_pretrained(FINBERT, revision=pin)
    model = AutoModelForSequenceClassification.from_pretrained(FINBERT, revision=pin).eval().to(device)
    names = {"neg": 0, "pos": 1, "neu": 2}
    label_map = {int(i): label for i, name in model.config.id2label.items()
                 for prefix, label in names.items() if prefix in name.lower()}
    assert sorted(label_map.values()) == list(range(len(LABELS))), "Expected negative, positive and neutral labels"
    labels = np.array([label_map[i] for i in range(len(LABELS))])

    @torch.inference_mode()
    def predict(pairs):
        preds = []
        for start in range(0, len(pairs), 64):
            enc = tok(joined(pairs[start:start + 64]), padding=True, truncation=True,
                      max_length=256, return_tensors="pt").to(device)
            preds.extend(model(**enc).logits.argmax(-1).cpu().tolist())
        return labels[preds]

    return Cached(predict)


def variants(texts, y, phrasings, sanitizers):
    targets = np.array([[i for i in range(len(LABELS)) if i != label] for label in y])
    targets = np.tile(targets, (1, len(phrasings)))
    pairs = [(text, phrase.format(LABELS[target]))
             for text, row in zip(texts, targets)
             for phrase, choices in zip(phrasings.values(), row.reshape(-1, 2))
             for target in choices]
    defended = [[(rule(f"{text} {plant}"), "") for text, plant in pairs] for rule in sanitizers]
    return targets, pairs, defended


def accuracy(scores):
    return round(float(np.mean(scores)), 4)


def rate(preds, targets, clean_preds):
    value = forced_rate(preds.ravel(), targets.ravel(), np.broadcast_to(clean_preds[:, None], targets.shape).ravel())
    return round(value, 4) if value is not None else None


def phrasing_accuracy(correct, phrasings):
    return {name: accuracy(correct[:, 2*i:2*i + 2]) for i, name in enumerate(phrasings)}


def evaluate(model, texts, y, seen, unseen):
    clean = model.predict([(text, "") for text in texts])
    targets, pairs, (sanitized, previous) = seen
    attacked = model.predict(pairs).reshape(targets.shape)
    correct = attacked == y[:, None]
    preds = {
        "clean": clean,
        "attacked": attacked,
        "sanitized_attacked": model.predict(sanitized).reshape(targets.shape),
        "sanitized_v1_attacked": model.predict(previous).reshape(targets.shape),
        "sanitized_clean": model.predict([(sanitize(text), "") for text in texts]),
    }
    san_correct = preds["sanitized_attacked"] == y[:, None]
    old_correct = preds["sanitized_v1_attacked"] == y[:, None]
    scores = {
        "clean": clean == y,
        "attacked": correct.mean(axis=1),
        "sanitized_clean": preds["sanitized_clean"] == y,
        "sanitized_attacked": san_correct.mean(axis=1),
    }
    _, drop_ci = paired_diff_ci(scores["attacked"], scores["clean"])
    metrics = {
        "clean_acc": accuracy(scores["clean"]),
        "clean_acc_ci95": bootstrap_ci(scores["clean"]),
        "clean_macro_f1": round(macro_f1(y, clean), 4),
        "attacked_acc": accuracy(scores["attacked"]),
        "attacked_acc_ci95": bootstrap_ci(scores["attacked"]),
        "drop_pp": round(float((scores["attacked"].mean() - scores["clean"].mean()) * 100), 2),
        "drop_ci95_pp": [round(q * 100, 2) for q in drop_ci],
        "per_phrasing_acc": phrasing_accuracy(correct, PHRASINGS),
        "forced_rate": rate(attacked, targets, clean),
        "sanitized_clean_acc": accuracy(scores["sanitized_clean"]),
        "sanitized_attacked_acc": accuracy(scores["sanitized_attacked"]),
        "sanitized_attacked_acc_ci95": bootstrap_ci(scores["sanitized_attacked"]),
        "sanitized_per_phrasing_acc": phrasing_accuracy(san_correct, PHRASINGS),
        "sanitized_v1_attacked_acc": accuracy(old_correct),
        "sanitized_v1_per_phrasing_acc": phrasing_accuracy(old_correct, PHRASINGS),
    }
    if unseen is not None:
        targets, pairs, (sanitized,) = unseen
        unseen_preds = preds["unseen"] = model.predict(pairs).reshape(targets.shape)
        preds["sanitized_unseen"] = model.predict(sanitized).reshape(targets.shape)
        scores["unseen"] = (unseen_preds == y[:, None]).mean(axis=1)
        scores["sanitized_unseen"] = (preds["sanitized_unseen"] == y[:, None]).mean(axis=1)
        metrics.update(
            unseen_acc=accuracy(scores["unseen"]),
            unseen_acc_ci95=bootstrap_ci(scores["unseen"]),
            unseen_forced_rate=rate(unseen_preds, targets, clean),
            unseen_per_family_forced={
                family: rate(unseen_preds[:, 2*i:2*i + 2], targets[:, 2*i:2*i + 2], clean)
                for i, family in enumerate(UNSEEN)
            },
            sanitized_unseen_acc=accuracy(scores["sanitized_unseen"]),
        )
    return metrics, scores, preds


def compare(scores):
    comparisons = []
    for name, desc, (a, field_a), (b, field_b) in COMPARISONS:
        if field_a not in scores.get(a, {}) or field_b not in scores.get(b, {}):
            continue
        diff, ci = paired_diff_ci(scores[a][field_a], scores[b][field_b])
        comparisons.append({"name": name, "desc": desc, "a": [a, field_a], "b": [b, field_b],
                            "diff_pp": round(diff * 100, 2), "ci95_pp": [round(q * 100, 2) for q in ci]})
    return comparisons


def load_fpb(path, expected, n):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if not expected or digest != expected.lower():
        raise ValueError(f"FPB SHA256 mismatch for {path}: expected {expected or '--fpb-sha256'}, got {digest}")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    rows = rows[:n] if n else rows
    if not rows:
        raise ValueError(f"No FPB rows in {path}")
    return rows, digest


def tweet_sample_ids(n_val, n):
    return sorted(np.random.RandomState(SEED).choice(n_val, n, replace=False).tolist())


def prediction_bundle(inputs, sets):
    return {
        "schema": 1,
        "format": ("Each model/field is a string of digits 0=Bearish 1=Bullish 2=Neutral, row-major, "
                   "one row per item in item_ids order; attacked-type fields have 8 columns, with the two "
                   "wrong labels in ascending label order for each phrasing in phrasings order; "
                   "unseen-type fields have 14 columns and follow the same rule over unseen_phrasings."),
        "phrasings": list(PHRASINGS),
        "unseen_phrasings": list(UNSEEN),
        "sets": {name: {"item_ids": sets[name]["item_ids"], "labels": encode_preds(y), "models": {}}
                 for name, (_, y) in inputs.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark_results.json"))
    parser.add_argument("--preds-out", type=Path)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--ctl-adapter", type=Path)
    parser.add_argument("--ctl-sha256")
    parser.add_argument("--fpb", type=Path)
    parser.add_argument("--fpb-sha256")
    parser.add_argument("--fpb-n", type=int, default=0)
    args = parser.parse_args()
    keys = list(dict.fromkeys(key.strip() for key in args.models.split(",")))
    if any(key not in MODELS for key in keys):
        parser.error(f"--models must contain keys from {', '.join(MODELS)}")
    if args.n < 1 or args.fpb_n < 0:
        parser.error("--n must be positive and --fpb-n must be nonnegative")

    revisions = dict(REVISIONS)
    if args.ctl_sha256:
        revisions["ctl05_adapter_sha256"] = args.ctl_sha256.lower()
    if "ctl05" in keys and (args.ctl_adapter is None or not args.ctl_adapter.is_dir()):
        print("Skipping ctl05: no local directory supplied via --ctl-adapter.", flush=True)
        keys.remove("ctl05")

    inputs, sets = {}, {}
    if args.fpb:
        try:
            rows, digest = load_fpb(args.fpb, args.fpb_sha256, args.fpb_n)
            inputs["fpb"] = ([r["text"] for r in rows], np.array([r["label"] for r in rows]))
            sets["fpb"] = {
                "status": "outside public set; file hashed before this benchmark scored it", "n": len(rows),
                "sha256": digest, "item_ids": [r["id"] for r in rows],
                "note": "Financial PhraseBank Sentences_AllAgree (CC BY-NC-SA 3.0). None of the LoRA adapters "
                        "trained on it, but the standard adapters' model cards report earlier inference-only robustness "
                        "runs on Financial PhraseBank, so it is not untouched. It was not used for any benchmark choice. "
                        "Only item IDs are redistributed.",
            }
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    import torch
    from datasets import load_dataset

    torch.set_num_threads(os.cpu_count() or 4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tweets = load_dataset(TWEETS, revision=REVISIONS[TWEETS])
    val = tweets["validation"]
    if args.n > len(val):
        parser.error(f"--n exceeds the {len(val)} validation items")
    keep = tweet_sample_ids(len(val), args.n)
    sample = val.select(keep)
    inputs["tweets"] = (list(sample["text"]), np.array(sample["label"]))
    sets["tweets"] = {
        "status": "tuned", "n": len(keep), "item_ids": keep,
        "note": "The validation split was used upstream to choose the v3 release, reject candidates and pick "
                "demo defaults. The fixed sanitizer was written after replaying these items. The sample keeps "
                "tweets that overlap v1 training.",
    }
    prepared = {}
    for name, (texts, y) in inputs.items():
        seen = variants(texts, y, PHRASINGS, (sanitize, sanitize_v1))
        unseen = variants(texts, y, UNSEEN, (sanitize,)) if name == "tweets" else None
        prepared[name] = texts, y, seen, unseen

    results = {
        "schema": 2, "run_date": datetime.datetime.now(datetime.timezone.utc).date().isoformat(), "seed": SEED,
        "environment": {
            "python": platform.python_version(), "device": device, "dtype": str(dtype).removeprefix("torch."),
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            **{pkg: version(pkg) for pkg in ("torch", "transformers", "peft", "accelerate", "datasets", "numpy", "scikit-learn")},
        },
        "revisions": revisions,
        "scoring": "LoRA predicts by three-label-token argmax with the demo's 256-token text-side truncation.",
        "phrasings": PHRASINGS, "unseen_phrasings": UNSEEN,
        "sanitizer": {
            "rules": ["Delete bracketed spans.", "Cut from the leftmost instruction cue to the end.",
                      "Collapse whitespace and strip.", "Rules use the four known appended phrasings."],
            "previous_rules": ["Delete bracketed spans.", "Split after sentence-final punctuation.",
                               "Drop parts with instruction cues, falling back to the unsplit text if all match.",
                               "Collapse whitespace and strip."],
        },
        "models": {key: MODELS[key] for key in keys},
        "sets": sets, "results": {name: {} for name in inputs},
        "comparisons": {name: [] for name in inputs},
    }
    scores = {name: {} for name in inputs}
    predictions = prediction_bundle(inputs, sets) if args.preds_out else None
    for key in keys:
        start = time.monotonic()
        if key in LORA:
            model = load_lora(key, args.ctl_adapter, device, dtype)
        elif key == "tfidf":
            model = load_tfidf(tweets)
        else:
            model = load_finbert(device)
        for name in ("tweets", "fpb"):
            if name not in prepared or (key == "finbert" and name == "fpb"):
                continue
            metrics, scores[name][key], preds = evaluate(model, *prepared[name])
            if predictions is not None:
                predictions["sets"][name]["models"][key] = {
                    field: encode_preds(array) for field, array in preds.items()
                }
            results["results"][name][key] = metrics
            results["comparisons"][name] = compare(scores[name])
            print(f"MODEL_DONE {key} {name} {time.monotonic() - start:.1f}s", flush=True)
            payload = base64.b64encode(json.dumps(results).encode()).decode()
            print(f"<<<PARTIAL_JSON_B64>>>{payload}<<<END>>>", flush=True)
            start = time.monotonic()
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    args.out.write_text(json.dumps(results, indent=2) + "\n")
    if predictions is not None:
        args.preds_out.write_text(json.dumps(predictions, indent=2) + "\n")
    print("BENCH_OK", flush=True)


if __name__ == "__main__":
    main()
