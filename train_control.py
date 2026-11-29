"""Train condition (d), a 0.5B LoRA control without attack augmentation.

This reconstructs the published v2/v3 recipe from the 0.5B-adv card. The
training code is unpublished, and the exact 150-headline dev draw, chunking
and deduplication order may differ. Use the tweets, headlines and news mix
with dev/test overlap removed, rank-16 LoRA, two epochs, batch size 16,
AdamW at 1e-4 with a one-cycle schedule, and three-label-token cross-entropy.
Omit all planted and persuasive augmentation so (c) versus (d) separates
adversarial training from the extra data.

Usage: python train_control.py --out adapters/ctl05
"""
import argparse
import json
import platform
import re
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from defense_benchmark import BASE05, TWEETS, REVISIONS as BENCH_REVISIONS, padded_batch
from scoring import MAX_LEN, PROMPT, encode_ids, label_token_ids

HEADLINES = "Jean-Baptiste/financial_news_sentiment"
NEWS = "NOSIBLE/financial-sentiment"
REVISIONS = {
    BASE05: BENCH_REVISIONS[BASE05],
    TWEETS: BENCH_REVISIONS[TWEETS],
    HEADLINES: "547fa98342d2c80734a1c841dbf3de2cfcaaab95",
    NEWS: "9bd8206a729ccd64fa259f0368f0b4025bb472af",
}
HEADLINE_LABELS = {0: 0, 2: 1, 1: 2}
NOSIBLE_LABELS = {"negative": 0, "positive": 1, "neutral": 2}
WINDOW = 6


def _norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def nosible(jb, seed=0, n_test=2000, n_dev=1000, n_train=8000):
    from datasets import load_dataset

    d = load_dataset(NEWS, revision=REVISIONS[NEWS])["train"]
    norm = [_norm(t) for t in d["text"]]
    seen, keep = set(), []
    for i, k in enumerate(n[:200] for n in norm):
        if k not in seen:
            seen.add(k)
            keep.append(i)
    manual = [_norm(t).split() for sp in ("train", "test") for t in jb[sp]["title"]]
    heads = {" ".join(w[:WINDOW]) for w in manual if len(w) >= WINDOW}
    clean = []
    for i in keep:
        words = norm[i].split()
        if not any(" ".join(words[j:j + WINDOW]) in heads for j in range(len(words) - WINDOW + 1)):
            clean.append(i)
    d = d.select(clean).shuffle(seed=seed)
    d = d.map(lambda r: {"y": NOSIBLE_LABELS[r["label"]]}, remove_columns=["label"]).rename_column("y", "label")
    test, dev = d.select(range(n_test)), d.select(range(n_test, n_test + n_dev))
    train = d.select(range(n_test + n_dev, n_test + n_dev + n_train))
    return train, dev, test


def text_key(text):
    return _norm(re.sub(r"https?://\S+", " ", text.lower()))


def load_training_pool():
    from datasets import load_dataset

    tweets = load_dataset(TWEETS, revision=REVISIONS[TWEETS])
    tweet_split = tweets["train"].train_test_split(test_size=0.1, seed=0)

    jb = load_dataset(HEADLINES, revision=REVISIONS[HEADLINES])
    headline_train = jb["train"]
    order = np.random.default_rng(0).permutation(len(headline_train))
    headline_dev = headline_train.select(order[:150])
    headline_pool = headline_train.select(order[150:])
    news_pool, news_dev, news_test = nosible(jb)

    held_out = [tweet_split["test"]["text"], tweets["validation"]["text"],
                headline_dev["title"], jb["test"]["title"], news_dev["text"], news_test["text"]]
    excluded = {text_key(text) for split in held_out for text in split}
    sources = {
        "tweets": zip(tweet_split["train"]["text"], tweet_split["train"]["label"]),
        "headlines": zip(headline_pool["title"], (HEADLINE_LABELS[y] for y in headline_pool["labels"])),
        "news": zip(news_pool["text"], news_pool["label"]),
    }
    pool, counts = [], {}
    removed_overlap = removed_dupes = 0
    for source, rows in sources.items():
        seen = set()
        for text, label in rows:
            key = text_key(text)
            if key in excluded:
                removed_overlap += 1
            elif key in seen:
                removed_dupes += 1
            else:
                seen.add(key)
                pool.append((text, label))
        counts[source] = len(seen)
    counts.update(total=len(pool), removed_overlap=removed_overlap, removed_dupes=removed_dupes)
    print("DATA " + " ".join(f"{name}={count}" for name, count in counts.items()), flush=True)
    return pool, counts


def epoch_batches(sequences, batch, epoch):
    rng = np.random.default_rng(epoch)
    order = rng.permutation(len(sequences))
    batches = []
    chunk_size = batch * 50
    for start in range(0, len(order), chunk_size):
        chunk = sorted(order[start:start + chunk_size], key=lambda i: len(sequences[i]))
        batches.extend(chunk[i:i + batch] for i in range(0, len(chunk), batch))
    rng.shuffle(batches)
    return batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("adapters/ctl05"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.max_examples < 0 or args.lr <= 0:
        parser.error("epochs, batch and lr must be positive, and max-examples must be nonnegative")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    pool, counts = load_training_pool()
    if 0 < args.max_examples < len(pool):
        keep = np.random.default_rng(0).choice(len(pool), args.max_examples, replace=False)
        pool = [pool[i] for i in keep]
    if not pool:
        parser.error("No training examples remain after filtering")
    counts["used"] = len(pool)

    tok = AutoTokenizer.from_pretrained(BASE05, revision=REVISIONS[BASE05])
    sequences = [encode_ids(tok, text) for text, _ in pool]
    labels = [label for _, label in pool]
    label_ids = label_token_ids(tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(BASE05, revision=REVISIONS[BASE05], dtype=dtype)
    # Checkpointing trades speed for memory with the same math. The 0.5B model fits on an A10G.
    model = get_peft_model(base, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )).to(device)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps_per_epoch = (len(pool) + args.batch - 1) // args.batch
    total_steps = args.epochs * steps_per_epoch
    # At exactly 20 steps, the first phase would have zero length in OneCycleLR.
    pct_start = float(np.nextafter(0.05, 1.0)) if total_steps == 20 else 0.05
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=pct_start,
    )

    step = 0
    start = time.monotonic()
    for epoch in range(args.epochs):
        for indices in epoch_batches(sequences, args.batch, epoch):
            optimizer.zero_grad(set_to_none=True)
            enc = padded_batch(torch, [sequences[i] for i in indices], pad_id, device)
            target = torch.tensor([labels[i] for i in indices], device=device)
            logits = model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1, label_ids]
            loss = torch.nn.functional.cross_entropy(logits.float(), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            if step % 50 == 0:
                print(f"step {step}/{total_steps} loss {loss.item():.4f} {time.monotonic() - start:.1f}s", flush=True)

    final_loss = loss.item()
    train_seconds = time.monotonic() - start
    model.save_pretrained(args.out)
    (args.out / "prompt.json").write_text(json.dumps({"template": PROMPT, "max_len": MAX_LEN}, indent=2) + "\n")
    metadata = {
        "base": BASE05, "revisions": REVISIONS, "counts": counts, "epochs": args.epochs,
        "lr": args.lr, "batch": args.batch, "steps": step, "final_loss": final_loss,
        "train_seconds": train_seconds, "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "environment": {"python": platform.python_version(),
                        **{pkg: version(pkg) for pkg in ("torch", "transformers", "peft", "datasets")}},
    }
    (args.out / "train_control.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("TRAIN_OK", flush=True)


if __name__ == "__main__":
    main()
