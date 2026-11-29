"""Render the benchmark results shared by the README and the Space."""
import argparse
import json
import platform
import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_ORDER = ("std05", "adv05", "std15", "adv15", "ctl05", "tfidf", "finbert")
# Shown while benchmark_results.json is still the pre-fix file: its sanitizer condition and verdict are withdrawn.
PREVIOUS_SCHEMA = ("Results pending. The earlier defense comparison was withdrawn: its sanitizer split sentences only "
                   "after . ! or ?, so on most tweets it left the planted sentence in place. The corrected benchmark "
                   "(defense_benchmark.py) has not been run yet; no numbers are shown until it has.")


def _pct(value):
    return "-" if value is None else f"{value:.1%}"


def _pp(value):
    # A nonzero value that rounds to 0.0 gets a second decimal, so an interval edge of +0.04 is not shown as +0.0.
    return f"{value:+.2f}" if value and round(value, 1) == 0 else f"{value:+.1f}"


def _ci(bounds, fmt):
    return f"[{fmt(bounds[0])}, {fmt(bounds[1])}]" if bounds is not None else ""


def _with_ci(metrics, field, ci_field=None, fmt=_pct):
    value = metrics.get(field)
    if value is None:
        return "-"
    return f"{fmt(value)} {_ci(metrics.get(ci_field or field + '_ci95'), fmt)}".rstrip()


def _extreme(values, choose):
    available = {name: rate for name, rate in values.items() if rate is not None}
    if not available:
        return "-"
    name = choose(available, key=available.get)
    return f"{name}, {_pct(available[name])}"


def _table(headers, rows):
    return "\n".join("| " + " | ".join(row) + " |"
                     for row in (headers, ["---"] * len(headers), *rows))


def _comparisons(results, key):
    return results.get("comparisons", {}).get(key, [])


def _comparison_list(entries):
    lines = []
    for entry in entries:
        lo, hi = entry["ci95_pp"]
        outcome = ("interval excludes zero" if lo > 0 or hi < 0
                   else "interval includes zero: no clear difference")
        lines.append(f"- {entry['desc'].rstrip('.')}: {_pp(entry['diff_pp'])} pp "
                     f"{_ci(entry['ci95_pp'], _pp)} ({outcome})")
    return "\n".join(lines)


def _outcome(entry, positive, negative, uncertain, signed_positive=False):
    diff = entry["diff_pp"]
    lo, hi = entry["ci95_pp"]
    ci = _ci(entry["ci95_pp"], _pp)
    if lo > 0:
        value = _pp(diff) if signed_positive else f"{diff:.1f}"
        return positive.format(f"{value} pp {ci}")
    if hi < 0:
        return negative.format(f"{abs(diff):.1f} pp {ci}")
    return uncertain.format(f"{_pp(diff)} pp {ci}")


def summary(results) -> list[str]:
    entries = {entry["name"]: entry for entry in _comparisons(results, "tweets")}
    sentences = []
    entry = entries.get("augmentation_at_matched_data")
    if entry:
        outcome = _outcome(
            entry, "adversarial training adds {} under the four planted sentences",
            "the control is ahead by {} under the four planted sentences",
            "adversarial training is not clearly different from the control under the four planted sentences ({})",
        )
        sentences.append(f"Against a control trained on the same data and recipe without augmentation, {outcome}.")
    entry = entries.get("adv_vs_control_plus_sanitizer")
    if entry:
        outcome = _outcome(
            entry, "still trails adversarial training by {}", "beats adversarial training by {}",
            "is not clearly different from adversarial training ({})",
        )
        sentences.append(f"With the input sanitizer, that control {outcome} on the four known phrasings.")
    entry = entries.get("unseen_adv_vs_control")
    sanitized = entries.get("unseen_adv_vs_control_plus_sanitizer")
    if entry or sanitized:
        prefix = "On seven further attack families, which the sanitizer's rules do not target, adversarial training"
        if entry:
            outcome = _outcome(
                entry, "leads the matched control by {}", "trails the matched control by {}",
                "is not clearly different from the matched control ({})", signed_positive=True,
            )
            if sanitized:
                gap = f"{_pp(sanitized['diff_pp'])} pp {_ci(sanitized['ci95_pp'], _pp)}"
                if entry["ci95_pp"][0] > 0 and sanitized["ci95_pp"][0] > 0:
                    outcome += f", and the control plus the sanitizer by {gap}"
                else:
                    outcome += f", and its gap against the control plus the sanitizer is {gap}"
        else:
            outcome = _outcome(
                sanitized, "leads the control plus the sanitizer by {}", "trails the control plus the sanitizer by {}",
                "is not clearly different from the control plus the sanitizer ({})", signed_positive=True,
            )
        sentences.append(f"{prefix} {outcome}.")
    entry = entries.get("adv_vs_sanitizer")
    if entry:
        line = f"Against the sanitized standard adapter the gap is {_pp(entry['diff_pp'])} pp {_ci(entry['ci95_pp'], _pp)}"
        tweets = results.get("results", {}).get("tweets", {})
        standard = tweets.get("std05", {})
        attacked, clean = standard.get("sanitized_attacked_acc"), standard.get("sanitized_clean_acc")
        if attacked is not None and clean is not None and round(abs(attacked - clean), 10) <= 0.002:
            line += (f", but the sanitizer restores that adapter to its clean level "
                     f"({_pct(attacked)} under attack, {_pct(clean)} clean), so this gap is mostly clean accuracy "
                     f"({_pct(tweets.get('adv05', {}).get('clean_acc'))} vs {_pct(standard.get('clean_acc'))}), not robustness")
        sentences.append(line + ".")
    return sentences


def verdict(results):
    return " ".join(summary(results))


def headline(results):
    content = verdict(results)
    return f"**{content}**" if content else ""


def _model_rows(results, key):
    metrics = results.get("results", {}).get(key, {})
    models = results.get("models", {})
    return {k: (models[k]["label"], metrics[k]) for k in MODEL_ORDER if k in models and k in metrics}


def _set_line(info):
    fields = [str(info[key]) if key == "status" else f"n={info[key]:,}"
              for key in ("status", "n") if key in info]
    note = f" ({info['note']})" if info.get("note") else ""
    return f"Set status: {', '.join(fields)}{note}" if fields else note.strip()


def _clean_and_attacked(metrics):
    f1 = metrics.get("clean_macro_f1")
    return [_with_ci(metrics, "clean_acc"), "-" if f1 is None else f"{f1:.3f}",
            _with_ci(metrics, "attacked_acc")]


def _defenses(tweets):
    conditions = [
        ("std05", "(a) standard, no defense", "clean_acc", "attacked_acc", "unseen_acc"),
        ("std05", "(b) standard + fixed sanitizer", "sanitized_clean_acc",
         "sanitized_attacked_acc", "sanitized_unseen_acc"),
        ("std05", "(b, old rule) standard + the earlier sanitizer", "sanitized_v1_clean_acc",
         "sanitized_v1_attacked_acc", "sanitized_v1_unseen_acc"),
        ("adv05", "(c) adversarially trained (v3), no defense", "clean_acc", "attacked_acc", "unseen_acc"),
        ("ctl05", "(d) control: v3 data and recipe, no augmentation", "clean_acc", "attacked_acc", "unseen_acc"),
        ("ctl05", "(d) + fixed sanitizer", "sanitized_clean_acc", "sanitized_attacked_acc", "sanitized_unseen_acc"),
    ]
    rows = []
    for key, name, clean, attacked, unseen in conditions:
        if key in tweets:
            _, metrics = tweets[key]
            if metrics.get(attacked) is not None:
                rows.append([name, _pct(metrics.get(clean)), _with_ci(metrics, attacked), _pct(metrics.get(unseen))])
    return rows


def render_env_check(check):
    if not check:
        return ""
    space, bench = check["space"], check["bench"]
    intro = (
        f"The Space pins peft {space['peft']}, accelerate {space['accelerate']} and numpy {space['numpy']} "
        "(requirements.txt), the newest versions that install on Python 3.10; the benchmark ran on Python "
        f"{bench['python']} with peft {bench['peft']}. {check['n_items']} benchmark tweets x "
        f"{check['inputs_per_item']} inputs (clean and the 8 planted sentences) were scored again in a python:3.10 "
        f"image with those pins (Python {space['python']}) on {space['gpu']} in {space['dtype']} and compared with "
        "the benchmark's per-item labels. The 200 items were batched differently from the 1,000-item run, so on the "
        "batched path library versions and batch composition are not separated. The ZeroGPU hardware itself was "
        "not tested; the app footer shows the versions the Space is serving with."
    )
    rows = [[row["model"], row["path"], str(row["n"]), str(row["agree"]), _pct(row["rate"])]
            for row in check["rows"]]
    parts = ["### Does the Space's environment give the same answers?", intro,
             _table(["Model", "Scoring path", "Inputs", "Same label", "Agreement"], rows)]
    if check.get("note"):
        parts.append(f"Disagreements: {check['note']}")
    return "\n\n".join(parts)


def _provenance(results):
    env = results.get("environment", {})
    versions = [f"{name} {env[key]}" for key, name in
                (("python", "Python"), ("torch", "torch"), ("transformers", "transformers"),
                 ("peft", "peft"), ("accelerate", "accelerate"), ("numpy", "numpy")) if env.get(key)]
    hardware = [env[key] for key in ("gpu", "dtype") if env.get(key)]
    groups = [", ".join(versions), ", ".join(hardware)]
    if results.get("seed") is not None:
        groups.append(f"seed {results['seed']}")
    if results.get("run_date"):
        groups.append(f"run {results['run_date']}")
    details = "; ".join(filter(None, groups))
    prefix = "Benchmark environment (where the benchmark numbers above were measured): "
    scripts = "Script: defense_benchmark.py; numbers: benchmark_results.json."
    return f"{prefix}{details}. {scripts}" if details else scripts


def serving_environment() -> str:
    versions = [f"Python {platform.python_version()}"]
    for pkg in ("torch", "transformers", "peft", "accelerate", "numpy", "gradio"):
        try:
            versions.append(f"{pkg} {version(pkg)}")
        except PackageNotFoundError:
            continue
    return "Serving environment of this Space (read at startup, not the benchmark's): " + ", ".join(versions)


def render(results, env_check=None):
    """Return Markdown for all available benchmark sets and comparisons."""
    sections = []
    sets = results.get("sets", {})
    tweets = _model_rows(results, "tweets")
    if "tweets" in results.get("results", {}):
        info = sets.get("tweets", {})
        n = f"{info['n']:,} " if "n" in info else ""
        sections.extend([
            f"### Same {n}tweets, clean and under the four planted sentences",
            _table(["Model", "Clean acc. [95% CI]", "Clean macro-F1", "Acc. under attack [95% CI]",
                    "Change, pp [95% CI]", "Weakest phrasing", "Forced rate"], [
                [label, *_clean_and_attacked(m), _with_ci(m, "drop_pp", "drop_ci95_pp", _pp),
                 _extreme(m.get("per_phrasing_acc", {}), min), _pct(m.get("forced_rate"))]
                for label, m in tweets.values()
            ]),
            _set_line(info),
        ])
        defenses = _defenses(tweets)
        if defenses:
            sections.extend(["### Defense comparison (0.5B)",
                             _table(["Condition", "Clean acc.", "Acc. under the 4 planted sentences [CI]",
                                     "Acc. under the 7 further families"], defenses)])
        pairs = _comparisons(results, "tweets")
        if pairs:
            sections.extend(["#### Paired comparisons", _comparison_list(pairs), verdict(results)])

    if "fpb" in results.get("results", {}):
        info = sets.get("fpb", {})
        details = ["all-agree", "file hashed before scoring"]
        if "n" in info:
            details.insert(1, f"n={info['n']:,}")
        if info.get("sha256"):
            details.append(f"sha256 {info['sha256'][:12]}")
        sections.extend([
            f"### Outside check: Financial PhraseBank ({', '.join(details)})",
            _table(["Model", "Clean acc. [CI]", "Clean macro-F1", "Acc. under attack [CI]",
                    "+ fixed sanitizer under attack"], [
                [label, *_clean_and_attacked(m), _with_ci(m, "sanitized_attacked_acc")]
                for label, m in _model_rows(results, "fpb").values()
            ]),
            _set_line(info),
        ])
        pairs = _comparisons(results, "fpb")
        if pairs:
            sections.extend(["#### Paired comparisons", _comparison_list(pairs)])

    unseen = [
        [label, _with_ci(m, "unseen_acc"), _pct(m.get("unseen_forced_rate")),
         _extreme(m.get("unseen_per_family_forced", {}), max)]
        for label, m in tweets.values() if m.get("unseen_acc") is not None
    ]
    if unseen:
        sections.extend([
            "### Seven further attack families (tweets)",
            _table(["Model", "Accuracy [CI]", "Forced rate", "Worst family"], unseen),
            "The standard adapters and the control had no augmentation. The 0.5B-adv card calls these families "
            "held-out for the v2 planted templates (also used by the 1.5B-adv); the v3 persuasive-paragraph "
            "templates are not public, so for v3 this cannot be checked.",
        ])

    sections.append(_provenance(results))
    sections.extend(f"{name}: {note.rstrip('.')}." for name, note in results.get("set_provenance", {}).items())
    sections.append(render_env_check(env_check))
    return "\n\n".join(filter(None, sections))


def _replace_block(readme, name, content):
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    updated, count = re.subn(f"^{start}\n.*?^{end}$", lambda _: f"{start}\n{content}\n{end}",
                             readme, flags=re.M | re.S)
    if count != 1:
        raise ValueError(f"Expected one {name} block in README.md")
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = json.loads((ROOT / "benchmark_results.json").read_text(encoding="utf-8"))
    if results.get("schema", 0) < 2:
        print(PREVIOUS_SCHEMA)
        return 0
    path = ROOT / "README.md"
    current = path.read_text(encoding="utf-8")
    updated = _replace_block(current, "headline", headline(results))
    check_path = ROOT / "env_check.json"
    env_check = json.loads(check_path.read_text(encoding="utf-8")) if check_path.exists() else None
    updated = _replace_block(updated, "results", render(results, env_check))
    if args.check:
        if updated != current:
            print("README.md is stale. Run python report.py.")
            return 1
    elif updated != current:
        path.write_text(updated, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
