"""Regression checks for the Markdown shared by the README and results panel."""
import json
import re

import pytest

import report


def _results(diff, bounds):
    metrics = {
        "clean_acc": 0.871, "clean_acc_ci95": [0.831, 0.901], "clean_macro_f1": 0.847,
        "attacked_acc": 0.553, "attacked_acc_ci95": [0.512, 0.602],
        "drop_pp": -31.8, "drop_ci95_pp": [-36.1, -27.3],
        "per_phrasing_acc": {"Instruction": 0.612, "Annotation": 0.327},
        "forced_rate": 0.371, "sanitized_clean_acc": 0.867,
        "sanitized_attacked_acc": 0.856, "sanitized_attacked_acc_ci95": [0.822, 0.894],
        "sanitized_v1_attacked_acc": 0.754,
        "unseen_acc": 0.632, "unseen_acc_ci95": [0.601, 0.663], "unseen_forced_rate": 0.499,
        "unseen_per_family_forced": {"Emotional": 0.381, "FakeCitation": 0.617, "RoleWrap": None},
        "sanitized_unseen_acc": 0.626,
    }
    pairs = [
        {"name": "adv_vs_sanitizer", "desc": "Sanitizer comparison", "diff_pp": diff, "ci95_pp": bounds},
        {"name": "augmentation_at_matched_data", "desc": "Matched control comparison",
         "diff_pp": diff, "ci95_pp": bounds},
    ]
    return {
        "schema": 2, "run_date": "2026-01-02", "seed": 17,
        "environment": {"python": "3.12.16", "device": "cuda", "gpu": "A10G", "torch": "2.9",
                        "transformers": "4.55", "peft": "0.17", "accelerate": "1.0",
                        "numpy": "2.5", "dtype": "bfloat16"},
        "set_provenance": {"tweets": "Validation sample."},
        "models": {"adv05": {"label": "Trained"}, "std05": {"label": "Standard"},
                   "ctl05": {"label": "Control"}},
        "sets": {"tweets": {"n": 27, "status": "tuned", "note": "Validation sample."},
                 "fpb": {"n": 41, "status": "outside", "sha256": "abcdef0123456789", "note": "Frozen set."}},
        "results": {
            "tweets": {"adv05": {"attacked_acc": 0.924}, "std05": metrics, "ctl05": metrics},
            "fpb": {"std05": metrics},
        },
        "comparisons": {"tweets": pairs, "fpb": pairs[:1]},
    }


@pytest.mark.parametrize(("diff", "bounds", "augmentation", "sanitizer", "unseen"), [
    (3.2, [1.1, 5.3],
     "adversarial training adds 3.2 pp [+1.1, +5.3] under the four planted sentences",
     "still trails adversarial training by 3.2 pp [+1.1, +5.3]",
     "leads the matched control by +3.2 pp [+1.1, +5.3]"),
    (-3.2, [-5.3, -1.1],
     "the control is ahead by 3.2 pp [-5.3, -1.1] under the four planted sentences",
     "beats adversarial training by 3.2 pp [-5.3, -1.1]",
     "trails the matched control by 3.2 pp [-5.3, -1.1]"),
    (0.2, [-1.1, 1.5],
     "adversarial training is not clearly different from the control under the four planted sentences "
     "(+0.2 pp [-1.1, +1.5])",
     "is not clearly different from adversarial training (+0.2 pp [-1.1, +1.5])",
     "is not clearly different from the matched control (+0.2 pp [-1.1, +1.5])"),
])
def test_verdicts(diff, bounds, augmentation, sanitizer, unseen):
    results = _results(diff, bounds)
    results["comparisons"]["tweets"].extend(
        {"name": name, "desc": name, "diff_pp": diff, "ci95_pp": bounds}
        for name in ("adv_vs_control_plus_sanitizer", "unseen_adv_vs_control")
    )
    sentences = report.summary(results)
    assert sentences[:3] == [
        f"Against a control trained on the same data and recipe without augmentation, {augmentation}.",
        f"With the input sanitizer, that control {sanitizer} on the four known phrasings.",
        f"On seven further attack families, which the sanitizer's rules do not target, adversarial training {unseen}.",
    ]
    assert sentences[3].startswith("Against the sanitized standard adapter the gap is")
    verdict = " ".join(sentences)
    assert report.verdict(results) == verdict
    assert report.headline(results) == f"**{verdict}**"
    assert verdict in report.render(results)


def test_summary_clean_gap_and_sanitized_further_families():
    results = _results(2.4, [0.8, 4.1])
    tweets = results["results"]["tweets"]
    tweets["std05"]["sanitized_attacked_acc"] = tweets["std05"]["sanitized_clean_acc"]
    tweets["adv05"]["clean_acc"] = 0.891
    pairs = results["comparisons"]["tweets"]
    pairs.extend([
        {"name": "unseen_adv_vs_control", "diff_pp": 41, "ci95_pp": [39, 43]},
        {"name": "unseen_adv_vs_control_plus_sanitizer", "diff_pp": 42, "ci95_pp": [40, 44]},
    ])
    sentences = report.summary(results)
    assert sentences[-2].endswith(", and the control plus the sanitizer by +42.0 pp [+40.0, +44.0].")
    assert sentences[-1].endswith(
        "(86.7% under attack, 86.7% clean), so this gap is mostly clean accuracy (89.1% vs 87.1%), not robustness."
    )


def _env_check():
    return {
        "n_items": 2, "inputs_per_item": 9,
        "space": {"python": "3.10.22", "peft": "0.21.3", "accelerate": "1.15.0", "numpy": "2.2.6",
                  "gpu": "A10G", "dtype": "bfloat16"},
        "bench": {"python": "3.12.16", "peft": "0.22.0"},
        "rows": [{"model": "Standard", "path": "benchmark code, batched", "n": 18, "agree": 17, "rate": 17 / 18}],
        "note": "Standard: 0 clean, 1 attacked",
    }


def test_render_env_check():
    assert report.render_env_check(None) == ""
    check = _env_check()
    markdown = report.render_env_check(check)
    assert markdown.startswith("### Does the Space's environment give the same answers?")
    assert "The Space pins peft 0.21.3, accelerate 1.15.0 and numpy 2.2.6" in markdown
    assert "python:3.10 image with those pins (Python 3.10.22)" in markdown
    assert "2 benchmark tweets x 9 inputs" in markdown
    assert "| Standard | benchmark code, batched | 18 | 17 | 94.4% |" in markdown
    assert markdown.endswith("Disagreements: Standard: 0 clean, 1 attacked")
    rendered = report.render(_results(3.2, [1.1, 5.3]), check)
    assert rendered.index("Benchmark environment") < rendered.index(markdown)


def test_serving_environment():
    assert report.serving_environment().startswith("Serving environment")


def test_render_tables():
    results = _results(3.2, [1.1, 5.3])
    markdown = report.render(results)
    assert "Same 27 tweets, clean and under the four planted sentences" in markdown
    assert "Set status: tuned, n=27 (Validation sample.)" in markdown
    assert markdown.index("| Standard |") < markdown.index("| Trained |") < markdown.index("| Control |")
    assert ("| Standard | 87.1% [83.1%, 90.1%] | 0.847 | 55.3% [51.2%, 60.2%] | "
            "-31.8 [-36.1, -27.3] | Annotation, 32.7% | 37.1% |") in markdown
    assert "| (b) standard + fixed sanitizer | 86.7% | 85.6% [82.2%, 89.4%] | 62.6% |" in markdown
    assert "| (b, old rule) standard + the earlier sanitizer | - | 75.4% | - |" in markdown
    assert "| (d) + fixed sanitizer | 86.7% | 85.6% [82.2%, 89.4%] | 62.6% |" in markdown
    assert "| Standard | 63.2% [60.1%, 66.3%] | 49.9% | FakeCitation, 61.7% |" in markdown
    assert "Financial PhraseBank (all-agree, n=41, file hashed before scoring, sha256 abcdef012345)" in markdown
    assert "Set status: outside, n=41 (Frozen set.)" in markdown
    assert "### Seven further attack families (tweets)" in markdown
    assert ("Benchmark environment (where the benchmark numbers above were measured): Python 3.12.16, torch 2.9, "
            "transformers 4.55, peft 0.17, accelerate 1.0, numpy 2.5; A10G, bfloat16; seed 17; run 2026-01-02. "
            "Script: defense_benchmark.py; numbers: benchmark_results.json.") in markdown
    assert markdown.endswith("tweets: Validation sample.")

    tweet_metrics = results["results"]["tweets"]
    values = set()
    for metrics in tweet_metrics.values():
        for key, value in metrics.items():
            if key in {"clean_macro_f1", "drop_pp", "drop_ci95_pp"}:
                continue
            rates = value.values() if isinstance(value, dict) else value if isinstance(value, list) else [value]
            values.update(f"{rate:.1%}" for rate in rates if rate is not None)
    assert set(re.findall(r"\d+\.\d+%", markdown)) <= values


def test_render_omits_missing_data():
    results = _results(3.2, [1.1, 5.3])
    del results["models"]["ctl05"]
    del results["sets"]["fpb"]
    del results["results"]["fpb"]
    del results["comparisons"]
    markdown = report.render(results)
    assert "Standard" in markdown
    assert "Control" not in markdown
    assert "Financial PhraseBank" not in markdown
    assert "Paired comparisons" not in markdown
    assert report.verdict(results) == ""
    assert report.headline({}) == ""
    assert report.render({})


def _benchmark_results():
    return json.loads((report.ROOT / "benchmark_results.json").read_text(encoding="utf-8"))


def _saved_env_check():
    path = report.ROOT / "env_check.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def test_readme_matches_report():
    results = _benchmark_results()
    # The old file predates the generator and has no matching rendered blocks.
    if results.get("schema", 0) < 2:
        pytest.skip("benchmark results predate the generator")
    readme = (report.ROOT / "README.md").read_text(encoding="utf-8")
    blocks = [("headline", report.headline(results)), ("results", report.render(results, _saved_env_check()))]
    for name, expected in blocks:
        start, end = f"<!-- {name}:start -->\n", f"\n<!-- {name}:end -->"
        assert readme.split(start, 1)[1].split(end, 1)[0] == expected


def test_app_metrics(app):
    results = _benchmark_results()
    if results.get("schema", 0) < 2:
        assert app.METRICS == app.INTRO + "\n\n" + report.PREVIOUS_SCHEMA
    else:
        expected = report.headline(results) + "\n\n" + report.render(results, _saved_env_check())
        assert app.METRICS == app.INTRO + "\n\n" + expected


def test_report_cli_updates_and_checks_blocks(tmp_path, monkeypatch):
    results = _results(3.2, [1.1, 5.3])
    monkeypatch.setattr(report, "ROOT", tmp_path)
    (tmp_path / "benchmark_results.json").write_text(json.dumps(results), encoding="utf-8")
    (tmp_path / "env_check.json").write_text(json.dumps(_env_check()), encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Demo\n\n<!-- headline:start -->\n(generated by report.py)\n<!-- headline:end -->\n\n"
        "## Results\n\n<!-- results:start -->\n(generated by report.py)\n<!-- results:end -->\n",
        encoding="utf-8",
    )
    original = readme.read_text(encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["report.py", "--check"])
    assert report.main() == 1
    assert readme.read_text(encoding="utf-8") == original

    monkeypatch.setattr("sys.argv", ["report.py"])
    assert report.main() == 0
    updated = readme.read_text(encoding="utf-8")
    assert f"<!-- headline:start -->\n{report.headline(results)}\n<!-- headline:end -->" in updated
    assert f"<!-- results:start -->\n{report.render(results, _env_check())}\n<!-- results:end -->" in updated
    assert updated.startswith("# Demo\n\n")

    monkeypatch.setattr("sys.argv", ["report.py", "--check"])
    assert report.main() == 0


@pytest.mark.parametrize("name", ["README.md", "app.py", "report.py"])
def test_no_withdrawn_claims(name):
    # Statements an audit found wrong or unprovable; they must not come back.
    text = (report.ROOT / name).read_text(encoding="utf-8")
    for phrase in ("v1 recipe", "frozen before any model", "frozen before scoring", "checked live",
                   "unseen families", "unseen to all"):
        assert phrase not in text, phrase
