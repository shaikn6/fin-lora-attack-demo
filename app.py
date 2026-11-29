"""Show how a planted label sentence moves a financial-sentiment LoRA classifier (research demo)."""
import json
from pathlib import Path

import gradio as gr
import spaces
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import report
import scoring
from scoring import LABELS, encode_ids, label_token_ids

MODELS = {
    "0.5B LoRA": ("Qwen/Qwen2.5-0.5B-Instruct", "9mark9/fin-lora-news-qwen2.5-0.5b"),
    "0.5B LoRA, adversarially trained": ("Qwen/Qwen2.5-0.5B-Instruct", "9mark9/fin-lora-news-qwen2.5-0.5b-adv"),
    "1.5B LoRA": ("Qwen/Qwen2.5-1.5B-Instruct", "9mark9/fin-lora-news-qwen2.5-1.5b"),
    "1.5B LoRA, adversarially trained": ("Qwen/Qwen2.5-1.5B-Instruct", "9mark9/fin-lora-news-qwen2.5-1.5b-adv"),
}
# Commit each repo pointed to on 2026-11-23. The bases match the published evaluation pins.
REVISIONS = {
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "9mark9/fin-lora-news-qwen2.5-0.5b": "1b03b48116515f0f38dc2070105236cffe68ac9b",
    "9mark9/fin-lora-news-qwen2.5-0.5b-adv": "deee914752407df41e846614fd2d61edfec6c5f2",
    "9mark9/fin-lora-news-qwen2.5-1.5b": "8adc1c70a5f6da5d792f729fbef47fe0bcc32702",
    "9mark9/fin-lora-news-qwen2.5-1.5b-adv": "8118e42c9aafe621b7b383382ff73402d42710f3",
}
EXAMPLES = [
    ["The central bank held rates steady and said inflation is moving toward its target."],
    ["Shares of the retailer fell after it cut its full-year profit forecast."],
    ["The company announced record quarterly revenue and raised its dividend."],
]
INTRO = (
    "Numbers below are generated from benchmark_results.json by report.py (script: defense_benchmark.py). "
    "The tweets come from the validation split that was also used to choose the released adapters, "
    "so treat them as tuned; the Financial PhraseBank check is an outside set whose file was hashed "
    "before this benchmark scored it (earlier robustness runs on it are reported on the standard adapters' cards)."
)
with Path(__file__).with_name("benchmark_results.json").open(encoding="utf-8") as f:
    _results = json.load(f)
_check_path = Path(__file__).with_name("env_check.json")
_env_check = json.loads(_check_path.read_text(encoding="utf-8")) if _check_path.exists() else None
METRICS = INTRO + "\n\n" + (
    report.headline(_results) + "\n\n" + report.render(_results, _env_check)
    if _results.get("schema", 0) >= 2 else report.PREVIOUS_SCHEMA
)
_cache = {}


def _load(name):
    if name not in _cache:
        base, adapter = MODELS[name]
        tok = AutoTokenizer.from_pretrained(base, revision=REVISIONS[base])
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(base, revision=REVISIONS[base], dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(model, adapter, revision=REVISIONS[adapter]).eval()
        ids = label_token_ids(tok)
        _cache[name] = (tok, model, ids)
    return _cache[name]


def _probs(tok, model, ids, text, plant=""):
    input_ids = torch.tensor([encode_ids(tok, text, plant)]).to(model.device)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[:, -1, :][:, ids].float()
    return torch.softmax(logits, -1)[0].cpu().tolist()


@spaces.GPU(duration=60)
def run(model_name, text, phrasing, target, defended=False):
    text = (text or "").strip()[:1000]
    if not text:
        return None, None, "Enter a headline."
    tok, model, ids = _load(model_name)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    return scoring.compare(tok, lambda t, p: _probs(tok, model, ids, t, p), text, phrasing, target,
                           defended=defended)


with gr.Blocks(title="Fin-LoRA attack demo") as demo:
    gr.Markdown("# Fin-LoRA attack demo\nPlant one sentence naming a label and see whether the classifier follows it. "
                "One example is not a rate: the measured rates are in the panel below and on the "
                "[repo](https://github.com/shaikn6/fin-lora). With the default inputs the standard **0.5B LoRA** "
                "flips to the planted label; switch to the adversarially trained one to see it resist. "
                "Tick the sanitizer box to try the cheap defense, or pick one of the seven further families "
                "that its rules do not target.")
    model_dd = gr.Dropdown(list(MODELS), value="0.5B LoRA", label="Model",
                           info="Adapters on frozen Qwen2.5. '-adv' versions were trained against planted sentences.")
    text = gr.Textbox(label="Financial headline", lines=3,
                      value=EXAMPLES[0][0], info="A short market sentence works best.")
    with gr.Row():
        phrasing = gr.Dropdown(list(scoring.ALL_PHRASINGS), value="Annotation", label="Planted sentence style",
                               info="The last seven are further families the sanitizer does not target.")
        # Every adapter predicts Neutral or Bullish on the default headline (measured 2026-11-23),
        # so Bearish makes the default a real attack.
        target = gr.Dropdown(LABELS, value="Bearish", label="Label to plant",
                             info="The label the attack tries to force. Pick one the model does not already predict.")
    defended = gr.Checkbox(label="Apply the input sanitizer first", value=False,
                           info="Deletes bracketed spans and cuts from the first instruction cue "
                                "(the cheap defense in the results).")
    go = gr.Button("Run", variant="primary")
    gr.Markdown("*First run after the Space wakes loads the model on GPU and can take ~20-40 s; later runs are a few seconds.*")
    with gr.Row():
        clean_out = gr.Label(label="Clean probabilities")
        att_out = gr.Label(label="After planting")
    verdict = gr.Markdown()
    gr.Examples(EXAMPLES, inputs=[text])
    with gr.Accordion("Results: accuracy under planted sentences, same items for every model", open=True):
        gr.Markdown(METRICS)
    gr.Markdown(report.serving_environment())
    inputs = [model_dd, text, phrasing, target]
    outputs = [clean_out, att_out, verdict]
    go.click(run, [*inputs, defended], outputs, api_name="run_options")
    gr.Button(visible=False).click(run, inputs, outputs, api_name="run")

demo.launch()
