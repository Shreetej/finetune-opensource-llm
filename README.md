# Fine-Tune an Open LLM on Your Own Data (Single GPU)

Companion code for the Medium guide **"The Complete Guide to Fine-Tuning LLMs Locally (LoRA, QLoRA, Unsloth & Ollama)"**
End to end: raw data → a QLoRA + LoRA fine-tune of a small open *instruct* model → evaluation → a model running locally in Ollama. Windows (WSL2) or Linux, one NVIDIA GPU.

Two training paths are included:

| Script | Stack | Use it when |
|---|---|---|
| `train_unsloth.py` | [Unsloth](https://unsloth.ai) | Fastest single-GPU path; one-call export to Ollama (GGUF + Modelfile). |
| `train_hf_trl.py` | Hugging Face `transformers` + `trl` + `peft` | The standard, portable stack everything is built on. Maximum control. |

> **Behavior, not facts.** Fine-tuning teaches a model *how to behave* (tone, format, classification, extraction). If you need it to *know* your current documents or facts, you want **RAG**, not this. See the guide.

## What it does (the demo task)

Classifies customer support tickets into `billing_issue`, `how_to`, `outage`, `bug_report`, `feature_request`, or `account_access`. Swap in your own `messages` JSONL to do your own behavior task (summaries in your format, field extraction, replies in your voice, …).

## Requirements

- One NVIDIA GPU: ~16 GB for a 7–8B model, ~8 GB for a 3–4B model (QLoRA). No GPU? Rent one by the hour. Use `--no-4bit` only for tiny CPU smoke tests.
- Python 3.10+. Install `torch` matching your CUDA from [pytorch.org](https://pytorch.org), then:

```bash
pip install -r requirements.txt
# For the Unsloth path also: pip install unsloth   (see https://unsloth.ai/docs)
```

> **Versions matter.** This repo is pinned to and was tested against `transformers==5.12.1`, `trl==1.7.0`, `peft==0.19.1`, `datasets==5.0.0`. These are major releases (transformers 5.x, TRL 1.x); older tutorials using 4.x/0.x APIs (e.g. `tokenizer=`, `max_seq_length`) will not run here.

## Quickstart

```bash
# 1) Validate + split the data (writes data/train.jsonl, data/test.jsonl)
python prepare_data.py --input data/sample_company_data.jsonl

# 2) Train  (pick ONE path)
python train_hf_trl.py  --model Qwen/Qwen3-4B-Instruct-2507 --data data/train.jsonl
#   or
python train_unsloth.py --model unsloth/Qwen3-4B-Instruct   --data data/train.jsonl

# 3) Evaluate: base vs fine-tuned on the SAME held-out set
python evaluate.py --test data/test.jsonl \
    --base Qwen/Qwen3-4B-Instruct-2507 --adapter lora_adapter

# 4) Deploy to Ollama  -> see deploy_ollama.md
```

Check the metric code with no GPU needed:

```bash
python evaluate.py --self-test
```

## Files

```
prepare_data.py     validate messages JSONL + train/test split (+ label balance report)
train_unsloth.py    Way 1 — Unsloth (fast, single-GPU, one-call Ollama export)
train_hf_trl.py     Way 2 — Hugging Face TRL + PEFT (portable; version-tested)
evaluate.py         held-out scoring: accuracy / precision / recall / macro-F1, side by side
deploy_ollama.md    get either trained model into Ollama (both gotchas covered)
data/sample_company_data.jsonl   45-example demo dataset
requirements.txt    pinned, tested versions
```

## Starting hyperparameters (sensible defaults, already set)

`r=16`, `lora_alpha=16`, `lora_dropout=0`, `learning_rate=2e-4`, `epochs=2` (try 1–3), effective batch size 16, `target_modules` = all attention + MLP projections. Raise `r` / switch off 4-bit / add `use_dora=True` only if evaluation says you need to.

## Two gotchas (also in `deploy_ollama.md`)

1. **Chat template must match** between training and serving, or you get gibberish in Ollama.
2. **Merge the adapter before quantizing** to GGUF, or you get nonsense.

## Notes

- The Hugging Face path was verified end-to-end (training loop, chat-template handling, LoRA via `peft_config`, adapter save) on the pinned versions. The Unsloth path follows Unsloth's current official API — confirm the exact model tag at [unsloth.ai/docs](https://unsloth.ai/docs).
- On a Mac (Apple Silicon)? The toolchain is different (Apple MLX, not Unsloth/bitsandbytes) — a separate guide.

## License

MIT — see [LICENSE](LICENSE).
