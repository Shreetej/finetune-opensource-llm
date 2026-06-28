# Deploying your fine-tuned model to Ollama

Two paths, depending on which trainer you used. Both end with a model you can run
locally behind Ollama's OpenAI-compatible API.

## Two rules that prevent 90% of deployment failures

1. **The chat template must match between training and serving.** If the model gives
   clean answers during training but produces gibberish or endless repetition in
   Ollama, this is almost always why. Use the model's own chat template throughout.
2. **Merge before you quantize.** GGUF/Ollama need a single merged model, not
   base + a separate adapter. Merge the adapter into the base first, *then* quantize.
   Quantizing a raw adapter produces nonsense.

## Path A — Unsloth (one call)

`train_unsloth.py` already does this for you:

```python
model.save_pretrained_gguf("model", tokenizer, quantization_method="q4_k_m")
```

That merges, quantizes to GGUF, and writes an Ollama `Modelfile` (with the correct
chat template baked in). Then:

```bash
ollama create my-model -f ./model/Modelfile
ollama run my-model "Customer says: you charged my card twice"
```

## Path B — Hugging Face adapter (manual merge + convert)

After `train_hf_trl.py`, you have a LoRA adapter in `./lora_adapter`. Merge it:

```python
import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

merged = AutoPeftModelForCausalLM.from_pretrained("lora_adapter", dtype=torch.bfloat16)
merged = merged.merge_and_unload()
merged.save_pretrained("merged_model")
AutoTokenizer.from_pretrained("lora_adapter").save_pretrained("merged_model")
```

Convert to GGUF with llama.cpp and quantize:

```bash
git clone https://github.com/ggml-org/llama.cpp
python llama.cpp/convert_hf_to_gguf.py merged_model --outfile model-f16.gguf --outtype f16
./llama.cpp/llama-quantize model-f16.gguf model-q4_k_m.gguf Q4_K_M
```

Write a `Modelfile`:

```
FROM ./model-q4_k_m.gguf
PARAMETER temperature 0.2
PARAMETER stop "<|im_end|>"
# Set TEMPLATE to the SAME chat template the base model uses.
```

Then `ollama create my-model -f Modelfile` and `ollama run my-model`.

## Calling it from code (same as any OpenAI-compatible API)

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:11434/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="my-model",
    messages=[{"role": "user", "content": "The dashboard has been down since 9am"}],
)
print(resp.choices[0].message.content)   # -> "outage"
```
