"""
evaluate.py — Practical evaluation for a fine-tuned classifier.

What it does:
  * loads your held-out test set (messages JSONL),
  * runs one or more models over the SAME examples,
  * reports accuracy / precision / recall / macro-F1,
  * prints a side-by-side table so you can see whether fine-tuning actually helped.

Compare the base model and your fine-tuned adapter on the same test set:
    python evaluate.py --test data/test.jsonl \
        --base Qwen/Qwen3-4B-Instruct-2507 \
        --adapter lora_adapter

You can also score a cloud baseline (e.g. an OpenAI-compatible endpoint) by filling in
predict_cloud() below and passing --cloud.

The metric code (score_predictions) has no GPU dependency and is unit-tested via --self-test.
"""
import argparse
import json

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


# ----------------------------- data + metrics -----------------------------

def load_test(path):
    inputs, golds = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            inputs.append(obj["messages"][0]["content"])
            golds.append(obj["messages"][-1]["content"].strip())
    return inputs, golds


def score_predictions(golds, preds):
    acc = accuracy_score(golds, preds)
    p, r, f1, _ = precision_recall_fscore_support(
        golds, preds, average="macro", zero_division=0)
    return {"accuracy": acc, "precision": p, "recall": r, "macro_f1": f1}


def print_table(results):
    cols = ["accuracy", "precision", "recall", "macro_f1"]
    name_w = max(len(n) for n in results) + 2
    print(f"\n{'model':<{name_w}}" + "".join(f"{c:>12}" for c in cols))
    print("-" * (name_w + 12 * len(cols)))
    for name, m in results.items():
        print(f"{name:<{name_w}}" + "".join(f"{m[c]:>12.3f}" for c in cols))
    print()


# ----------------------------- model predictors -----------------------------

def make_hf_predictor(base_model, adapter=None, max_new_tokens=16):
    """Return a predict(text)->label function for an HF model (+ optional LoRA adapter)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(adapter or base_model)
    model = AutoModelForCausalLM.from_pretrained(
        base_model, device_map="auto", dtype=torch.bfloat16)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    def predict(text):
        ids = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(input_ids=ids, max_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

    return predict


def predict_cloud(text):
    """Fill this in to benchmark against the cloud model you're replacing.

    Example (OpenAI-compatible, incl. a local Ollama endpoint):

        from openai import OpenAI
        client = OpenAI(base_url="http://localhost:11434/v1", api_key="not-needed")
        r = client.chat.completions.create(
            model="qwen3:4b", messages=[{"role": "user", "content": text}])
        return r.choices[0].message.content.strip()
    """
    raise NotImplementedError("Implement predict_cloud() to use --cloud")


def evaluate_model(predict, inputs, golds):
    preds = [predict(x) for x in inputs]
    return score_predictions(golds, preds), preds


# ----------------------------- self-test -----------------------------

def self_test():
    golds = ["billing_issue", "how_to", "outage", "bug_report"]
    preds = ["billing_issue", "how_to", "outage", "feature_request"]  # 3/4 correct
    m = score_predictions(golds, preds)
    assert abs(m["accuracy"] - 0.75) < 1e-9, m
    print("self-test OK:", {k: round(v, 3) for k, v in m.items()})


# ----------------------------- main -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--base", help="HF id of the base model to score.")
    ap.add_argument("--adapter", help="Path to your trained LoRA adapter.")
    ap.add_argument("--cloud", action="store_true",
                    help="Also score predict_cloud() (implement it first).")
    ap.add_argument("--self-test", action="store_true",
                    help="Run the metric self-test (no model/GPU needed) and exit.")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    inputs, golds = load_test(args.test)
    print(f"Loaded {len(inputs)} test examples from {args.test}")
    results = {}

    if args.base:
        print("Scoring base model (untuned)...")
        results["base (untuned)"], _ = evaluate_model(
            make_hf_predictor(args.base), inputs, golds)

    if args.adapter:
        print("Scoring fine-tuned model...")
        results["fine-tuned"], _ = evaluate_model(
            make_hf_predictor(args.base, adapter=args.adapter), inputs, golds)

    if args.cloud:
        print("Scoring cloud baseline...")
        results["cloud"], _ = evaluate_model(predict_cloud, inputs, golds)

    if results:
        print_table(results)
    else:
        print("Nothing to score. Pass --base and/or --adapter (or --self-test).")


if __name__ == "__main__":
    main()
