"""
train_unsloth.py — Fine-tune a small open instruct model with QLoRA + LoRA using
Unsloth (the fastest single-GPU path) and export straight to Ollama (GGUF + Modelfile).

Requires an NVIDIA GPU. Install Unsloth first (see https://unsloth.ai/docs):
    pip install unsloth

This script follows Unsloth's current official API. Confirm the exact model tag on
unsloth.ai/docs — they add and rename models frequently.

Usage:
    python prepare_data.py --input data/sample_company_data.jsonl
    python train_unsloth.py --model unsloth/Qwen3-4B-Instruct --data data/train.jsonl
"""
import argparse
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3-4B-Instruct")
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--gguf-quant", default="q4_k_m",
                    help="GGUF quantization for the Ollama export (e.g. q4_k_m, q5_k_m, q8_0).")
    args = ap.parse_args()

    # 1) Load in 4-bit and attach a LoRA adapter.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_length,
        load_in_4bit=True,            # the "Q" in QLoRA
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        lora_alpha=args.rank,
        lora_dropout=0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    # 2) Data — messages JSONL; the chat template is applied automatically.
    dataset = load_dataset("json", data_files=args.data, split="train")

    # 3) Train.
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            warmup_ratio=0.05,
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            max_length=args.max_length,
            output_dir="outputs",
            seed=3407,
            report_to=[],
        ),
    )
    trainer.train()

    # 4) Save the small adapter, and export merged GGUF + an Ollama Modelfile in one call.
    model.save_pretrained("lora_adapter")
    tokenizer.save_pretrained("lora_adapter")
    model.save_pretrained_gguf("model", tokenizer, quantization_method=args.gguf_quant)

    print("\nDone. To deploy:")
    print("  ollama create my-model -f ./model/Modelfile")
    print("  ollama run my-model \"Customer says: you charged my card twice\"")


if __name__ == "__main__":
    main()
