"""
train_hf_trl.py — Fine-tune a small open instruct model with QLoRA (4-bit) + LoRA,
using the standard Hugging Face stack: transformers + TRL (SFTTrainer) + PEFT.

This is the framework-agnostic, portable path. Tested end-to-end (training loop,
chat-template handling, LoRA via peft_config, adapter save) against:
    transformers==5.12.1  trl==1.7.0  peft==0.19.1  datasets==5.0.0  accelerate==1.14.0

Requires an NVIDIA GPU for the 4-bit (QLoRA) path. To run on CPU/without bitsandbytes,
pass --no-4bit (much slower; only sensible for tiny models / smoke tests).

Usage:
    python prepare_data.py --input data/sample_company_data.jsonl
    python train_hf_trl.py --model Qwen/Qwen3-4B-Instruct-2507 --data data/train.jsonl
"""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer
from datasets import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507",
                    help="Any small open *instruct* model on the HF Hub.")
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--output", default="lora_adapter")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--no-4bit", action="store_true",
                    help="Disable 4-bit QLoRA (use 16-bit LoRA; needs more VRAM).")
    args = ap.parse_args()

    # 1) Load the base model. 4-bit (QLoRA) by default.
    quant = None
    if not args.no_4bit:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quant,
        device_map="auto",
        dtype=torch.bfloat16,   # transformers 5.x: `dtype` (was `torch_dtype`)
    )
    if not args.no_4bit:
        model = prepare_model_for_kbit_training(model)

    # 2) LoRA adapter config.
    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,           # alpha = r is a fine default (try 2*r too)
        lora_dropout=0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],   # or "all-linear"
        task_type="CAUSAL_LM",
        # use_dora=True,   # optional quality bump (a bit slower)
    )

    # 3) Data — messages JSONL. TRL applies the model's chat template automatically.
    dataset = load_dataset("json", data_files=args.data, split="train")

    # 4) Train.
    sft_args = SFTConfig(
        output_dir="outputs",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,      # effective batch size 16
        num_train_epochs=args.epochs,       # 1-3 is plenty for a focused task
        learning_rate=args.lr,
        warmup_ratio=0.05,
        logging_steps=10,
        optim="adamw_8bit" if not args.no_4bit else "adamw_torch",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        max_length=args.max_length,         # TRL 1.x: `max_length` (was max_seq_length)
        packing=False,
        bf16=not args.no_4bit,
        seed=3407,
        report_to=[],
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=dataset,
        processing_class=tokenizer,         # TRL 1.x: `processing_class` (not tokenizer=)
        peft_config=lora,
    )
    trainer.train()
    trainer.save_model(args.output)         # writes adapter_model.safetensors
    tokenizer.save_pretrained(args.output)
    print(f"\nDone. LoRA adapter saved to ./{args.output}")
    print("Next: python evaluate.py --adapter", args.output, "--test data/test.jsonl")


if __name__ == "__main__":
    main()
