"""
prepare_data.py — validate a messages JSONL file and split it into train/test.

Usage:
    python prepare_data.py --input data/sample_company_data.jsonl --test-size 0.15

Writes data/train.jsonl and data/test.jsonl next to the input file.

The expected format is one JSON object per line:
    {"messages": [{"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}]}
"""
import argparse
import json
import os
import random


def load_and_validate(path):
    rows, errors = [], 0
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                print(f"  [line {i}] invalid JSON — skipped")
                errors += 1
                continue
            msgs = obj.get("messages")
            if (not isinstance(msgs, list) or len(msgs) < 2
                    or msgs[0].get("role") != "user"
                    or msgs[-1].get("role") != "assistant"
                    or not msgs[0].get("content")
                    or not msgs[-1].get("content")):
                print(f"  [line {i}] missing user/assistant content — skipped")
                errors += 1
                continue
            rows.append(obj)
    return rows, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/sample_company_data.jsonl")
    ap.add_argument("--test-size", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    rows, errors = load_and_validate(args.input)
    print(f"\nLoaded {len(rows)} valid examples ({errors} skipped).")

    # Report label balance for classification-style data (single-token assistant turns).
    labels = [r["messages"][-1]["content"] for r in rows]
    if all(len(l.split()) <= 3 for l in labels):
        from collections import Counter
        print("Label distribution:")
        for label, n in Counter(labels).most_common():
            print(f"  {label:<18} {n}")

    random.Random(args.seed).shuffle(rows)
    cut = int(len(rows) * (1 - args.test_size))
    train, test = rows[:cut], rows[cut:]

    out_dir = os.path.dirname(args.input) or "."
    for name, data in [("train", train), ("test", test)]:
        out_path = os.path.join(out_dir, f"{name}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(data):>4} examples -> {out_path}")


if __name__ == "__main__":
    main()
