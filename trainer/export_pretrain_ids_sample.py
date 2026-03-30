import argparse
import json
import os
from pathlib import Path

from transformers import AutoTokenizer


def export_sample(input_path, output_path, tokenizer_path, limit):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    total_tokens = 0

    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if count >= limit:
                break
            line = line.strip()
            if not line:
                continue

            sample = json.loads(line)
            text = str(sample["text"])
            input_ids = tokenizer(text, add_special_tokens=False).input_ids
            input_ids = [tokenizer.bos_token_id] + input_ids + [tokenizer.eos_token_id]

            fout.write(json.dumps({"input_ids": input_ids}, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
            total_tokens += len(input_ids)

    input_size = input_path.stat().st_size
    output_size = output_path.stat().st_size
    avg_tokens = total_tokens / count if count else 0

    print(f"input_file={input_path}")
    print(f"output_file={output_path}")
    print(f"samples={count}")
    print(f"avg_tokens={avg_tokens:.2f}")
    print(f"input_size_bytes={input_size}")
    print(f"output_size_bytes={output_size}")
    print(f"output_size_mb={output_size / 1024 / 1024:.2f}")
    print(f"per_sample_bytes={output_size / count:.2f}" if count else "per_sample_bytes=0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export a tokenized sample of the pretrain dataset.")
    parser.add_argument("--input_path", type=str, default="dataset/pretrain_t2t_mini.jsonl")
    parser.add_argument("--output_path", type=str, default="dataset/pretrain_t2t_mini_ids_10k.jsonl")
    parser.add_argument("--tokenizer_path", type=str, default="model")
    parser.add_argument("--limit", type=int, default=10000)
    args = parser.parse_args()

    os.environ.setdefault("TRANSFORMERS_CACHE", str(Path(".cache/huggingface").resolve()))
    export_sample(args.input_path, args.output_path, args.tokenizer_path, args.limit)
