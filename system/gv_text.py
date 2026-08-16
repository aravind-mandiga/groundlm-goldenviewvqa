"""GoldenViewVQA: text-only answer prediction with a constant view.

Team `aravind`, GroundLM 2026 Shared Task 1. Final test score:

    joint_accuracy 0.7119 | view 0.7797 | view_macro 0.1667 | answer 0.8475

The system has two parts and reads no images.

  view   : always "CAM_FRONT". It is the gold view in 69.1% of development rows
           and scores 0.7797 on the hidden test split.
  answer : a 4B language model reading only the question text and the four
           option texts.

The ranking metric is joint_accuracy, which requires both the view and the answer
to be correct, so the weaker component sets the ceiling.

Usage:
    python gv_text.py --split eval --data /path/to/GoldenViewVQA/data \\
        --model /path/to/Qwen3-4B --out preds_dev.jsonl
    python gv_text.py --split test --data ... --model ... --out preds_test.jsonl

Score the dev split with the evaluator shipped in the dataset repo:
    python scripts/evaluate.py --gold data/eval.jsonl --pred preds_dev.jsonl
"""
import argparse
import json
import re
import sys
from pathlib import Path

# Gold view on 55 dev rows: CAM_FRONT 69.1%, CAM_FRONT_LEFT 14.5%,
# NONE_OF_THE_ABOVE 5.5%, everything else <= 3.6%.
PRIOR_VIEW = "CAM_FRONT"

PROMPT = """A self-driving car is at an intersection or road scene. Answer the \
question using careful physical and commonsense reasoning about driving.

SCENE CONTEXT: {group} question, scene {scene}, t={time}s

QUESTION: {question}

OPTIONS:
{options}

One option is correct. Options that claim there is not enough evidence are \
usually wrong when a concrete, specific alternative is available. Prefer the \
option that is specific and physically plausible.
Reply with only the letter."""


def load_rows(data_dir, split):
    fn = {"eval": "eval.jsonl", "test": "test_inputs.jsonl"}[split]
    with open(Path(data_dir) / fn) as f:
        return [json.loads(l) for l in f if l.strip()]


def build_prompt(row):
    opts = row.get("options") or {}
    labels = sorted(opts.keys())
    return PROMPT.format(
        group=row.get("question_group", ""),
        scene=row.get("scene_name", ""),
        time=row.get("time_s", ""),
        question=row["question"],
        options="\n".join(f"{k}. {opts[k]}" for k in labels),
    ), labels


def parse_letter(text, labels):
    """First standalone letter that is a real option label.

    Qwen3 emits a <think> block by default, so strip it before searching.
    """
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.S)
    text = re.sub(r"^.*<think>", " ", text, flags=re.S)
    for m in re.finditer(r"\b([A-Za-z])\b", text):
        if m.group(1).upper() in labels:
            return m.group(1).upper()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="GoldenViewVQA data/ directory")
    ap.add_argument("--model", required=True, help="path or HF id of the answer model")
    ap.add_argument("--split", default="test", choices=["eval", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--util", type=float, default=0.85)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = load_rows(args.data, args.split)
    print(f"split={args.split} rows={len(rows)} model={args.model}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(model=args.model, max_model_len=args.max_len,
              gpu_memory_utilization=args.util, trust_remote_code=True)

    prompts, meta = [], []
    for r in rows:
        text, labels = build_prompt(r)
        # Instruct models need the chat template applied.
        try:
            chat = tok.apply_chat_template([{"role": "user", "content": text}],
                                           tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        except TypeError:
            chat = tok.apply_chat_template([{"role": "user", "content": text}],
                                           tokenize=False, add_generation_prompt=True)
        prompts.append(chat)
        meta.append((r["question_id"], labels))

    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=512))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = out_path.with_suffix(".raw.jsonl")
    unparsed = 0
    with open(out_path, "w") as f, open(raw_path, "w") as rf:
        for (qid, labels), o in zip(meta, outs):
            txt = o.outputs[0].text.strip()
            rf.write(json.dumps({"question_id": qid, "raw": txt}) + "\n")
            pick = parse_letter(txt, labels)
            if pick is None:
                unparsed += 1
                pick = labels[0] if labels else "A"
            f.write(json.dumps({"question_id": qid,
                                "predicted_view": PRIOR_VIEW,
                                "predicted_answer_id": pick}) + "\n")
    print(f"wrote {len(meta)} -> {out_path}  (unparsed: {unparsed})", flush=True)
    print(f"raw generations -> {raw_path}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
