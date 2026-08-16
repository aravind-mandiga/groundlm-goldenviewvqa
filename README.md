# GoldenViewVQA — team `aravind`

## Result

Hidden test split.

| joint (ranking metric) | view | view macro | answer |
|---:|---:|---:|---:|
| **0.7119** | 0.7797 | 0.1667 | 0.8475 |

## Method

The system reads none of the images.

- **View:** always `CAM_FRONT`. It is the gold view in 69.1% of development rows.
- **Answer:** [`Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) reading only the
  question text and the four option texts, greedy decoding.

This works because the supporting view is concentrated on the forward camera, and
because the correct option is usually more specific and more physically coherent
than its distractors, which a language model can detect without the scene.

## Reproducing

```bash
pip install vllm transformers

python system/gv_text.py --split test \
  --data /path/to/GoldenViewVQA/data \
  --model Qwen/Qwen3-4B \
  --out predictions/test.jsonl
```

Runs on a single GPU with about 8 GB free. All 59 test items decode in under a
minute. There is no training.

Use `--split eval` for the labelled development split, and score it with
`scripts/evaluate.py` from the dataset repository.

## Images

The task gives nuScenes paths rather than images, and the two splits reference
438 unique files. `system/fetch_nuscenes.py` pulls exactly those from the public
`motional-nuscenes` bucket by streaming the `keyframes` archives through `tar`
with a member list, so the on-disk cost is about 92 MB and no credentials are
needed.

The submitted system does not use these images. The script is included for anyone
building a system that does.

## Contents

```
system/gv_text.py         the submitted system
system/fetch_nuscenes.py  selective image download
predictions/              test and development predictions
```

## External resources

- **Model:** [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B),
  Apache-2.0, used as released. No fine-tuning and no checkpoints of our own.
  Revision `1cfa9a7208912126459214e8b04321603b3df60c`.
- **Data:** GoldenViewVQA release; nuScenes v1.0-trainval keyframes under
  non-commercial terms.
- **Tools:** vLLM, HuggingFace Transformers.
