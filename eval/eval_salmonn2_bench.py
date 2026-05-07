"""Evaluate video-SALMONN 2+ on its own benchmark (video_salmonn2_test)."""
import sys
import os
import json
import argparse
import logging
from datetime import datetime

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_ROOT = "/root/autodl-tmp/video-SALMONN-2/video-SALMONN-2"
CHECKPOINT_ROOT = os.path.join(PROJECT_ROOT, "checkpoints")
sys.path.insert(0, os.path.join(PROJECT_ROOT, "video_SALMONN2_plus"))

import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, WhisperFeatureExtractor
from qwenvl.model.modeling_qwen2_5_vl import video_SALMONN2_plus
from qwenvl.data.dataset import make_supervised_data_module
from qwenvl.data.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast
from qwenvl.train.argument import DataArguments

from liger_kernel.transformers.qwen2vl_mrope import liger_multimodal_rotary_pos_emb
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from liger_kernel.transformers.swiglu import LigerSwiGLUMLP
from qwenvl.model import modeling_qwen2_5_vl

modeling_qwen2_5_vl.apply_multimodal_rotary_pos_emb = liger_multimodal_rotary_pos_emb
modeling_qwen2_5_vl.Qwen2RMSNorm = LigerRMSNorm
modeling_qwen2_5_vl.Qwen2MLP = LigerSwiGLUMLP

MODEL_PATH = os.path.join(CHECKPOINT_ROOT, "video_SALMONN2plus_7B_audioAlign")
PREPROCESSOR_PATH = os.path.join(CHECKPOINT_ROOT, "Qwen2.5-VL-7B-Instruct")
DATA_DIR = "/root/autodl-tmp/VideoLLaMA2/data/video-SALMONN_2_testset"
VIDEO_DIR = os.path.join(DATA_DIR, "video")


def load_model():
    data_args = DataArguments()
    data_args.video_max_frames = 768
    data_args.video_min_frames = 16
    data_args.base_interval = 0.1
    data_args.max_pixels = 61250
    data_args.video_max_frame_pixels = 61250
    data_args.run_test = True
    data_args.image_processor = Qwen2VLImageProcessorFast.from_pretrained(PREPROCESSOR_PATH)
    data_args.audio_processor = WhisperFeatureExtractor(
        feature_size=data_args.feature_size,
        sampling_rate=data_args.sampling_rate,
        hop_length=data_args.hop_length,
        chunk_length=data_args.chunk_length,
    )
    data_args.model_type = "qwen2.5vl"

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, model_max_length=131072, padding_side="right", use_fast=False,
    )

    model = video_SALMONN2_plus.from_pretrained(
        MODEL_PATH,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    model.cuda()
    model.eval()

    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    dataset = data_module["train_dataset"]

    return model, tokenizer, dataset


def run_inference(model, tokenizer, dataset, video_path, prompt, use_audio=True):
    input_dict = {
        "video": video_path,
        "use_audio": use_audio,
        "conversations": [
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": ""}
        ]
    }

    inputs = dataset._get_item(input_dict)
    for k in ["video", "image", "prompt", "ref", "audio", "use_audio", "should_use"]:
        inputs.pop(k, None)
    inputs = {k: v.to(f"cuda:{torch.cuda.current_device()}") for k, v in inputs.items()
              if isinstance(v, torch.Tensor)}

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=4096, do_sample=False)

    output_trimmed = outputs[0, len(inputs["input_ids"][0]):]
    return tokenizer.decode(output_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def reduce_repeated_words(text):
    """Reduce repeated word patterns (matching eval.py logic)."""
    import re
    for pattern_len in range(1, 50):
        p = "." * pattern_len
        text = re.sub(f'({p})' + r'\1{4,200}', r'\1', text)
    for pattern_len in range(50, 100):
        p = "." * pattern_len
        text = re.sub(f'({p})' + r'\1{3,200}', r'\1', text)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--output", type=str, default="eval/salmonn2_bench_results.json")
    parser.add_argument("--log", type=str, default=None, help="Log file path (default: <output>.log)")
    args = parser.parse_args()

    log_path = args.log or (args.output + ".log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger(__name__)

    # Load test data
    with open(os.path.join(DATA_DIR, "video_salmonn2_test.json")) as f:
        test_data = json.load(f)

    if args.start > 0:
        test_data = test_data[args.start:]
    if args.max_samples:
        test_data = test_data[:args.max_samples]

    log.info(f"Evaluating {len(test_data)} samples")

    model, tokenizer, dataset = load_model()

    results = []
    not_found = 0
    total = len(test_data)
    t_start = datetime.now()

    pbar = tqdm(test_data, desc="Eval")
    for idx, item in enumerate(pbar):
        # Video path: "video/0.mp4" -> full path
        rel_path = item["video"]
        video_path = os.path.join(DATA_DIR, rel_path)
        if not os.path.exists(video_path):
            not_found += 1
            log.warning(f"[{idx+1}/{total}] NOT FOUND: {rel_path}")
            continue

        # Use prompt from test data, replace <image> with <video>
        prompt = item["conversations"][0]["value"].replace("<image>", "<video>")

        t0 = datetime.now()
        try:
            output = run_inference(model, tokenizer, dataset, video_path, prompt,
                                   use_audio=not args.no_audio)
        except Exception as e:
            log.error(f"[{idx+1}/{total}] ERROR {rel_path}: {e}")
            continue

        elapsed = (datetime.now() - t0).total_seconds()

        # Clean repeated words as in original eval
        output_clean = reduce_repeated_words(output)

        # Remove <|im_end|> if present
        if "<|im_end|>" in output_clean:
            output_clean = output_clean.replace("<|im_end|>", "")

        results.append({
            "id": [os.path.basename(rel_path)],
            "pred": output_clean,
        })

        # Log progress with output preview
        eta = (datetime.now() - t_start).total_seconds() / len(results) * (total - idx - 1)
        log.info(f"[{idx+1}/{total}] {rel_path} ({elapsed:.1f}s) | "
                 f"output={output_clean[:200]}...")

        pbar.set_postfix(ok=len(results), nf=not_found)

    total_valid = len(results)
    if total_valid == 0:
        log.error("No valid samples!")
        return

    log.info(f"Done: {total_valid} captions generated, {not_found} videos not found")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log.info(f"Results saved to {args.output}")
    log.info(f"Run official eval: python {DATA_DIR}/eval.py")
    log.info(f"(Update res_file in eval.py to point to {args.output})")


if __name__ == "__main__":
    main()
