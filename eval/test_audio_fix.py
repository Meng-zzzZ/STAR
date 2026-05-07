"""Test if audio is actually used after position encoding fix."""
import os
import sys
import torch
import json
from datetime import datetime
import logging

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_ROOT = "/root/autodl-tmp/video-SALMONN-2/video-SALMONN-2"
CHECKPOINT_ROOT = os.path.join(PROJECT_ROOT, "checkpoints")
sys.path.insert(0, os.path.join(PROJECT_ROOT, "video_SALMONN2_plus"))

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

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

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
        feature_size=data_args.feature_size, sampling_rate=data_args.sampling_rate,
        hop_length=data_args.hop_length, chunk_length=data_args.chunk_length,
    )
    data_args.model_type = "qwen2.5vl"

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, model_max_length=131072, padding_side="right", use_fast=False,
    )
    model = video_SALMONN2_plus.from_pretrained(
        MODEL_PATH, attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16, device_map="cpu",
    )
    model.cuda()
    model.eval()

    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    dataset = data_module["train_dataset"]
    return model, tokenizer, dataset

def run_inference(model, tokenizer, dataset, video_path, prompt, use_audio):
    input_dict = {
        "video": video_path,
        "use_audio": use_audio,
        "conversations": [
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": ""}
        ]
    }
    inputs = dataset._get_item(input_dict)
    # Keep audio_feature
    for k in ["video", "image", "prompt", "ref", "audio", "use_audio", "should_use"]:
        inputs.pop(k, None)
    inputs = {k: v.to(f"cuda:{torch.cuda.current_device()}") for k, v in inputs.items()
              if isinstance(v, torch.Tensor)}
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
    output_trimmed = outputs[0, len(inputs["input_ids"][0]):]
    return tokenizer.decode(output_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)

def main():
    video_path = "/root/autodl-tmp/VideoLLaMA2/data/Music-AVQA/MUCIS-AVQA-videos-Synthetic/esa00000004.mp4"
    log.info("Loading model...")
    model, tokenizer, dataset = load_model()

    # Test 1: Audio vs no audio with video
    log.info("\n" + "="*60)
    log.info("TEST 1: Audio ON vs OFF with same prompt")
    prompt1 = "<video>\nFocus ONLY on the audio. What musical instrument is playing? Ignore the video content completely."

    log.info("--- WITH AUDIO ---")
    try:
        out = run_inference(model, tokenizer, dataset, video_path, prompt1, use_audio=True)
        log.info(f"Output: {out[:500]}")
    except Exception as e:
        log.error(f"Error: {e}")

    log.info("--- WITHOUT AUDIO ---")
    try:
        out = run_inference(model, tokenizer, dataset, video_path, prompt1, use_audio=False)
        log.info(f"Output: {out[:500]}")
    except Exception as e:
        log.error(f"Error: {e}")

    # Test 2: Direct question about audio content
    log.info("\n" + "="*60)
    log.info("TEST 2: Direct audio identification")
    prompt2 = "<video>\nListen very carefully to the audio. The video shows a cello but the audio is NOT a cello. What instrument do you actually HEAR in the audio?"

    log.info("--- WITH AUDIO ---")
    try:
        out = run_inference(model, tokenizer, dataset, video_path, prompt2, use_audio=True)
        log.info(f"Output: {out[:500]}")
    except Exception as e:
        log.error(f"Error: {e}")

    # Test 3: Describe audio in detail
    log.info("\n" + "="*60)
    log.info("TEST 3: Detailed audio description")
    prompt3 = "<video>\nDescribe in detail everything you can HEAR in this video. What sounds, music, or speech are present? Be specific about instruments, tones, and rhythms."

    log.info("--- WITH AUDIO ---")
    try:
        out = run_inference(model, tokenizer, dataset, video_path, prompt3, use_audio=True)
        log.info(f"Output: {out[:800]}")
    except Exception as e:
        log.error(f"Error: {e}")

    log.info("--- WITHOUT AUDIO ---")
    try:
        out = run_inference(model, tokenizer, dataset, video_path, prompt3, use_audio=False)
        log.info(f"Output: {out[:800]}")
    except Exception as e:
        log.error(f"Error: {e}")

if __name__ == "__main__":
    main()
